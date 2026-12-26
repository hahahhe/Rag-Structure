"""
chunks.jsonl -> embeddings.jsonl (청크의 embedding_text를 Ollama로 임베딩)

python -m rag.embedder data/chunks/Guideline.chunks.jsonl
python -m rag.embedder data/chunks -o data/embeddings --batch-size 16

- 문서 쪽 입력에는 지시문을 붙이지 않고 질의 지시문은 검색 실험에서 정한다.
- truncate=false로 호출: 모델 한도를 넘는 입력은 잘리지 않고 오류가 된다.
- (입력 해시, 모델 digest, 차원)이 같은 벡터는 기존 결과에서 재사용한다.
- 실행 기록은 data/runs/<문서>.embed.json에 기록한다.
"""
import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

# 입력을 만드는 규칙이 바뀌면 v값 변경. 값이 다르면 벡터를 재사용하지 않는다.
# v1: chunk.embedding_text 그대로 (제목 경로 " > " + 줄바꿈 + 본문, 규정 문서는 법령 약칭 치환 후), 지시문 없음
INPUT_FORMAT = "embedding_text:v1"

# 정규화된 벡터의 L2 norm이 1에서 이만큼 넘게 벗어나면 기록.
NORM_TOLERANCE = 1e-3


@dataclass(frozen=True)
class EmbedResult:
    vectors: list[list[float]]
    prompt_tokens: int


EmbedFn = Callable[[list[str]], EmbedResult]


@dataclass(frozen=True)
class ModelInfo:
    name: str
    digest: str
    dimensions: int
    ollama_version: str | None = None

    def key(self) -> tuple[str, int, str]:
        return self.digest, self.dimensions, INPUT_FORMAT


def input_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 검증

def validate_batch(texts: list[str], result: EmbedResult, dimensions: int) -> list[float]:
    """배치 결과를 검사하고 각 벡터의 L2 norm을 리턴. 문제가 있으면 ValueError."""
    if len(result.vectors) != len(texts):
        raise ValueError(f"입력 {len(texts)}건에 출력 {len(result.vectors)}건")
    norms: list[float] = []
    for i, vector in enumerate(result.vectors):
        if len(vector) != dimensions:
            raise ValueError(f"{i}번 벡터 차원 {len(vector)} (기대값 {dimensions})")
        if not all(math.isfinite(x) for x in vector):
            raise ValueError(f"{i}번 벡터에 NaN 또는 무한대")
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            raise ValueError(f"{i}번 벡터가 0벡터")
        norms.append(norm)
    return norms


# ---------------------------------------------------------------- 임베딩

def load_previous(path: Path) -> dict[tuple[str, str, int, str], list[float]]:
    """기존 결과의 벡터. key: (input_hash, digest, 차원, input_format)."""
    if not path.exists():
        return {}
    cache: dict[tuple[str, str, int, str], list[float]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                key = (row["input_hash"], row["model_digest"], row["dimensions"], row["input_format"])
                cache[key] = row["vector"]
    return cache


def embed_chunks(chunks: list[dict], embed: EmbedFn, model: ModelInfo, batch_size: int = 16,
                 previous: dict[tuple[str, str, int, str], list[float]] | None = None,
                 ) -> tuple[list[dict], dict[str, int | float]]:
    """청크마다 벡터 행을 만든다. 하나라도 실패하면 예외를 그대로 올려 처리 실패."""
    previous = previous or {}
    hashes: list[str] = []
    for chunk in chunks:
        text = chunk.get("embedding_text") or ""
        if not text.strip():
            raise ValueError(f"빈 임베딩 입력: {chunk['chunk_id']}")
        hashes.append(input_hash(text))

    vectors: dict[int, list[float]] = {}
    for i, digest in enumerate(hashes):
        cached = previous.get((digest, *model.key()))
        if cached is not None:
            vectors[i] = cached
    todo = [i for i in range(len(chunks)) if i not in vectors]

    stats: dict[str, int | float] = {"chunks": len(chunks), "reused": len(vectors),
                                     "embedded": len(todo), "batches": 0, "prompt_tokens": 0}
    norms: list[float] = []
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        texts = [chunks[i]["embedding_text"] for i in batch]
        result = embed(texts)
        norms += validate_batch(texts, result, model.dimensions)
        for i, vector in zip(batch, result.vectors):
            vectors[i] = vector
        stats["batches"] += 1
        stats["prompt_tokens"] += result.prompt_tokens
    if norms:
        stats["norm_min"] = round(min(norms), 6)
        stats["norm_max"] = round(max(norms), 6)
        stats["norm_off"] = sum(abs(n - 1.0) > NORM_TOLERANCE for n in norms)

    rows = [{
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "parse_id": chunk["parse_id"],
        "model": model.name,
        "model_digest": model.digest,
        "dimensions": model.dimensions,
        "input_format": INPUT_FORMAT,
        "input_hash": hashes[i],
        "vector": vectors[i],
    } for i, chunk in enumerate(chunks)]
    return rows, stats


# ---------------------------------------------------------------- Ollama

def _request(url: str, path: str, payload: dict | None = None, timeout: float = 120) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(f"{url.rstrip('/')}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def ollama_model_info(model: str, url: str, dimensions: int | None) -> ModelInfo:
    """모델 digest와 출력 차원. 차원을 지정하지 않으면 모델의 embedding_length 사용."""
    tags = _request(url, "/api/tags")["models"]
    digest = next((m["digest"] for m in tags if m["name"] == model or m["model"] == model), None)
    if digest is None:
        raise ValueError(f"Ollama에 모델이 없습니다: {model}")
    if dimensions is None:
        info: dict = _request(url, "/api/show", {"model": model})["model_info"]
        lengths = [v for k, v in info.items() if k.endswith(".embedding_length")]
        if not lengths:
            raise ValueError(f"embedding_length를 알 수 없습니다: {model}")
        dimensions = int(lengths[0])
    version = _request(url, "/api/version").get("version")
    return ModelInfo(model, digest, dimensions, version)


# Ollama는 num_ctx를 주지 않으면 모델 최대 길이(qwen3-embedding 32,768)만큼 작업 공간을 잡아
# GPU 메모리를 약 4.6GB 쓴다. 입력 한도(truncate: false라 넘으면 오류)이기도 하다.
# 가장 긴 청크 425토큰의 약 5배로 잡는다.
EMBED_NUM_CTX = 2048


def ollama_embedder(model: str, url: str, dimensions: int | None = None,
                    retries: int = 2, num_ctx: int = EMBED_NUM_CTX) -> EmbedFn:
    """/api/embed 배치 호출. 연결 오류만 잠시 쉬었다가 다시 시도하고, 4xx(입력 초과 등)는 바로 실패."""
    def embed(texts: list[str]) -> EmbedResult:
        payload: dict = {"model": model, "input": texts, "truncate": False,
                         "options": {"num_ctx": num_ctx}}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        for attempt in range(retries + 1):
            try:
                body = _request(url, "/api/embed", payload, timeout=300)
                return EmbedResult(body["embeddings"], int(body.get("prompt_eval_count", 0)))
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == retries:
                    detail = error.read().decode("utf-8", "replace")
                    raise ValueError(f"Ollama 오류 {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError):
                if attempt == retries:
                    raise
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    return embed


# ---------------------------------------------------------------- 실행

def write_jsonl(rows: list[dict], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as f:
        temp = Path(f.name)
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(dest)


def process_file(source: Path, output_dir: Path, runs_dir: Path, embed: EmbedFn,
                 model: ModelInfo, batch_size: int) -> tuple[Path, dict[str, int | float]]:
    with source.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    stem = source.name.removesuffix(".chunks.jsonl")
    dest = output_dir / f"{stem}.embeddings.jsonl"

    started = time.perf_counter()
    rows, stats = embed_chunks(chunks, embed, model, batch_size, load_previous(dest))
    stats["seconds"] = round(time.perf_counter() - started, 3)
    write_jsonl(rows, dest)

    run = {
        "source": str(source),
        "output": str(dest),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model.name,
        "model_digest": model.digest,
        "dimensions": model.dimensions,
        "ollama_version": model.ollama_version,
        "input_format": INPUT_FORMAT,
        "batch_size": batch_size,
        "document_ids": sorted({c["document_id"] for c in chunks}),
        "parse_ids": sorted({c["parse_id"] for c in chunks}),
        "stats": stats,
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{stem}.embed.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="chunks.jsonl 파일 또는 폴더")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimensions", type=int, default=None, help="생략하면 모델 기본 차원")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.chunks.jsonl")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("chunks.jsonl 파일이 없습니다.")
    if args.batch_size < 1:
        parser.error("--batch-size는 1 이상이어야 합니다.")

    model = ollama_model_info(args.model, args.ollama_url, args.dimensions)
    embed = ollama_embedder(args.model, args.ollama_url, args.dimensions)
    failed = 0
    for file in files:
        try:
            dest, stats = process_file(file, args.output_dir, args.runs_dir, embed, model,
                                       args.batch_size)
            print(dest, stats)
        except (OSError, ValueError, KeyError) as error:
            print(f"처리 실패 [{file}]: {error}")
            failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
