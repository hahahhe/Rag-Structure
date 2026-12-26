"""chunks.jsonl + embeddings.jsonl -> PostgreSQL(pgvector).

python -m rag.loader data/chunks/Guideline.chunks.jsonl
python -m rag.loader data/chunks --dsn "host=127.0.0.1 port=5433 dbname=rag user=rag"

- 비밀번호는 PGPASSWORD 환경변수나 pgpass.conf로 받는다. 코드와 명령줄에 남기지 않는다.
- 한 파일을 트랜잭션 하나로 적재한다. 검증에 실패하면 전부 되돌려 일부만 들어간 상태가 남지 않는다.
- run_id는 청크 파일 내용의 SHA-256이다. 같은 파일을 다시 적재하면 청크와 연결은 건너뛰고, 아직 없는 모델의 벡터만 추가한다.
"""
import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from rag.embedder import input_hash

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
DEFAULT_DSN = "host=127.0.0.1 port=5433 dbname=rag user=rag"
REGULATION_KEYS = ("address", "references", "defines", "term_uses")


@dataclass(frozen=True)
class LoadInput:
    chunks_path: Path
    run_id: str
    run_record: dict[str, Any]
    chunks: list[dict[str, Any]]
    embeddings: list[dict[str, Any]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---------------------------------------------------------------- 검증

def check_input(run_record: dict[str, Any], chunks: list[dict[str, Any]],
                embeddings: list[dict[str, Any]]) -> None:
    """DB에 넣기 전에 파일끼리 맞는지 본다. 문제가 있으면 ValueError."""
    if not chunks:
        raise ValueError("청크가 없습니다")
    ids = [c["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk_id가 중복됩니다")
    for key, expected in (("document_id", run_record["source_sha256"]),
                          ("parse_id", run_record["parse_id"])):
        found = {c[key] for c in chunks}
        if found != {expected}:
            raise ValueError(f"청크의 {key} {sorted(found)}가 run.json 값 {expected}와 다릅니다")

    by_id = {c["chunk_id"]: c for c in chunks}
    models = {(e["model_digest"], e["dimensions"], e["input_format"]) for e in embeddings}
    if len(models) > 1:
        raise ValueError(f"벡터 파일 하나에 모델 조건이 여러 개입니다: {sorted(models)}")
    if {e["chunk_id"] for e in embeddings} != set(ids) or len(embeddings) != len(ids):
        raise ValueError(f"청크 {len(ids)}건과 벡터 {len(embeddings)}건의 chunk_id가 맞지 않습니다")
    for e in embeddings:
        if e["input_hash"] != input_hash(by_id[e["chunk_id"]]["embedding_text"]):
            raise ValueError(f"벡터의 input_hash가 지금 청크와 다릅니다(임베딩을 다시 하세요): {e['chunk_id']}")
        if len(e["vector"]) != e["dimensions"]:
            raise ValueError(f"벡터 차원이 dimensions와 다릅니다: {e['chunk_id']}")


# ---------------------------------------------------------------- 행 만들기

def vector_literal(vector: list[float]) -> str:
    """pgvector 입력 형식 '[x,y,...]'. repr로 float 정밀도를 그대로 넘긴다."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def chunk_row(run_id: str, chunk: dict[str, Any]) -> tuple[Any, ...]:
    regulation = {k: chunk[k] for k in REGULATION_KEYS if k in chunk}
    return (run_id, chunk["chunk_id"], chunk["order"], chunk["content_type"], chunk["section_path"],
            chunk["parent_id"], chunk["previous_chunk_id"], chunk["next_chunk_id"], chunk["caption"],
            chunk["text"], chunk["embedding_text"], chunk["token_count"], chunk["split_methods"],
            Jsonb(chunk["source"]), Jsonb(regulation) if regulation else None)


def link_rows(run_id: str, chunks: list[dict[str, Any]]) -> Iterator[tuple[Any, ...]]:
    """참조는 도착 청크마다, 정의 용어 사용은 사용 위치마다 한 행."""
    for chunk in chunks:
        source = chunk["chunk_id"]
        for ref in chunk.get("references") or []:
            for target in ref.get("chunk_ids") or [None]:
                yield (run_id, source, "reference", target, ref["raw"], ref["start"], ref["end"],
                       Jsonb(ref))
        for use in chunk.get("term_uses") or []:
            detail = {k: v for k, v in use.items() if k != "positions"}
            for pos in use["positions"]:
                yield (run_id, source, "term_use", use.get("chunk_id"),
                       chunk["text"][pos["start"]:pos["end"]], pos["start"], pos["end"],
                       Jsonb(detail | {"position": pos}))


def embedding_row(run_id: str, row: dict[str, Any]) -> tuple[Any, ...]:
    return (run_id, row["chunk_id"], row["model"], row["model_digest"], row["dimensions"],
            row["input_format"], row["input_hash"], vector_literal(row["vector"]))


# ---------------------------------------------------------------- 적재

def read_input(chunks_path: Path, embeddings_dir: Path, runs_dir: Path) -> LoadInput:
    stem = chunks_path.name.removesuffix(".chunks.jsonl")
    run_record = json.loads((runs_dir / f"{stem}.run.json").read_text(encoding="utf-8"))
    chunks = read_jsonl(chunks_path)
    embeddings = read_jsonl(embeddings_dir / f"{stem}.embeddings.jsonl")
    check_input(run_record, chunks, embeddings)
    return LoadInput(chunks_path, file_sha256(chunks_path), run_record, chunks, embeddings)


def load(conn: psycopg.Connection, data: LoadInput) -> dict[str, int | bool]:
    """한 트랜잭션 안에서 적재하고 검증한다. 실패하면 예외와 함께 롤백된다."""
    run, run_id = data.run_record, data.run_id
    stats: dict[str, int | bool] = {}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        cur.execute("""INSERT INTO document_revisions (document_id, source_file, source_bytes)
                       VALUES (%s, %s, %s) ON CONFLICT (document_id) DO NOTHING""",
                    (run["source_sha256"], run["source_file"], run["source_bytes"]))

        cur.execute("SELECT status FROM index_runs WHERE run_id = %s FOR UPDATE", (run_id,))
        existing = cur.fetchone()
        stats["new_run"] = existing is None
        if existing is None:
            cur.execute("""INSERT INTO index_runs
                           (run_id, document_id, parse_id, chunks_file, parse_run, chunk_count, status)
                           VALUES (%s, %s, %s, %s, %s, %s, 'loading')""",
                        (run_id, run["source_sha256"], run["parse_id"], str(data.chunks_path),
                         Jsonb(run), len(data.chunks)))
            cur.executemany("""INSERT INTO chunks VALUES
                               (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                            [chunk_row(run_id, c) for c in data.chunks])
            links = list(link_rows(run_id, data.chunks))
            cur.executemany("""INSERT INTO chunk_links (run_id, from_chunk_id, link_type, to_chunk_id,
                               raw, start_offset, end_offset, detail)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""", links)
            stats["chunks"] = len(data.chunks)
            stats["links"] = len(links)

        before = count_embeddings(cur, run_id)
        cur.executemany("""INSERT INTO chunk_embeddings (run_id, chunk_id, model, model_digest,
                           dimensions, input_format, input_hash, embedding)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s::public.vector)
                           ON CONFLICT DO NOTHING""",
                        [embedding_row(run_id, e) for e in data.embeddings])
        stats["embeddings"] = count_embeddings(cur, run_id) - before

        verify(cur, data)
        cur.execute("""UPDATE index_runs SET status = 'ready', ready_at = coalesce(ready_at, now())
                       WHERE run_id = %s""", (run_id,))
    return stats


def count_embeddings(cur: psycopg.Cursor, run_id: str) -> int:
    cur.execute("SELECT count(*) FROM chunk_embeddings WHERE run_id = %s", (run_id,))
    return int(cur.fetchone()[0])


def verify(cur: psycopg.Cursor, data: LoadInput) -> None:
    """DB에 들어간 결과가 파일과 같은지 본다. README 3절: 청크 수 = 해당 모델의 벡터 수."""
    cur.execute("SELECT count(*) FROM chunks WHERE run_id = %s", (data.run_id,))
    chunks = int(cur.fetchone()[0])
    if chunks != len(data.chunks):
        raise ValueError(f"DB 청크 {chunks}건, 파일 청크 {len(data.chunks)}건")
    model = data.embeddings[0]
    cur.execute("""SELECT count(*), count(*) FILTER (WHERE e.input_hash <> encode(sha256(
                       convert_to(c.embedding_text, 'UTF8')), 'hex'))
                   FROM chunk_embeddings e JOIN chunks c USING (run_id, chunk_id)
                   WHERE e.run_id = %s AND e.model_digest = %s AND e.dimensions = %s
                     AND e.input_format = %s""",
                (data.run_id, model["model_digest"], model["dimensions"], model["input_format"]))
    vectors, mismatched = cur.fetchone()
    if vectors != chunks or mismatched:
        raise ValueError(f"청크 {chunks}건에 벡터 {vectors}건, 입력 해시 불일치 {mismatched}건")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="chunks.jsonl 파일 또는 폴더")
    parser.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--dsn", default=DEFAULT_DSN, help="libpq 접속 문자열(비밀번호 제외)")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.chunks.jsonl")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("chunks.jsonl 파일이 없습니다.")

    failed = 0
    with psycopg.connect(args.dsn, autocommit=True) as conn:
        for file in files:
            try:
                print(file, load(conn, read_input(file, args.embeddings_dir, args.runs_dir)))
            except (OSError, ValueError, KeyError, psycopg.Error) as error:
                print(f"적재 실패 [{file}]: {error}")
                failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
