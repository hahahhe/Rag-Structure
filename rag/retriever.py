"""질문 임베딩 + pgvector 후보 검색.

python -m rag.retriever "안전관리 중점기관은 어떻게 지정하나요?" -k 20
python -m rag.retriever "…" --instruction regulation
python -m rag.retriever "…" --instruction general regulation none     # 지시문별 순위 비교
python -m rag.retriever "…" --instruction-text "Given a ..., retrieve ..."

- 문서와 같은 임베딩 모델·차원을 쓴다. 질문에만 지시문을 붙인다(Qwen3-Embedding 권장 방식).
- 지시문은 Qwen 권장대로 영어로 쓴다. 질문은 한국어 그대로 둔다.
- 검색 대상: ready 상태인 실행 중 문서마다 가장 최근 실행, 질문과 같은 모델·차원·입력 형식의 벡터.
  document_ids를 주면 그 문서들 안에서만 찾는다(생략하면 전체).
- 코사인 거리로 정확 검색하고 유사도 기준값 없이 항상 K개를 돌려준다(걸러내기는 Reranker가 한다).
"""
import argparse
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row

from rag.embedder import (INPUT_FORMAT, EmbedFn, ModelInfo, ollama_embedder, ollama_model_info,
                      validate_batch)
from rag.loader import DEFAULT_DSN, vector_literal

# 질문 입력을 만드는 규칙이 바뀌면 올린다. 문서 쪽 embedder.INPUT_FORMAT과 같은 역할.
QUERY_FORMAT = "instruct-query:v1"

INSTRUCTIONS: dict[str, str | None] = {
    # 특정 문서 종류에 묶이지 않는 기본값
    "general": "Given a question, retrieve relevant passages from the documents that answer the question",
    # 법령·지침처럼 조문으로 된 문서용
    "regulation": "Given a question about rules and regulations, retrieve the articles and clauses "
                  "of the regulation that answer the question",
    "none": None,
}
DEFAULT_INSTRUCTION = "general"


@dataclass(frozen=True)
class QueryEmbedding:
    question: str              # 앞뒤 공백을 지운 원래 질문
    input_text: str            # 지시문을 붙여 실제로 임베딩한 문자열
    instruction: str | None    # 사용한 지시문(없으면 None)
    vector: list[float]
    model: ModelInfo
    prompt_tokens: int
    seconds: float
    query_format: str = QUERY_FORMAT


def resolve_instruction(name: str | None = DEFAULT_INSTRUCTION, text: str | None = None) -> str | None:
    """이름으로 고른 지시문, 또는 직접 준 문장. 직접 준 문장이 우선한다."""
    if text is not None:
        text = " ".join(text.split())
        if not text:
            raise ValueError("빈 지시문입니다")
        return text
    if name not in INSTRUCTIONS:
        raise ValueError(f"알 수 없는 지시문: {name} (가능: {', '.join(INSTRUCTIONS)})")
    return INSTRUCTIONS[name]


def build_query_input(question: str, instruction: str | None) -> str:
    """Qwen3-Embedding 질의 형식. 공식 예시처럼 'Query:' 뒤에 공백을 두지 않는다."""
    question = question.strip()
    if not question:
        raise ValueError("빈 질문입니다")
    return f"Instruct: {instruction}\nQuery:{question}" if instruction else question


def embed_query(question: str, embed: EmbedFn, model: ModelInfo,
                instruction: str | None = INSTRUCTIONS[DEFAULT_INSTRUCTION]) -> QueryEmbedding:
    text = build_query_input(question, instruction)
    started = time.perf_counter()
    result = embed([text])
    seconds = time.perf_counter() - started
    validate_batch([text], result, model.dimensions)
    return QueryEmbedding(question.strip(), text, instruction, result.vectors[0], model,
                          result.prompt_tokens, round(seconds, 3))


def check_document_embeddings(conn: psycopg.Connection, model: ModelInfo) -> int:
    """조회 가능한(ready) 문서 벡터 중 질문과 같은 모델·차원인 벡터 수. 없으면 ValueError.

    이름이 같아도 ollama pull로 모델이 갱신되면 digest가 바뀐다. 그러면 오류 없이
    엉뚱한 검색 결과가 나오므로 검색 전에 막는다.
    """
    rows = conn.execute("""SELECT e.model_digest, e.dimensions, count(*)
                           FROM chunk_embeddings e JOIN index_runs r USING (run_id)
                           WHERE r.status = 'ready'
                           GROUP BY 1, 2 ORDER BY 3 DESC""").fetchall()
    matched = sum(n for digest, dims, n in rows if (digest, dims) == (model.digest, model.dimensions))
    if not matched:
        found = ", ".join(f"{d[:19]}…/{dims}차원 {n}건" for d, dims, n in rows) or "없음"
        raise ValueError(f"질문 모델({model.name} {model.digest[:12]}…, {model.dimensions}차원)과 "
                         f"같은 문서 벡터가 없습니다. DB의 벡터: {found}. 문서를 다시 임베딩·적재하세요.")
    return matched


# ---------------------------------------------------------------- 후보 검색

@dataclass(frozen=True)
class Candidate:
    rank: int                       # 1부터
    similarity: float               # 1 - 코사인 거리
    run_id: str
    chunk_id: str
    document_id: str
    order: int
    section_path: list[str]
    text: str                       # 원문: 근거 구성·답변 생성용
    embedding_text: str             # 제목 경로 + 약칭 치환 본문: Reranker 입력용
    token_count: int                # embedding_text의 임베딩 토크나이저 토큰 수: 근거 예산 어림값
    source: dict[str, Any]          # 원문 위치(block_ids, ranges)
    regulation: dict[str, Any] | None  # address, references, defines, term_uses

    @property
    def address(self) -> dict[str, Any] | None:
        return (self.regulation or {}).get("address")


@dataclass(frozen=True)
class SearchResult:
    query: QueryEmbedding
    candidates: list[Candidate]
    k: int
    searched_vectors: int           # 조건에 맞아 비교한 벡터 수
    seconds: float                  # 검색 시간(질문 임베딩 시간은 query.seconds)


SEARCH_SQL = """
WITH latest AS (                    -- 문서마다 가장 최근에 ready가 된 실행
    SELECT DISTINCT ON (document_id) run_id, document_id
    FROM index_runs
    WHERE status = 'ready'
      AND (%(document_ids)s::text[] IS NULL OR document_id = ANY(%(document_ids)s::text[]))
    ORDER BY document_id, ready_at DESC, run_id
), scored AS (
    SELECT e.run_id, e.chunk_id, latest.document_id,
           e.embedding <=> %(query)s::public.vector AS distance
    FROM chunk_embeddings e
    JOIN latest USING (run_id)
    WHERE e.model_digest = %(digest)s
      AND e.dimensions = %(dimensions)s
      AND e.input_format = %(input_format)s
)
SELECT s.distance, s.document_id, count(*) OVER () AS searched,
       c.run_id, c.chunk_id, c.ord, c.section_path, c.text, c.embedding_text, c.token_count,
       c.source, c.regulation
FROM scored s
JOIN chunks c USING (run_id, chunk_id)
ORDER BY s.distance, c.run_id, c.ord   -- 점수가 같으면 문서 순서
LIMIT %(k)s
"""


def to_candidate(rank: int, row: dict[str, Any]) -> Candidate:
    return Candidate(rank=rank, similarity=round(1.0 - float(row["distance"]), 6),
                     run_id=row["run_id"], chunk_id=row["chunk_id"], document_id=row["document_id"],
                     order=row["ord"], section_path=list(row["section_path"]), text=row["text"],
                     embedding_text=row["embedding_text"], token_count=row["token_count"],
                     source=row["source"],
                     regulation=row["regulation"])


def search(conn: psycopg.Connection, query: QueryEmbedding, k: int = 20,
           document_ids: Sequence[str] | None = None) -> SearchResult:
    """질문 벡터와 가까운 청크 K개. 같은 모델의 문서 벡터가 없으면 ValueError.

    document_ids가 None이면 전체 문서. 빈 목록은 전체로 바꾸지 않고 ValueError로 막는다.
    """
    if k < 1:
        raise ValueError("k는 1 이상이어야 합니다")
    if document_ids is not None and not document_ids:
        raise ValueError("검색할 문서를 하나 이상 골라야 합니다")
    params = {"query": vector_literal(query.vector), "digest": query.model.digest,
              "dimensions": query.model.dimensions, "input_format": INPUT_FORMAT, "k": k,
              "document_ids": None if document_ids is None else list(document_ids)}
    started = time.perf_counter()
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(SEARCH_SQL, params).fetchall()
    seconds = round(time.perf_counter() - started, 3)
    if not rows:
        check_document_embeddings(conn, query.model)  # 원인을 알려주는 오류를 낸다
        if document_ids is not None:
            raise ValueError("선택한 문서에 검색할 수 있는 벡터가 없습니다")
        raise ValueError(f"입력 형식 {INPUT_FORMAT}의 문서 벡터가 없습니다. 문서를 다시 임베딩·적재하세요.")
    return SearchResult(query, [to_candidate(i, row) for i, row in enumerate(rows, 1)], k,
                        int(rows[0]["searched"]), seconds)


def retrieve(conn: psycopg.Connection, question: str, embed: EmbedFn, model: ModelInfo,
             instruction: str | None = INSTRUCTIONS[DEFAULT_INSTRUCTION], k: int = 20,
             document_ids: Sequence[str] | None = None) -> SearchResult:
    """질문 임베딩(1단계)과 후보 검색(2단계)."""
    return search(conn, embed_query(question, embed, model, instruction), k, document_ids)


# ---------------------------------------------------------------- 출력

def candidate_label(candidate: Candidate) -> str:
    """사람이 읽는 위치. 예: 제5조, 제6조의1, 부칙 <2019. 3. 28.> 제3조, 별표1."""
    address = candidate.address
    if not address:
        return candidate.section_path[-1] if candidate.section_path else f"#{candidate.order}"
    scope, article = address.get("scope", ""), address.get("article")
    if article is None:
        return scope
    number, _, branch = article.partition("의")
    name = f"제{number}조" + (f"의{branch}" if branch else "")
    return name if scope == "본칙" else f"{scope} {name}"


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit(text: str, width: int) -> str:
    """한글 폭(2칸)을 고려해 자르고 채운다."""
    out, used = "", 0
    for ch in text:
        w = display_width(ch)
        if used + w > width:
            break
        out, used = out + ch, used + w
    return out + " " * (width - used)


def print_single(result: SearchResult) -> None:
    query = result.query
    print(f"입력:\n{query.input_text}\n")
    for c in result.candidates:
        body = " ".join(c.text.split())
        print(f"{c.rank:>3}  {c.similarity:.3f}  {fit(candidate_label(c), 28)} {fit(body, 60)}")
    print(f"\n비교한 벡터 {result.searched_vectors}건, 임베딩 {query.seconds}초, 검색 {result.seconds}초")


def print_comparison(results: dict[str, SearchResult]) -> None:
    width = 36  # "부칙 <2019. 3. 28.> 제3조 (0.000)"가 잘리지 않는 폭
    print("순위  " + "".join(fit(name, width) for name in results))
    for i in range(max(len(r.candidates) for r in results.values())):
        cells = []
        for r in results.values():
            c = r.candidates[i] if i < len(r.candidates) else None
            cells.append(fit(f"{candidate_label(c)} ({c.similarity:.3f})" if c else "", width))
        print(f"{i + 1:>4}  " + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=20, help="후보 수 (기본 20)")
    parser.add_argument("--instruction", nargs="+", choices=list(INSTRUCTIONS),
                        default=[DEFAULT_INSTRUCTION],
                        help="미리 정한 지시문. 여러 개를 주면 순위를 나란히 비교한다 (기본: general)")
    parser.add_argument("--instruction-text", help="지시문을 직접 지정 (--instruction 대신 쓴다)")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dsn", default=DEFAULT_DSN, help="libpq 접속 문자열(비밀번호 제외)")
    args = parser.parse_args()

    try:
        if args.instruction_text is not None:
            instructions = {"custom": resolve_instruction(text=args.instruction_text)}
        else:
            instructions = {name: resolve_instruction(name) for name in dict.fromkeys(args.instruction)}
        model = ollama_model_info(args.model, args.ollama_url, None)
        embed = ollama_embedder(args.model, args.ollama_url)
        with psycopg.connect(args.dsn) as conn:
            results = {name: retrieve(conn, args.question, embed, model, instruction, args.k)
                       for name, instruction in instructions.items()}
    except (OSError, ValueError, psycopg.Error) as error:
        raise SystemExit(f"검색 실패: {error}")
    if len(results) == 1:
        print_single(next(iter(results.values())))
    else:
        print_comparison(results)


if __name__ == "__main__":
    main()
