"""질문 임베딩. (다음 단계에서 pgvector 후보 검색을 이 파일에 추가한다.)

python retriever.py "안전관리 중점기관은 어떻게 지정하나요?"
python retriever.py "…" --instruction regulation
python retriever.py "…" --instruction none
python retriever.py "…" --instruction-text "Given a ..., retrieve ..."

- 문서와 같은 임베딩 모델·차원을 쓴다. 질문에만 지시문을 붙인다(Qwen3-Embedding 권장 방식).
- 지시문은 Qwen 권장대로 영어로 쓴다. 질문은 한국어 그대로 둔다.
- DB의 문서 벡터와 모델 digest·차원이 다르면 검색 전에 멈춘다.
"""
import argparse
import time
from dataclasses import dataclass

import psycopg

from embedder import EmbedFn, ModelInfo, ollama_embedder, ollama_model_info, validate_batch
from loader import DEFAULT_DSN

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--instruction", choices=list(INSTRUCTIONS), default=DEFAULT_INSTRUCTION,
                        help="미리 정한 지시문 (기본: general)")
    parser.add_argument("--instruction-text", help="지시문을 직접 지정 (--instruction보다 우선)")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dsn", default=DEFAULT_DSN, help="libpq 접속 문자열(비밀번호 제외)")
    args = parser.parse_args()

    try:
        instruction = resolve_instruction(args.instruction, args.instruction_text)
        model = ollama_model_info(args.model, args.ollama_url, None)
        with psycopg.connect(args.dsn) as conn:
            matched = check_document_embeddings(conn, model)
        query = embed_query(args.question, ollama_embedder(args.model, args.ollama_url), model, instruction)
    except (OSError, ValueError, psycopg.Error) as error:
        raise SystemExit(f"질문 임베딩 실패: {error}")
    print(f"입력:\n{query.input_text}")
    print(f"모델 {model.name} ({model.digest[:12]}…), {len(query.vector)}차원, "
          f"토큰 {query.prompt_tokens}, {query.seconds}초, 같은 모델의 문서 벡터 {matched}건")


if __name__ == "__main__":
    main()
