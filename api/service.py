"""라우트에서 쓰는 조회·처리 함수. HTTP를 모르게 두어 DB만으로 테스트한다."""
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from api.schemas import AskResponse, DocumentOut, SourceOut
from rag.answer import Answer
from rag.embedder import INPUT_FORMAT, ModelInfo
from rag.reranker import RerankResult

# 검색(rag.retriever.SEARCH_SQL)과 같은 기준: 문서마다 가장 최근에 ready가 된 실행.
# 기준이 다르면 목록에 보이는 문서와 실제 검색 대상이 어긋난다.
DOCUMENTS_SQL = """
WITH latest AS (
    SELECT DISTINCT ON (document_id) run_id, document_id, ready_at, chunk_count
    FROM index_runs
    WHERE status = 'ready'
    ORDER BY document_id, ready_at DESC, run_id
)
SELECT d.document_id, d.source_file, d.source_bytes, d.registered_at,
       latest.ready_at AS indexed_at, latest.chunk_count,
       EXISTS (SELECT 1 FROM chunk_embeddings e
               WHERE e.run_id = latest.run_id
                 AND e.model_digest = %(digest)s
                 AND e.dimensions = %(dimensions)s
                 AND e.input_format = %(input_format)s) AS searchable
FROM latest
JOIN document_revisions d USING (document_id)
ORDER BY d.registered_at DESC, d.document_id
"""


def list_documents(conn: psycopg.Connection, model: ModelInfo) -> list[DocumentOut]:
    """적재가 끝난 문서 목록, 최근 등록 순. 아직 한 번도 적재하지 않은 DB면 빈 목록."""
    params = {"digest": model.digest, "dimensions": model.dimensions, "input_format": INPUT_FORMAT}
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(DOCUMENTS_SQL, params).fetchall()
    except psycopg.errors.UndefinedTable:  # 테이블은 loader가 처음 적재할 때 만든다
        return []
    return [DocumentOut(name=Path(row.pop("source_file")).name, **row) for row in rows]


class UnknownDocument(Exception):
    """목록에 없는 document_id를 골랐다."""


class NotSearchable(Exception):
    """고른 문서에 현재 임베딩 모델의 벡터가 없다."""


def check_selection(documents: Sequence[DocumentOut], document_ids: Sequence[str] | None) -> None:
    """검색은 모르는 ID나 벡터 없는 문서를 조용히 빼므로 여기서 막는다. None(전체)은 검사하지 않는다."""
    if document_ids is None:
        return
    known = {d.document_id: d for d in documents}
    unknown = [i for i in document_ids if i not in known]
    if unknown:
        raise UnknownDocument(f"없는 문서입니다: {', '.join(unknown)}")
    blocked = [known[i].name for i in document_ids if not known[i].searchable]
    if blocked:
        raise NotSearchable(f"현재 임베딩 모델로 검색할 수 없는 문서입니다: {', '.join(blocked)}")


def to_response(answer: Answer, reranked: RerankResult, documents: Sequence[DocumentOut],
                total_seconds: float) -> AskResponse:
    """답변에 근거 본문과 문서 이름을 붙인다. 근거에는 인용하지 않은 것도 모두 담는다."""
    names = {d.document_id: d.name for d in documents}
    candidates = {(r.candidate.run_id, r.candidate.chunk_id): r.candidate for r in reranked.top}
    cited = set(answer.citations.cited)
    sources: list[SourceOut] = []
    for s in answer.context.sources:
        c = candidates[s.run_id, s.chunk_id]
        sources.append(SourceOut(
            number=s.number, cited=s.number in cited, document_id=c.document_id,
            document_name=names.get(c.document_id, c.document_id), label=s.label, heading=s.heading,
            text=c.text, score=s.rerank_score, run_id=s.run_id, chunk_id=s.chunk_id))
    search = reranked.search
    seconds = {"embed": search.query.seconds, "search": search.seconds, "rerank": reranked.seconds,
               "generate": answer.chat.seconds, "total": round(total_seconds, 3)}
    return AskResponse(answer=answer.chat.content.strip(), no_answer=answer.citations.no_answer,
                       sources=sources, invalid_citations=answer.citations.invalid,
                       warnings=answer.warnings, seconds=seconds)
