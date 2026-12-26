"""API 요청·응답 타입. 프론트엔드의 TypeScript 타입은 여기서 만든 OpenAPI 명세를 기준으로 한다."""
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

# 질문 길이 상한. 입력 한도(num_ctx - num_predict - 근거 예산 - 규칙 문장)에 여유가 있는 값이다.
MAX_QUESTION_CHARS = 1000


class DocumentOut(BaseModel):
    document_id: str          # 원본 파일 SHA-256
    name: str                 # 원본 파일 이름. 예: Guideline.docx
    source_bytes: int
    registered_at: datetime
    indexed_at: datetime      # 검색에 쓰는 실행이 ready가 된 시각
    chunk_count: int
    searchable: bool          # 현재 임베딩 모델의 벡터가 있는지


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                               max_length=MAX_QUESTION_CHARS)]
    # None이면 전체 문서. 빈 목록은 "전체"로 바꾸지 않고 거부한다.
    document_ids: Annotated[list[str], Field(min_length=1)] | None = None


class SourceOut(BaseModel):
    number: int               # 답변의 [번호]
    cited: bool
    document_id: str
    document_name: str
    label: str                # 예: 제14조
    heading: str              # 제목 경로
    text: str                 # 청크 본문
    score: float              # Reranker 점수 0~1
    run_id: str
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    no_answer: bool
    sources: list[SourceOut]
    invalid_citations: list[int]
    warnings: list[str]
    seconds: dict[str, float]  # embed, search, rerank, generate, total
