"""HTTP API.

python -m uvicorn api.main:app --host 127.0.0.1 --port 8000     # 문서: http://127.0.0.1:8000/docs

- 로그인이 없으므로 127.0.0.1에만 연다.
- DB 비밀번호는 CLI와 같이 PGPASSWORD 환경변수나 pgpass.conf로 받는다.
- Reranker는 서버를 시작할 때 한 번만 올린다. 그래서 시작에 시간이 걸린다.
- 질문은 한 번에 하나씩 처리한다(GPU 메모리 보호). 뒤 요청은 앞 요청이 끝날 때까지 기다린다.
"""
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException

from api.schemas import AskRequest, AskResponse, DocumentOut
from api.service import NotSearchable, UnknownDocument, check_selection, list_documents, to_response
from rag.answer import (DEFAULT_GENERATOR, DEFAULT_OUTPUT, answer_question, append_jsonl, ollama_chat,
                        ollama_chat_model, record_row)
from rag.embedder import ModelInfo, ollama_embedder, ollama_model_info
from rag.loader import DEFAULT_DSN
from rag.reranker import QwenReranker
from rag.retriever import resolve_instruction

EMBED_MODEL = "qwen3-embedding:0.6b"
OLLAMA_URL = "http://127.0.0.1:11434"

logger = logging.getLogger("uvicorn.error")
gpu_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.reranker = QwenReranker()
    logger.info("Reranker 로드 %.1f초 (%s)", app.state.reranker.load_seconds, app.state.reranker.device)
    yield


app = FastAPI(title="Local Document RAG", lifespan=lifespan)


# 모델 정보는 요청마다 확인한다. 서버가 켜진 채 ollama pull로 모델이 바뀔 수 있다.
def embed_model_info() -> ModelInfo:
    try:
        return ollama_model_info(EMBED_MODEL, OLLAMA_URL, None)
    except (OSError, ValueError) as error:
        logger.error("임베딩 모델 확인 실패: %s", error)
        raise HTTPException(503, "Ollama에서 임베딩 모델을 확인할 수 없습니다") from error


def read_documents(model: ModelInfo) -> list[DocumentOut]:
    try:
        with psycopg.connect(DEFAULT_DSN, connect_timeout=5) as conn:
            return list_documents(conn, model)
    except psycopg.Error as error:
        logger.error("문서 목록 조회 실패: %s", error)
        raise HTTPException(503, "DB에서 문서 목록을 읽을 수 없습니다") from error


@app.get("/api/documents")
def get_documents() -> list[DocumentOut]:
    return read_documents(embed_model_info())


# async가 아닌 def: 모델 호출이 오래 막히므로 스레드에서 돌려야 다른 요청(문서 목록)이 멈추지 않는다.
@app.post("/api/ask")
def ask(request: AskRequest) -> AskResponse:
    started = time.perf_counter()
    model = embed_model_info()
    documents = read_documents(model)
    try:
        check_selection(documents, request.document_ids)
    except UnknownDocument as error:
        raise HTTPException(404, str(error)) from error
    except NotSearchable as error:
        raise HTTPException(409, str(error)) from error

    reranker = app.state.reranker
    try:
        generator = ollama_chat_model(DEFAULT_GENERATOR, OLLAMA_URL)
        with gpu_lock:
            answer, reranked = answer_question(
                request.question, dsn=DEFAULT_DSN, embed=ollama_embedder(EMBED_MODEL, OLLAMA_URL),
                embed_model=model, reranker=reranker, chat=ollama_chat(DEFAULT_GENERATOR, OLLAMA_URL),
                generator=generator, instruction=resolve_instruction(), document_ids=request.document_ids)
            row = record_row(answer, reranked, reranker.device)
            row["document_ids"] = request.document_ids
            try:
                append_jsonl(row, DEFAULT_OUTPUT)
            except OSError as error:  # 기록에 실패해도 만든 답은 돌려준다
                logger.error("실행 기록 저장 실패: %s", error)
    except psycopg.Error as error:
        logger.error("검색 실패: %s", error)
        raise HTTPException(503, "DB에서 검색할 수 없습니다") from error
    except OSError as error:
        logger.error("Ollama 호출 실패: %s", error)
        raise HTTPException(503, "Ollama를 호출할 수 없습니다") from error
    except ValueError as error:  # 파이프라인이 알려주는 원인(생성 실패, 입력 한도 초과 등)
        logger.error("답변 실패: %s", error)
        raise HTTPException(500, str(error)) from error
    return to_response(answer, reranked, documents, time.perf_counter() - started)
