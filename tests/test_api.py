import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import psycopg
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import MAX_QUESTION_CHARS, DocumentOut
from api.service import list_documents
from rag.answer import ChatModel, generate_answer
from rag.embedder import ModelInfo
from tests import test_retriever
from tests.test_answer import FakeChat, make_context

MODEL = ModelInfo("fake", "sha256:aaa", 3)


class DocumentsRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_ok(self) -> None:
        with mock.patch("api.main.ollama_model_info", return_value=MODEL), \
                mock.patch("api.main.psycopg.connect"), \
                mock.patch("api.main.list_documents", return_value=[]):
            response = self.client.get("/api/documents")
        self.assertEqual((response.status_code, response.json()), (200, []))

    def test_ollama_unavailable(self) -> None:
        with mock.patch("api.main.ollama_model_info", side_effect=OSError("refused")), \
                self.assertLogs("uvicorn.error", "ERROR"):
            response = self.client.get("/api/documents")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Ollama", response.json()["detail"])

    def test_db_unavailable(self) -> None:
        with mock.patch("api.main.ollama_model_info", return_value=MODEL), \
                mock.patch("api.main.psycopg.connect", side_effect=psycopg.OperationalError("secret host")), \
                self.assertLogs("uvicorn.error", "ERROR"):
            response = self.client.get("/api/documents")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret host", response.text)  # 접속 정보는 응답에 싣지 않는다


def document(document_id: str, searchable: bool = True) -> DocumentOut:
    now = datetime.now(timezone.utc)
    return DocumentOut(document_id=document_id, name=f"{document_id}.docx", source_bytes=1, registered_at=now,
                       indexed_at=now, chunk_count=2, searchable=searchable)


class AskRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)  # with 없이 쓰면 lifespan이 돌지 않아 실제 Reranker를 올리지 않는다
        app.state.reranker = mock.Mock(device="cpu")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "answers.jsonl"
        reranked, context = make_context(2)  # 후보의 document_id는 "d"
        answer = generate_answer("질문?", context, FakeChat("답[2]"), ChatModel("fake-llm", "sha256:bbb", None))
        self.mocks = {}
        for name, value in {"ollama_model_info": MODEL, "ollama_chat_model": None, "psycopg.connect": mock.MagicMock(),
                            "list_documents": [document("d"), document("old", searchable=False)],
                            "answer_question": (answer, reranked), "record_row": {"answer": "답[2]"}}.items():
            patcher = mock.patch(f"api.main.{name}", return_value=value)
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("api.main.DEFAULT_OUTPUT", self.log)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ok(self) -> None:
        response = self.client.post("/api/ask", json={"question": "  질문?  ", "document_ids": ["d"]})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["answer"], body["no_answer"]), ("답[2]", False))
        self.assertEqual([(s["number"], s["cited"], s["document_name"], s["text"]) for s in body["sources"]],
                         [(1, False, "d.docx", "본문1"), (2, True, "d.docx", "본문2")])
        call = self.mocks["answer_question"].call_args
        self.assertEqual((call.args[0], call.kwargs["document_ids"]), ("질문?", ["d"]))
        self.assertEqual(json.loads(self.log.read_text(encoding="utf-8"))["document_ids"], ["d"])

    def test_all_documents(self) -> None:
        self.assertEqual(self.client.post("/api/ask", json={"question": "질문?"}).status_code, 200)
        self.assertIsNone(self.mocks["answer_question"].call_args.kwargs["document_ids"])

    def test_rejected_requests(self) -> None:
        cases = [({"question": "  "}, 422), ({"question": "가" * (MAX_QUESTION_CHARS + 1)}, 422),
                 ({"question": "q", "document_ids": []}, 422), ({"question": "q", "document_ids": ["x"]}, 404),
                 ({"question": "q", "document_ids": ["d", "old"]}, 409)]
        for payload, status in cases:
            with self.subTest(status=status, payload=str(payload)[:60]):
                self.assertEqual(self.client.post("/api/ask", json=payload).status_code, status)
        self.mocks["answer_question"].assert_not_called()

    def test_pipeline_errors(self) -> None:
        cases = [(psycopg.OperationalError("x"), 503), (OSError("x"), 503), (ValueError("한도 초과"), 500)]
        for error, status in cases:
            self.mocks["answer_question"].side_effect = error
            with self.subTest(error=type(error).__name__), self.assertLogs("uvicorn.error", "ERROR"):
                self.assertEqual(self.client.post("/api/ask", json={"question": "q"}).status_code, status)

    def test_log_failure_still_answers(self) -> None:
        with mock.patch("api.main.append_jsonl", side_effect=OSError("disk")), \
                self.assertLogs("uvicorn.error", "ERROR"):
            self.assertEqual(self.client.post("/api/ask", json={"question": "q"}).status_code, 200)


@unittest.skipUnless(os.environ.get("RAG_TEST_DSN"), "RAG_TEST_DSN이 없어 DB 테스트를 건너뜁니다")
class ListDocumentsDatabaseTest(unittest.TestCase):
    SCHEMA = "rag_api_test"
    # 검색 테스트의 적재 도우미를 그대로 쓴다(상속하면 그 테스트까지 다시 돈다)
    setUp = test_retriever.SearchDatabaseTest.setUp
    tearDown = test_retriever.SearchDatabaseTest.tearDown
    load_run = test_retriever.SearchDatabaseTest.load_run

    def test_latest_run_and_searchable(self) -> None:
        self.load_run("a", ["가"], [[1.0, 0.0, 0.0]], document_id="doc-a")
        self.load_run("a2", ["가", "나"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], document_id="doc-a")
        self.load_run("b", ["다"], [[1.0, 0.0, 0.0]], digest="sha256:old", document_id="doc-b")
        documents = {d.document_id: d for d in list_documents(self.conn, MODEL)}
        self.assertEqual(sorted(documents), ["doc-a", "doc-b"])
        self.assertEqual((documents["doc-a"].chunk_count, documents["doc-a"].searchable), (2, True))
        self.assertFalse(documents["doc-b"].searchable)
        self.assertNotIn("/", documents["doc-a"].name)

    def test_empty_database(self) -> None:
        self.assertEqual(list_documents(self.conn, MODEL), [])
        self.conn.execute(f"DROP SCHEMA {self.SCHEMA} CASCADE")
        self.conn.execute(f"CREATE SCHEMA {self.SCHEMA}")
        self.conn.execute(f"SET search_path TO {self.SCHEMA}")  # 테이블이 아예 없는 상태
        self.assertEqual(list_documents(self.conn, MODEL), [])


if __name__ == "__main__":
    unittest.main()
