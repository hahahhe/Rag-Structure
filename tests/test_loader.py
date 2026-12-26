"""loader.py 테스트. DB 적재 테스트는 RAG_TEST_DSN이 있을 때만 별도 스키마에서 돈다.

$env:RAG_TEST_DSN = "host=127.0.0.1 port=5433 dbname=rag user=rag"
"""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from rag.embedder import INPUT_FORMAT, input_hash
from rag.loader import SCHEMA_FILE, LoadInput, check_input, file_sha256, link_rows, load, vector_literal

RUN = {"source_file": "data/Doc.docx", "source_sha256": "doc", "source_bytes": 10, "parse_id": "p"}


def make_chunks() -> list[dict]:
    chunks = [{
        "chunk_id": f"p:c{i:04d}", "document_id": "doc", "parse_id": "p", "source_file": "data/Doc.docx",
        "order": i, "content_type": "text", "section_path": ["제1장"], "parent_id": None,
        "previous_chunk_id": None, "next_chunk_id": None, "caption": None,
        "text": text, "embedding_text": "제1장\n" + text, "token_count": 5, "split_methods": ["block"],
        "source": {"block_ids": [f"p:#/texts/{i}"], "ranges": []},
    } for i, text in enumerate(["“안전관리”란 위험을 줄이는 활동을 말한다.",
                                "제1조와 법 제5조에 따른 안전관리를 한다."])]
    chunks[0]["defines"] = [{"term": "안전관리", "start": 0, "end": 24}]
    chunks[1]["references"] = [
        {"raw": "제1조", "start": 0, "end": 3, "cite": {"article": "1"}, "type": "internal",
         "target": {"scope": "본칙", "article": "1"}, "chunk_ids": ["p:c0000", "p:c0001"]},
        {"raw": "법 제5조", "start": 5, "end": 10, "cite": {"law": "X", "article": "5"},
         "type": "external", "target": None, "chunk_ids": [], "unresolved": "external"},
    ]
    chunks[1]["term_uses"] = [{"term": "안전관리", "positions": [{"start": 15, "end": 19}],
                               "chunk_id": "p:c0000", "start": 0, "end": 24}]
    return chunks


def make_embeddings(chunks: list[dict], digest: str = "sha256:aaa") -> list[dict]:
    return [{"chunk_id": c["chunk_id"], "document_id": "doc", "parse_id": "p", "model": "fake",
             "model_digest": digest, "dimensions": 3, "input_format": INPUT_FORMAT,
             "input_hash": input_hash(c["embedding_text"]), "vector": [1.0, 0.0, 0.0]} for c in chunks]


class CheckInputTest(unittest.TestCase):
    def test_ok(self) -> None:
        chunks = make_chunks()
        check_input(RUN, chunks, make_embeddings(chunks))

    def test_stale_embedding(self) -> None:
        chunks = make_chunks()
        embeddings = make_embeddings(chunks)
        chunks[1]["embedding_text"] += " 수정"
        with self.assertRaisesRegex(ValueError, "input_hash"):
            check_input(RUN, chunks, embeddings)

    def test_missing_embedding(self) -> None:
        chunks = make_chunks()
        with self.assertRaisesRegex(ValueError, "맞지 않습니다"):
            check_input(RUN, chunks, make_embeddings(chunks)[:1])

    def test_other_parse(self) -> None:
        chunks = make_chunks()
        with self.assertRaisesRegex(ValueError, "parse_id"):
            check_input(RUN | {"parse_id": "q"}, chunks, make_embeddings(chunks))

    def test_mixed_models(self) -> None:
        chunks = make_chunks()
        embeddings = make_embeddings(chunks)
        embeddings[1]["model_digest"] = "sha256:bbb"
        with self.assertRaisesRegex(ValueError, "여러 개"):
            check_input(RUN, chunks, embeddings)


class RowsTest(unittest.TestCase):
    def test_link_rows(self) -> None:
        rows = list(link_rows("r", make_chunks()))
        # 내부 참조 2개 도착 + 외부 참조 1행(NULL) + 용어 사용 1행
        self.assertEqual([(r[2], r[3], r[4]) for r in rows], [
            ("reference", "p:c0000", "제1조"),
            ("reference", "p:c0001", "제1조"),
            ("reference", None, "법 제5조"),
            ("term_use", "p:c0000", "안전관리"),
        ])
        self.assertEqual(rows[3][7].obj["position"], {"start": 15, "end": 19})

    def test_vector_literal(self) -> None:
        self.assertEqual(vector_literal([1, 0.5, -2.25e-5]), "[1.0,0.5,-2.25e-05]")


@unittest.skipUnless(os.environ.get("RAG_TEST_DSN"), "RAG_TEST_DSN이 없어 DB 테스트를 건너뜁니다")
class DatabaseTest(unittest.TestCase):
    SCHEMA = "rag_loader_test"

    def setUp(self) -> None:
        import psycopg
        self.conn = psycopg.connect(os.environ["RAG_TEST_DSN"], autocommit=True)
        self.conn.execute(f"DROP SCHEMA IF EXISTS {self.SCHEMA} CASCADE")
        self.conn.execute(f"CREATE SCHEMA {self.SCHEMA}")
        self.conn.execute(f"SET search_path TO {self.SCHEMA}, public")
        # 롤백 테스트에서 테이블까지 사라지지 않도록 스키마를 먼저 만들어 둔다
        self.conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "Doc.chunks.jsonl"
        self.chunks = make_chunks()
        path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in self.chunks),
                        encoding="utf-8")
        self.data = LoadInput(path, file_sha256(path), RUN, self.chunks, make_embeddings(self.chunks))

    def tearDown(self) -> None:
        self.conn.execute(f"DROP SCHEMA IF EXISTS {self.SCHEMA} CASCADE")
        self.conn.close()
        self.tmp.cleanup()

    def count(self, table: str) -> int:
        return self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    def test_load_is_idempotent_and_adds_models(self) -> None:
        stats = load(self.conn, self.data)
        self.assertEqual(stats, {"new_run": True, "chunks": 2, "links": 4, "embeddings": 2})
        self.assertEqual(self.conn.execute("SELECT status FROM index_runs").fetchone()[0], "ready")

        self.assertEqual(load(self.conn, self.data), {"new_run": False, "embeddings": 0})
        self.assertEqual((self.count("chunks"), self.count("chunk_links"),
                          self.count("chunk_embeddings")), (2, 4, 2))

        other = LoadInput(self.data.chunks_path, self.data.run_id, RUN, self.chunks,
                          make_embeddings(self.chunks, "sha256:bbb"))
        self.assertEqual(load(self.conn, other), {"new_run": False, "embeddings": 2})
        self.assertEqual(self.count("chunk_embeddings"), 4)

    def test_search(self) -> None:
        load(self.conn, self.data)
        row = self.conn.execute("""SELECT chunk_id, embedding <=> '[1,0,0]' FROM chunk_embeddings
                                   ORDER BY 2, 1 LIMIT 1""").fetchone()
        self.assertEqual(row, ("p:c0000", 0.0))

    def test_failure_rolls_back(self) -> None:
        bad = copy.deepcopy(self.data.embeddings)
        bad[1]["vector"] = [1.0, 0.0]  # dimensions=3과 다른 차원: DB CHECK에서 실패
        with self.assertRaises(Exception):
            load(self.conn, LoadInput(self.data.chunks_path, self.data.run_id, RUN, self.chunks, bad))
        self.assertEqual(self.count("index_runs"), 0)
        self.assertEqual(self.count("chunks"), 0)


if __name__ == "__main__":
    unittest.main()
