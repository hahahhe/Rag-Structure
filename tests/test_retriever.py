import json
import os
import tempfile
import unittest
from pathlib import Path

from rag.embedder import EmbedResult, ModelInfo
from rag.retriever import (INSTRUCTIONS, Candidate, QueryEmbedding, build_query_input, candidate_label,
                       check_document_embeddings, display_width, embed_query, fit,
                       resolve_instruction, search, to_candidate)

MODEL = ModelInfo("fake", "sha256:aaa", 3)


class FakeEmbedder:
    def __init__(self, vector: list[float] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.vector = vector or [1.0, 0.0, 0.0]

    def __call__(self, texts: list[str]) -> EmbedResult:
        self.calls.append(texts)
        return EmbedResult([self.vector for _ in texts], 7)


class FakeConn:
    """check_document_embeddings가 보내는 집계 쿼리의 결과만 흉내 낸다."""

    def __init__(self, rows: list[tuple[str, int, int]]) -> None:
        self.rows = rows

    def execute(self, sql: str) -> "FakeConn":
        return self

    def fetchall(self) -> list[tuple[str, int, int]]:
        return self.rows


class QueryInputTest(unittest.TestCase):
    def test_format(self) -> None:
        self.assertEqual(build_query_input("  질문?  ", "Do X"), "Instruct: Do X\nQuery:질문?")

    def test_no_instruction(self) -> None:
        self.assertEqual(build_query_input("질문?", None), "질문?")

    def test_empty_question(self) -> None:
        with self.assertRaisesRegex(ValueError, "빈 질문"):
            build_query_input(" \n ", "Do X")


class ResolveInstructionTest(unittest.TestCase):
    def test_presets(self) -> None:
        self.assertEqual(resolve_instruction("general"), INSTRUCTIONS["general"])
        self.assertEqual(resolve_instruction("regulation"), INSTRUCTIONS["regulation"])
        self.assertIsNone(resolve_instruction("none"))
        self.assertNotEqual(INSTRUCTIONS["general"], INSTRUCTIONS["regulation"])

    def test_text_wins_and_is_normalized(self) -> None:
        self.assertEqual(resolve_instruction("regulation", "  Find\n  answers "), "Find answers")

    def test_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "알 수 없는"):
            resolve_instruction("legal")
        with self.assertRaisesRegex(ValueError, "빈 지시문"):
            resolve_instruction("general", "   ")


class EmbedQueryTest(unittest.TestCase):
    def test_embeds_instruction_input(self) -> None:
        fake = FakeEmbedder()
        query = embed_query(" 질문? ", fake, MODEL, "Do X")
        self.assertEqual(fake.calls, [["Instruct: Do X\nQuery:질문?"]])
        self.assertEqual((query.question, query.instruction, query.prompt_tokens), ("질문?", "Do X", 7))
        self.assertEqual(query.vector, [1.0, 0.0, 0.0])

    def test_validates_vector(self) -> None:
        with self.assertRaisesRegex(ValueError, "차원"):
            embed_query("질문?", FakeEmbedder([1.0, 0.0]), MODEL)


class DocumentEmbeddingsTest(unittest.TestCase):
    def test_matched(self) -> None:
        conn = FakeConn([("sha256:aaa", 3, 45), ("sha256:old", 3, 10)])
        self.assertEqual(check_document_embeddings(conn, MODEL), 45)

    def test_digest_or_dimension_mismatch(self) -> None:
        for rows in ([("sha256:old", 3, 45)], [("sha256:aaa", 256, 45)], []):
            with self.assertRaisesRegex(ValueError, "다시 임베딩"):
                check_document_embeddings(FakeConn(rows), MODEL)



def candidate(regulation: dict | None, path: list[str] | None = None) -> Candidate:
    return Candidate(1, 0.9, "r", "p:c0000", "d", 0, path or [], "t", "t", 1, {}, regulation)


class LabelTest(unittest.TestCase):
    def test_addresses(self) -> None:
        cases = [({"scope": "본칙", "article": "5"}, "제5조"),
                 ({"scope": "본칙", "article": "6의1"}, "제6조의1"),
                 ({"scope": "부칙 <2019. 3. 28.>", "article": "3"}, "부칙 <2019. 3. 28.> 제3조"),
                 ({"scope": "별표1"}, "별표1")]
        for address, label in cases:
            self.assertEqual(candidate_label(candidate({"address": address})), label)

    def test_without_address(self) -> None:
        self.assertEqual(candidate_label(candidate(None, ["1장", "개요"])), "개요")
        self.assertEqual(candidate_label(candidate({"references": []})), "#0")

    def test_fit_counts_korean_as_two(self) -> None:
        self.assertEqual(display_width("제5조 a"), 7)
        self.assertEqual(fit("제5조(목적)", 6), "제5조(")
        self.assertEqual(fit("제5조(목적)", 7), "제5조( ")  # 다음 글자(2칸)가 안 들어가면 공백으로 채운다
        self.assertEqual(display_width(fit("가나다", 10)), 10)


class ToCandidateTest(unittest.TestCase):
    def test_similarity_from_distance(self) -> None:
        row = {"distance": 0.25, "run_id": "r", "chunk_id": "c", "document_id": "d", "ord": 3,
               "section_path": ("A",), "text": "t", "embedding_text": "A\nt", "token_count": 2, "source": {},
               "regulation": None}
        c = to_candidate(2, row)
        self.assertEqual((c.rank, c.similarity, c.order, c.section_path), (2, 0.75, 3, ["A"]))


def query(vector: list[float], digest: str = "sha256:aaa") -> QueryEmbedding:
    return QueryEmbedding("q", "q", None, vector, ModelInfo("fake", digest, 3), 1, 0.0)


@unittest.skipUnless(os.environ.get("RAG_TEST_DSN"), "RAG_TEST_DSN이 없어 DB 테스트를 건너뜁니다")
class SearchDatabaseTest(unittest.TestCase):
    SCHEMA = "rag_retriever_test"

    def setUp(self) -> None:
        import psycopg
        from rag.loader import SCHEMA_FILE
        self.conn = psycopg.connect(os.environ["RAG_TEST_DSN"], autocommit=True)
        self.conn.execute(f"DROP SCHEMA IF EXISTS {self.SCHEMA} CASCADE")
        self.conn.execute(f"CREATE SCHEMA {self.SCHEMA}")
        self.conn.execute(f"SET search_path TO {self.SCHEMA}, public")
        self.conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.conn.execute(f"DROP SCHEMA IF EXISTS {self.SCHEMA} CASCADE")
        self.conn.close()
        self.tmp.cleanup()

    def load_run(self, name: str, texts: list[str], vectors: list[list[float]],
                 digest: str = "sha256:aaa", document_id: str | None = None) -> str:
        from rag.loader import LoadInput, file_sha256, load
        from tests.test_loader import RUN, make_chunks, make_embeddings
        chunks = make_chunks()[:len(texts)]
        for c, text in zip(chunks, texts):
            c["text"] = text
            c["embedding_text"] = text
            c.pop("references", None)
            c.pop("term_uses", None)
        embeddings = make_embeddings(chunks, digest)
        for e, v in zip(embeddings, vectors):
            e["vector"] = v
        path = Path(self.tmp.name) / f"{name}.chunks.jsonl"
        path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
        run = {**RUN, "source_sha256": document_id} if document_id else RUN
        data = LoadInput(path, file_sha256(path), run, chunks, embeddings)
        load(self.conn, data)
        return data.run_id

    def test_orders_by_similarity(self) -> None:
        self.load_run("a", ["가", "나"], [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        result = search(self.conn, query([1.0, 0.0, 0.0]), k=5)
        self.assertEqual([(c.rank, c.text, c.similarity) for c in result.candidates],
                         [(1, "나", 1.0), (2, "가", 0.0)])
        self.assertEqual(result.searched_vectors, 2)

    def test_only_latest_ready_run(self) -> None:
        self.load_run("old", ["옛것", "옛것2"], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = self.load_run("new", ["새것", "새것2"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        result = search(self.conn, query([1.0, 0.0, 0.0]))
        self.assertEqual({c.run_id for c in result.candidates}, {new})
        # 최근 실행이 loading이면 그 실행은 빼고 이전 ready 실행을 쓴다
        self.conn.execute("UPDATE index_runs SET status = 'loading' WHERE run_id = %s", (new,))
        result = search(self.conn, query([1.0, 0.0, 0.0]))
        self.assertEqual([c.text for c in result.candidates], ["옛것", "옛것2"])

    def test_ties_keep_document_order(self) -> None:
        self.load_run("a", ["첫째", "둘째"], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual([c.text for c in search(self.conn, query([1.0, 0.0, 0.0])).candidates],
                         ["첫째", "둘째"])

    def test_other_model_is_error(self) -> None:
        self.load_run("a", ["가"], [[1.0, 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "다시 임베딩"):
            search(self.conn, query([1.0, 0.0, 0.0], digest="sha256:zzz"))

    def test_document_filter(self) -> None:
        self.load_run("a", ["가"], [[1.0, 0.0, 0.0]], document_id="doc-a")
        self.load_run("b", ["나"], [[0.0, 1.0, 0.0]], document_id="doc-b")
        self.load_run("c", ["다"], [[0.0, 0.0, 1.0]], document_id="doc-c")

        def found(document_ids: list[str] | None) -> list[str]:
            result = search(self.conn, query([1.0, 0.0, 0.0]), document_ids=document_ids)
            self.assertEqual(result.searched_vectors, len(result.candidates))
            return [c.document_id for c in result.candidates]

        self.assertEqual(sorted(found(None)), ["doc-a", "doc-b", "doc-c"])
        self.assertEqual(found(["doc-b"]), ["doc-b"])  # 더 가까운 다른 문서가 있어도 고른 문서만
        self.assertEqual(sorted(found(["doc-b", "doc-c"])), ["doc-b", "doc-c"])
        with self.assertRaisesRegex(ValueError, "선택한 문서"):
            found(["없는 문서"])

    def test_empty_document_filter_is_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "하나 이상"):
            search(self.conn, query([1.0, 0.0, 0.0]), document_ids=[])

    def test_k_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "k는"):
            search(self.conn, query([1.0, 0.0, 0.0]), k=0)


if __name__ == "__main__":
    unittest.main()
