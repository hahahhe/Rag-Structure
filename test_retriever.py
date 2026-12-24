import unittest

from embedder import EmbedResult, ModelInfo
from retriever import (INSTRUCTIONS, build_query_input, check_document_embeddings, embed_query,
                       resolve_instruction)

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


if __name__ == "__main__":
    unittest.main()
