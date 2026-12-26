import math
import os
import unittest

from rag.embedder import ModelInfo
from rag.reranker import (DEFAULT_RERANK_INSTRUCTION, QwenReranker, build_rerank_content, check_scores,
                      rerank)
from rag.retriever import Candidate, QueryEmbedding, SearchResult


def candidate(rank: int, text: str) -> Candidate:
    return Candidate(rank=rank, similarity=1.0 - rank / 100, run_id="r", chunk_id=f"c{rank}",
                     document_id="d", order=rank, section_path=["A"], text=text,
                     embedding_text=f"A\n{text}", token_count=1, source={}, regulation=None)


def search_result(texts: list[str], instruction: str | None = "Do X") -> SearchResult:
    query = QueryEmbedding("질문?", "…", instruction, [1.0], ModelInfo("fake", "sha256:aaa", 1), 1, 0.0)
    return SearchResult(query, [candidate(i, t) for i, t in enumerate(texts, 1)], len(texts), len(texts), 0.0)


class FakeReranker:
    """문서마다 미리 정한 점수를 돌려주고, 받은 입력을 기록한다."""
    name = "fake-reranker"
    revision = "abc123"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str | None, str, list[str]]] = []

    def score(self, instruction: str | None, query: str, documents: list[str]) -> list[float]:
        self.calls.append((instruction, query, documents))
        return [self.scores[doc] for doc in documents]


class RerankContentTest(unittest.TestCase):
    def test_format(self) -> None:
        self.assertEqual(build_rerank_content("Do X", "  질문?  ", "본문"),
                         "<Instruct>: Do X\n<Query>: 질문?\n<Document>: 본문")

    def test_default_instruction(self) -> None:
        self.assertTrue(build_rerank_content(None, "q", "d").startswith(
            f"<Instruct>: {DEFAULT_RERANK_INSTRUCTION}\n"))

    def test_empty_query(self) -> None:
        with self.assertRaises(ValueError):
            build_rerank_content("Do X", "  ", "d")


class RerankTest(unittest.TestCase):
    def test_reorders_and_keeps_all(self) -> None:
        found = search_result(["가", "나", "다"])
        fake = FakeReranker({"A\n가": 0.1, "A\n나": 0.9, "A\n다": 0.5})
        result = rerank(found, fake, top_n=2)
        self.assertEqual([r.candidate.text for r in result.ranked], ["나", "다", "가"])
        self.assertEqual([r.rank for r in result.ranked], [1, 2, 3])
        self.assertEqual([r.candidate.rank for r in result.ranked], [2, 3, 1])  # 임베딩 순위 보존
        self.assertEqual([r.candidate.text for r in result.top], ["나", "다"])
        self.assertEqual((result.model, result.revision), ("fake-reranker", "abc123"))

    def test_tie_keeps_embedding_order(self) -> None:
        fake = FakeReranker({"A\n가": 0.5, "A\n나": 0.5, "A\n다": 0.7})
        result = rerank(search_result(["가", "나", "다"]), fake)
        self.assertEqual([r.candidate.text for r in result.ranked], ["다", "가", "나"])

    def test_inputs(self) -> None:
        fake = FakeReranker({"A\n가": 0.5})
        rerank(search_result(["가"], instruction="Do X"), fake)
        self.assertEqual(fake.calls, [("Do X", "질문?", ["A\n가"])])  # 1단계 지시문, embedding_text

    def test_instruction_override_and_default(self) -> None:
        fake = FakeReranker({"A\n가": 0.5})
        self.assertEqual(rerank(search_result(["가"]), fake, instruction="Do Y").instruction, "Do Y")
        self.assertEqual(rerank(search_result(["가"], instruction=None), fake).instruction,
                         DEFAULT_RERANK_INSTRUCTION)

    def test_top_n_larger_than_candidates(self) -> None:
        fake = FakeReranker({"A\n가": 0.5})
        self.assertEqual(len(rerank(search_result(["가"]), fake, top_n=5).top), 1)

    def test_top_n_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            rerank(search_result(["가"]), FakeReranker({"A\n가": 0.5}), top_n=0)


class CheckScoresTest(unittest.TestCase):
    def test_valid(self) -> None:
        check_scores([0.0, 0.5, 1.0], 3)

    def test_invalid(self) -> None:
        for scores in ([0.5], [0.5, 1.2], [0.5, -0.1], [0.5, math.nan]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                check_scores(scores, 2)


class FakeTokenizer:
    """글자 하나를 토큰 하나로 센다."""

    def __call__(self, texts: list[str], add_special_tokens: bool = True) -> dict[str, list[list[int]]]:
        return {"input_ids": [[ord(ch) for ch in text] for text in texts]}


class EncodeTest(unittest.TestCase):
    def make(self, max_length: int) -> QwenReranker:
        reranker = object.__new__(QwenReranker)  # 모델을 불러오지 않고 encode만 시험한다
        reranker.tokenizer = FakeTokenizer()
        reranker.prefix_ids, reranker.suffix_ids = [1, 2], [3]
        reranker.max_length = max_length
        return reranker

    def test_wraps_with_prefix_and_suffix(self) -> None:
        [ids] = self.make(1000).encode("I", "q", ["d"])
        content = build_rerank_content("I", "q", "d")
        self.assertEqual(ids, [1, 2] + [ord(ch) for ch in content] + [3])

    def test_too_long_raises_instead_of_truncating(self) -> None:
        length = len(build_rerank_content("I", "q", "d")) + 3
        self.make(length).encode("I", "q", ["d"])
        with self.assertRaisesRegex(ValueError, "한도"):
            self.make(length - 1).encode("I", "q", ["d"])


@unittest.skipUnless(os.environ.get("RAG_TEST_RERANKER"), "RAG_TEST_RERANKER가 없어 모델 테스트를 건너뜁니다")
class QwenRerankerTest(unittest.TestCase):
    """실제 모델(캐시에 있어야 함). 모델 카드 예시와 왼쪽 패딩을 확인한다."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reranker = QwenReranker(batch_size=2)

    def test_model_card_example(self) -> None:
        docs = ["The capital of China is Beijing.",
                "Gravity is a force that attracts two bodies towards each other."]
        yes, no = self.reranker.score(None, "What is the capital of China?", docs)
        self.assertGreater(yes, 0.9)
        self.assertLess(no, 0.1)

    def test_batch_matches_single(self) -> None:
        docs = ["짧은 문장.", "긴 문장 " * 50, "중간 길이 문장 " * 10]
        batch = self.reranker.score(None, "질문", docs)
        single = [self.reranker.score(None, "질문", [d])[0] for d in docs]
        for b, s in zip(batch, single):
            self.assertAlmostEqual(b, s, places=5)


if __name__ == "__main__":
    unittest.main()
