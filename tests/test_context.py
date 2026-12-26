import unittest

from rag.context import Context, build_context, format_source, heading
from rag.embedder import ModelInfo
from rag.reranker import RerankedCandidate, RerankResult
from rag.retriever import Candidate, QueryEmbedding, SearchResult


def candidate(order: int, text: str, tokens: int, path: list[str] | None = None,
              regulation: dict | None = None) -> Candidate:
    return Candidate(rank=order, similarity=0.5, run_id="r", chunk_id=f"p:c{order:04d}", document_id="d",
                     order=order, section_path=path if path is not None else ["제1장 총칙", f"제{order}조(제목)"],
                     text=text, embedding_text="(바뀐 본문)", token_count=tokens,
                     source={"block_ids": [f"b{order}"]}, regulation=regulation)


def rerank_result(cands: list[Candidate], top_n: int = 5) -> RerankResult:
    query = QueryEmbedding("질문?", "…", None, [1.0], ModelInfo("fake", "sha256:aaa", 1), 1, 0.0)
    search = SearchResult(query, cands, len(cands), len(cands), 0.0)
    ranked = [RerankedCandidate(c, round(1.0 - i / 10, 6), i + 1) for i, c in enumerate(cands)]
    return RerankResult(search, ranked, top_n, "fake", "abc", "Do X", 0.0)


class HeadingTest(unittest.TestCase):
    def test_joins_section_path(self) -> None:
        c = candidate(1, "t", 1, ["<별표1> 안전경영책임보고서 포함 내용", "Ⅰ. 전년도 기본현황"])
        self.assertEqual(heading(c), "<별표1> 안전경영책임보고서 포함 내용 > Ⅰ. 전년도 기본현황")

    def test_normalizes_spaces(self) -> None:
        self.assertEqual(heading(candidate(1, "t", 1, ["부 칙  <2019. 3. 28.>", " ", "제3조(특례)"])),
                         "부 칙 <2019. 3. 28.> > 제3조(특례)")

    def test_falls_back_to_label(self) -> None:
        self.assertEqual(heading(candidate(7, "t", 1, [])), "#7")

    def test_format_uses_original_text(self) -> None:
        c = candidate(14, "  제14조(안전조치) ① 본문\n② 다음  ", 1, ["제3장 안전관리", "제14조(안전조치)"])
        self.assertEqual(format_source(2, c), "[2] 제3장 안전관리 > 제14조(안전조치)\n제14조(안전조치) ① 본문\n② 다음")


class BuildContextTest(unittest.TestCase):
    def test_numbers_follow_rerank_order(self) -> None:
        cands = [candidate(9, "아홉", 10), candidate(2, "둘", 10), candidate(5, "다섯", 10)]
        context = build_context(rerank_result(cands))
        self.assertEqual([(s.number, s.chunk_id, s.rerank_rank) for s in context.sources],
                         [(1, "p:c0009", 1), (2, "p:c0002", 2), (3, "p:c0005", 3)])
        self.assertTrue(context.text.startswith("[1] 제1장 총칙 > 제9조(제목)\n아홉\n\n[2] "))
        self.assertNotIn("바뀐 본문", context.text)  # embedding_text가 아니라 원문
        self.assertEqual((context.estimated_tokens, context.dropped), (30, []))
        self.assertEqual(context.source(2).source, {"block_ids": ["b2"]})

    def test_only_top_n(self) -> None:
        cands = [candidate(i, f"t{i}", 1) for i in range(1, 8)]
        self.assertEqual(len(build_context(rerank_result(cands, top_n=5)).sources), 5)

    def test_over_budget_drops_rest_whole(self) -> None:
        cands = [candidate(1, "a", 50), candidate(2, "b", 40), candidate(3, "c", 5)]
        context = build_context(rerank_result(cands), budget=80)
        self.assertEqual([s.chunk_id for s in context.sources], ["p:c0001"])
        # 3위는 들어갈 자리가 있어도 2위가 빠지면 함께 뺀다(근거 = 상위 m개)
        self.assertEqual([d.candidate.chunk_id for d in context.dropped], ["p:c0002", "p:c0003"])
        self.assertEqual(context.estimated_tokens, 50)

    def test_exact_budget_fits(self) -> None:
        context = build_context(rerank_result([candidate(1, "a", 50), candidate(2, "b", 30)]), budget=80)
        self.assertEqual(len(context.sources), 2)

    def test_first_over_budget_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "1위 근거"):
            build_context(rerank_result([candidate(1, "a", 100)]), budget=80)

    def test_invalid_budget(self) -> None:
        with self.assertRaises(ValueError):
            build_context(rerank_result([candidate(1, "a", 1)]), budget=0)

    def test_unknown_number(self) -> None:
        context: Context = build_context(rerank_result([candidate(1, "a", 1)]))
        with self.assertRaises(KeyError):
            context.source(2)


if __name__ == "__main__":
    unittest.main()
