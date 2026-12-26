import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from rag.answer import (DEFAULT_OPTIONS, NO_ANSWER, PROMPT_OVERHEAD, SYSTEM_PROMPT, ChatModel, ChatResult,
                    append_jsonl, build_messages, check_citations, check_prompt_budget, generate_answer,
                    record_row)
from rag.context import build_context
from tests.test_context import candidate, rerank_result

MODEL = ChatModel("fake-llm", "sha256:bbb", "0.0.0")


def make_context(n: int = 3, tokens: int = 10):
    reranked = rerank_result([candidate(i, f"본문{i}", tokens) for i in range(1, n + 1)])
    return reranked, build_context(reranked)


class FakeChat:
    def __init__(self, content: str, done_reason: str = "stop", prompt_tokens: int = 100,
                 thinking: str = "") -> None:
        self.result = ChatResult(content, thinking, prompt_tokens, 20, done_reason, 0.5)
        self.calls: list[tuple[list[dict[str, str]], dict[str, Any]]] = []

    def __call__(self, messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult:
        self.calls.append((messages, options))
        return self.result


class MessagesTest(unittest.TestCase):
    def test_context_before_question(self) -> None:
        _, ctx = make_context(1)
        messages = build_messages("  질문?  ", ctx)
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(messages[1]["content"], f"근거:\n{ctx.text}\n\n질문: 질문?")
        self.assertIn(NO_ANSWER, SYSTEM_PROMPT)

    def test_empty_question(self) -> None:
        with self.assertRaises(ValueError):
            build_messages(" ", make_context(1)[1])


class CitationTest(unittest.TestCase):
    def test_forms(self) -> None:
        ctx = make_context(3)[1]
        c = check_citations("가[2]. 나[1][3]. 다[3, 1]. 라[7].", ctx)
        self.assertEqual((c.cited, c.invalid, c.no_answer), ([2, 1, 3], [7], False))

    def test_no_answer(self) -> None:
        c = check_citations(f"  {NO_ANSWER}\n", make_context(1)[1])
        self.assertEqual((c.cited, c.invalid, c.no_answer), ([], [], True))

    def test_none_cited(self) -> None:
        c = check_citations("그냥 답", make_context(1)[1])
        self.assertEqual((c.cited, c.no_answer), ([], False))


class BudgetTest(unittest.TestCase):
    def test_limit(self) -> None:
        options = {**DEFAULT_OPTIONS, "num_ctx": 1000, "num_predict": 200}
        ctx = make_context(1, tokens=800 - PROMPT_OVERHEAD - 2)[1]
        self.assertEqual(check_prompt_budget(ctx, "질문", options), 800)
        with self.assertRaisesRegex(ValueError, "한도"):
            check_prompt_budget(ctx, "질문?", options)


class GenerateTest(unittest.TestCase):
    def test_ok(self) -> None:
        chat = FakeChat("쉴 수 있습니다[1].")
        answer = generate_answer("질문?", make_context()[1], chat, MODEL)
        self.assertEqual(answer.citations.cited, [1])
        self.assertEqual(answer.warnings, [])
        self.assertEqual(chat.calls[0][1], DEFAULT_OPTIONS)

    def test_options_override(self) -> None:
        chat = FakeChat("답[1]")
        generate_answer("질문?", make_context()[1], chat, MODEL, {"temperature": 0.7})
        self.assertEqual(chat.calls[0][1]["temperature"], 0.7)
        self.assertEqual(chat.calls[0][1]["num_ctx"], DEFAULT_OPTIONS["num_ctx"])

    def test_warnings(self) -> None:
        ctx = make_context()[1]
        cases = {
            "length": (FakeChat("답[1]", done_reason="length"), "출력 상한"),
            "invalid": (FakeChat("답[9]"), "없는 번호"),
            "uncited": (FakeChat("답"), "인용 번호가 없습니다"),
            "empty": (FakeChat("  "), "빈 답변"),
            "thinking": (FakeChat("답[1]", thinking="음"), "생각 출력"),
        }
        for name, (chat, expected) in cases.items():
            with self.subTest(name):
                self.assertTrue(any(expected in w for w in generate_answer("q", ctx, chat, MODEL).warnings))

    def test_no_answer_has_no_warning(self) -> None:
        answer = generate_answer("q", make_context()[1], FakeChat(NO_ANSWER), MODEL)
        self.assertEqual((answer.citations.no_answer, answer.warnings), (True, []))

    def test_truncated_prompt_raises(self) -> None:
        limit = DEFAULT_OPTIONS["num_ctx"] - DEFAULT_OPTIONS["num_predict"]
        with self.assertRaisesRegex(ValueError, "잘렸을"):
            generate_answer("q", make_context()[1], FakeChat("답[1]", prompt_tokens=limit), MODEL)


class RecordTest(unittest.TestCase):
    def test_row_and_append(self) -> None:
        reranked, ctx = make_context(2)
        answer = generate_answer("질문?", ctx, FakeChat("답[2]"), MODEL)
        row = record_row(answer, reranked, "cpu")
        self.assertEqual(row["answer"], "답[2]")
        self.assertEqual(row["citations"], {"cited": [2], "invalid": [], "no_answer": False})
        self.assertEqual(row["models"]["generator"]["digest"], "sha256:bbb")
        self.assertEqual([s["chunk_id"] for s in row["context"]["sources"]], ["p:c0001", "p:c0002"])
        self.assertEqual(len(row["candidates"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "a" / "answers.jsonl"
            append_jsonl(row, dest)
            append_jsonl(row, dest)
            lines = dest.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["question"], "질문?")


if __name__ == "__main__":
    unittest.main()
