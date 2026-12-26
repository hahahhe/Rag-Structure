"""python -m unittest test_chunker"""
import unittest

from rag.chunker import Outline, build_chunks, build_sections, heading_shape


def block(text: str, bold: bool = False, runin: int = 0, kind: str = "text") -> dict:
    """테스트용 블록. runin > 0이면 앞 runin 글자만 굵은 inline 문단."""
    data = {"type": kind, "original_label": kind, "clean_text": text, "raw_text": text,
            "formatting": {"bold": bold}, "block_id": f"b:{text[:10]}",
            "document_id": "doc", "parse_id": "parse", "source_file": "doc.docx"}
    if runin:
        data["formatting"] = {}
        data["spans"] = [{"start": 0, "end": runin, "formatting": {"bold": True}},
                         {"start": runin, "end": len(text), "formatting": {"bold": False}}]
    return data


def char_count(text: str) -> int:
    return len(text)


class HeadingShapeTest(unittest.TestCase):
    def test_numbered(self) -> None:
        self.assertEqual(heading_shape("제1장 총칙"), "제0장")
        self.assertEqual(heading_shape("제12장 보칙"), "제0장")
        self.assertEqual(heading_shape("<별표1> 포함 내용"), "<별표0>")
        self.assertEqual(heading_shape("Ⅲ. 주요 내용"), "Ⅰ.")
        self.assertEqual(heading_shape("1.2 배경"), "0.0")
        self.assertEqual(heading_shape("가. 목적"), "가.")

    def test_unnumbered(self) -> None:
        self.assertIsNone(heading_shape("부 칙 <2026. 4. 9.>"))
        self.assertIsNone(heading_shape("개요"))


class OutlineTest(unittest.TestCase):
    def paths(self, headings: list[str]) -> list[list[str]]:
        outline = Outline()
        result: list[list[str]] = []
        for heading in headings:
            outline.push(heading)
            result.append(outline.path)
        return result

    def test_regulation(self) -> None:
        paths = self.paths(["지침", "제1장 총칙", "제2장 조직", "부 칙", "<별표1> 내용",
                            "Ⅰ. 현황", "Ⅱ. 실적", "<별표2> 수칙"])
        self.assertEqual(paths[1], ["제1장 총칙"])
        self.assertEqual(paths[2], ["제2장 조직"])
        self.assertEqual(paths[3], ["부 칙"])
        self.assertEqual(paths[5], ["<별표1> 내용", "Ⅰ. 현황"])
        self.assertEqual(paths[6], ["<별표1> 내용", "Ⅱ. 실적"])
        self.assertEqual(paths[7], ["<별표2> 수칙"])

    def test_report(self) -> None:
        paths = self.paths(["1. 서론", "1.1 배경", "1.2 목적", "2. 방법", "결론"])
        self.assertEqual(paths[2], ["1. 서론", "1.2 목적"])
        self.assertEqual(paths[3], ["2. 방법"])
        self.assertEqual(paths[4], ["결론"])


class SectionTest(unittest.TestCase):
    def test_runin_and_table(self) -> None:
        blocks = [block("제1장 총칙", bold=True),
                  block("제1조(목적) 이 지침은 …", runin=7),
                  block("① 첫째 항"),
                  block("부 칙", bold=True),
                  block("<별표2> 수칙", bold=True),
                  block("유형\t수칙", kind="table")]
        sections, _ = build_sections(blocks)
        self.assertEqual([s.path for s in sections],
                         [["제1장 총칙", "제1조(목적)"], ["<별표2> 수칙"]])
        self.assertEqual(len(sections[0].blocks), 2)
        self.assertEqual(sections[1].caption, "<별표2> 수칙")


class SplitTest(unittest.TestCase):
    def test_long_section_splits_at_blocks_and_keeps_order(self) -> None:
        blocks = [block("제1조(목적) 가나다", runin=7), block("라" * 20), block("마" * 20)]
        chunks, _ = build_chunks(blocks, char_count, max_tokens=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c["token_count"] <= 40 for c in chunks))
        self.assertEqual("".join(c["text"].replace("\n", "") for c in chunks),
                         "제1조(목적) 가나다" + "라" * 20 + "마" * 20)
        self.assertEqual(chunks[1]["previous_chunk_id"], chunks[0]["chunk_id"])

    def test_sentence_split_inside_block(self) -> None:
        text = "첫 문장이다. 둘째 문장이다. 셋째 문장이다."
        chunks, _ = build_chunks([block(text)], char_count, max_tokens=16)
        self.assertEqual([c["text"] for c in chunks], ["첫 문장이다. 둘째 문장이다.", "셋째 문장이다."])
        self.assertEqual(chunks[0]["split_methods"], ["sentence"])


if __name__ == "__main__":
    unittest.main()
