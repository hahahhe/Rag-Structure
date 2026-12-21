"""python -m unittest test_regulation_links"""
import unittest

from regulation_links import annotate, build_address, find_paragraphs, parse_article, parse_scope


def chunk(path: list[str], text: str, parent: str = "p") -> dict:
    return {"section_path": path, "text": text, "parent_id": parent}


class ArticleTest(unittest.TestCase):
    def test_article_numbers(self) -> None:
        self.assertEqual(parse_article("제5조(안전관리 중점기관의 지정 등)"), "5")
        self.assertEqual(parse_article("제6조의1(안전경영책임보고서 작성 및 공시)"), "6의1")
        self.assertIsNone(parse_article("Ⅰ. 전년도 기본현황"))


class ScopeTest(unittest.TestCase):
    def test_scopes(self) -> None:
        self.assertEqual(parse_scope(["제1장 총칙", "제1조(목적)"], "1"), "본칙")
        self.assertEqual(parse_scope(["부 칙 <2026. 4. 9.>", "제1조(시행일)"], "1"), "부칙 <2026. 4. 9.>")
        self.assertEqual(parse_scope(["<별표1> 포함 내용", "Ⅰ. 현황"], None), "별표1")
        self.assertIsNone(parse_scope(["공공기관의 안전관리에 관한 지침"], None))

    def test_article_without_chapter_is_main_text(self) -> None:
        self.assertEqual(parse_scope(["제3조(정의)"], "3"), "본칙")


class ParagraphTest(unittest.TestCase):
    def test_paragraph_positions(self) -> None:
        text = "제3조(기본원칙) ① 첫째 항이다.\n② 둘째 항이다."
        paragraphs = find_paragraphs(text, "제3조(기본원칙)")
        self.assertEqual([p["no"] for p in paragraphs], [1, 2])
        self.assertTrue(text[paragraphs[0]["start"]:paragraphs[0]["end"]].startswith("① 첫째"))
        self.assertEqual(text[paragraphs[1]["start"]:paragraphs[1]["end"]], "② 둘째 항이다.")

    def test_inline_circled_is_not_paragraph(self) -> None:
        self.assertEqual(find_paragraphs("제2조(정의) 다음 ①의 경우를 말한다.", "제2조(정의)"), [])


class AnnotateTest(unittest.TestCase):
    def test_front_matter_has_no_address(self) -> None:
        self.assertIsNone(build_address(chunk(["지침 제목"], "[제정 2019. 3. 28.]")))

    def test_same_article_in_main_and_supplement_is_not_duplicate(self) -> None:
        chunks = [chunk(["제1장 총칙", "제1조(목적)"], "제1조(목적) …", "a"),
                  chunk(["부 칙 <2026. 4. 9.>", "제1조(시행일)"], "제1조(시행일) …", "b")]
        stats = annotate(chunks)
        self.assertNotIn("duplicate_addresses", stats)
        self.assertEqual(chunks[1]["address"]["scope"], "부칙 <2026. 4. 9.>")

    def test_duplicate_address_is_counted(self) -> None:
        chunks = [chunk(["제1장", "제1조(목적)"], "제1조(목적) …", "a"),
                  chunk(["제2장", "제1조(정의)"], "제1조(정의) …", "b")]
        self.assertEqual(annotate(chunks)["duplicate_addresses"], 1)


if __name__ == "__main__":
    unittest.main()
