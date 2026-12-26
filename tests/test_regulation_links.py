"""python -m unittest test_regulation_links"""
import unittest

from rag.regulation_links import (annotate, build_address, find_definitions, find_paragraphs, parse_article,
                              parse_scope, parse_supplement)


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

    def test_supplement_source(self) -> None:
        self.assertEqual(parse_supplement("부칙 <2019. 3. 28.>"), {"document": None, "date": "2019. 3. 28."})
        self.assertEqual(parse_supplement("부칙 공공기관 회계기준<2020. 1. 1.>"),
                         {"document": "공공기관 회계기준", "date": "2020. 1. 1."})
        self.assertIsNone(parse_supplement("본칙"))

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


def linked(chunks: list[dict]) -> list[dict]:
    for n, c in enumerate(chunks):
        c["chunk_id"] = f"c{n}"
    annotate(chunks)
    return chunks


def refs(chunks: list[dict], n: int) -> list[tuple[str, str, dict | None]]:
    return [(r["raw"], r["type"], r["target"]) for r in chunks[n]["references"]]


class ReferenceTest(unittest.TestCase):
    def test_alias_and_chained_reference_are_external(self) -> None:
        chunks = linked([
            chunk(["제1조(목적)"], "제1조(목적) 이 지침은 「공공기관의 운영에 관한 법률」(이하 “법”이라 한다) 제15조에 따른다."),
            chunk(["제2조(적용범위)"], "제2조(적용범위) 법 제4조 및 제6조에 따라 지정된 기관에 적용한다."),
            chunk(["제6조(계획)"], "제6조(계획) …"),
        ])
        self.assertEqual([t for _, t, _ in refs(chunks, 0)], ["external"])
        # 제6조는 "법"의 제6조이므로 이 문서의 제6조와 잇지 않는다
        self.assertEqual([(raw, t) for raw, t, _ in refs(chunks, 1)], [("법 제4조", "external"), ("제6조", "external")])
        self.assertEqual(chunks[1]["references"][1]["cite"]["law"], "공공기관의 운영에 관한 법률")

    def test_own_heading_is_not_reference(self) -> None:
        chunks = linked([chunk(["제3조(원칙)"], "제3조(원칙) 원칙을 정한다.")])
        self.assertEqual(chunks[0]["references"], [])

    def test_relative_paragraph_points_to_same_article(self) -> None:
        chunks = linked([chunk(["제5조(지정)"], "제5조(지정) ① 지정한다.\n② 동조 제1항에 따라 해제한다.\n③ 제2항에도 불구하고 …")])
        self.assertEqual([t for _, _, t in refs(chunks, 0)],
                         [{"scope": "본칙", "article": "5", "paragraph": 1},
                          {"scope": "본칙", "article": "5", "paragraph": 2}])

    def test_supplement_reference_resolves_to_main_text(self) -> None:
        chunks = linked([
            chunk(["제1장", "제6조(계획)"], "제6조(계획) ① 수립한다.\n② 점검한다."),
            chunk(["부 칙 <2020. 6. 5.>", "제2조(경과규정)"], "제2조(경과규정) 제6조제2항 및 제3항에 따른다."),
        ])
        first, second = chunks[1]["references"]
        self.assertEqual(first["target"], {"scope": "본칙", "article": "6", "paragraph": 2})
        self.assertEqual(first["chunk_ids"], ["c0"])
        # "및 제3항"은 제6조제3항이지만 현재 본문에 없으므로 잇지 않는다
        self.assertEqual(second["cite"], {"article": "6", "paragraph": 3, "chained": True})
        self.assertIsNone(second["target"])
        self.assertEqual(second["unresolved"], "paragraph_not_found")

    def test_item_is_recorded_but_target_stops_at_paragraph(self) -> None:
        chunks = linked([
            chunk(["제21조(책임)"], "제21조(책임) ① 다음 각 호의 사고\n1. 중대재해"),
            chunk(["제24조(계획)"], "제24조(계획) 제21조제1항제1호에 해당하는 사고"),
        ])
        ref = chunks[1]["references"][0]
        self.assertEqual(ref["cite"]["item"], 1)
        self.assertEqual(ref["target"], {"scope": "본칙", "article": "21", "paragraph": 1})

    def test_appendix_and_chapter(self) -> None:
        chunks = linked([
            chunk(["제1장 총칙", "제6조(보고서)"], "제6조(보고서) 별표1에서 정하는 사항과 제2장의 등급"),
            chunk(["제2장 등급", "제25조(등급)"], "제25조(등급) …"),
            chunk(["<별표1> 포함 내용", "Ⅰ. 현황"], "Ⅰ. 현황 …"),
        ])
        self.assertEqual(refs(chunks, 0), [("별표1", "appendix", {"scope": "별표1"}),
                                           ("제2장", "internal", {"scope": "본칙", "chapter": "2"})])
        self.assertEqual(chunks[0]["references"][0]["chunk_ids"], ["c2"])

    def test_unbracketed_law_name_is_external(self) -> None:
        chunks = linked([chunk(["제7조(공표)"], "제7조(공표) 산업안전보건법 제10조에 따라 공표한다."),
                         chunk(["제10조(기타)"], "제10조(기타) …")])
        self.assertEqual(refs(chunks, 0)[0][1:], ("external", None))

    def test_supplement_reference_records_as_of(self) -> None:
        chunks = linked([
            chunk(["제1장", "제6조(계획)"], "제6조(계획) 수립한다."),
            chunk(["부 칙 <2019. 3. 28.>", "제2조(시기)"], "제2조(시기) 제6조에 따른 계획은 제1조와 같다."),
        ])
        ref = chunks[1]["references"][0]
        self.assertEqual(ref["target"], {"scope": "본칙", "article": "6"})
        self.assertEqual(ref["as_of"], "2019. 3. 28.")

    def test_other_document_supplement_points_to_that_document(self) -> None:
        chunks = linked([
            chunk(["제1장", "제3조(정의)"], "제3조(정의) …"),
            chunk(["부 칙 공공기관 회계기준<2020. 1. 1.>", "제2조(경과)"], "제2조(경과) 제3조에 따른다."),
        ])
        ref = chunks[1]["references"][0]
        self.assertEqual((ref["type"], ref["target"], ref["cite"]["law"]), ("external", None, "공공기관 회계기준"))
        self.assertEqual(ref["as_of"], "2020. 1. 1.")

    def test_supplement_article_from_main_text_is_ambiguous(self) -> None:
        chunks = linked([chunk(["제3조(경과)"], "제3조(경과) 부칙 제2조에 따른다.")])
        self.assertEqual(chunks[0]["references"][0]["unresolved"], "ambiguous_supplement")


LAW = "공공기관의 운영에 관한 법률"
PURPOSE = f"제1조(목적) 이 지침은 「{LAW}」(이하 “법”이라 한다) 제15조에 따른다."


class AbbreviationTest(unittest.TestCase):
    def test_alias_is_expanded_only_in_embedding_text(self) -> None:
        text = "제2조(적용범위) 법 제4조 및 제6조에 따른 방법으로 한다."
        chunks = linked([chunk(["제1장 총칙", "제1조(목적)"], PURPOSE),
                         chunk(["제1장 총칙", "제2조(적용범위)"], text)])
        self.assertEqual(chunks[1]["text"], text)
        # 연결어 뒤 제6조와 "방법"의 "법"은 그대로다
        self.assertEqual(chunks[1]["embedding_text"],
                         f"제1장 총칙\n제2조(적용범위) 「{LAW}」 제4조 및 제6조에 따른 방법으로 한다.")
        # 정의문의 (이하 "법"이라 한다)는 바꾸지 않는다
        self.assertEqual(chunks[0]["embedding_text"], f"제1장 총칙\n{PURPOSE}")

    def test_expansion_is_idempotent(self) -> None:
        chunks = linked([chunk(["제1조(목적)"], PURPOSE), chunk(["제2조(적용)"], "제2조(적용) 법 제4조에 따른다.")])
        first = chunks[1]["embedding_text"]
        annotate(chunks)
        self.assertEqual(chunks[1]["embedding_text"], first)

    def test_same_law_is_expanded(self) -> None:
        chunks = linked([chunk(["제7조(공표)"], "제7조(공표) 「산업안전보건법」 제10조 및 같은 법 제11조에 따른다.")])
        self.assertEqual(chunks[0]["embedding_text"],
                         "제7조(공표) 「산업안전보건법」 제10조 및 「산업안전보건법」 제11조에 따른다.")


DEFINITION_TEXT = ("제4조(정의) 이 지침에서 사용하는 용어의 뜻은 다음과 같다.\n"
                   "1. “안전관리”란 사고를 막는 모든 활동을 말한다.\n"
                   "2. “안전관리 대상 시설”이란 다음 각 목의 시설을 말한다.\n"
                   "가. 시설물\n나. 연구실\n"
                   "3. “전문기관”이란 위탁받은 기관을 말한다.")


class DefinitionTest(unittest.TestCase):
    def test_definition_range_includes_its_sub_items(self) -> None:
        found = {d["term"]: DEFINITION_TEXT[d["start"]:d["end"]] for d in find_definitions(DEFINITION_TEXT)}
        self.assertEqual(found["안전관리"], "1. “안전관리”란 사고를 막는 모든 활동을 말한다.")
        self.assertEqual(found["안전관리 대상 시설"],
                         "2. “안전관리 대상 시설”이란 다음 각 목의 시설을 말한다.\n가. 시설물\n나. 연구실")

    def test_term_uses_link_to_definition(self) -> None:
        text = "제9조(점검) 안전관리 대상 시설은 안전관리를 하고 안전관리등급을 받으며 안전관리 책임자를 둔다."
        chunks = linked([chunk(["제4조(정의)"], DEFINITION_TEXT), chunk(["제9조(점검)"], text)])
        uses = {u["term"]: u for u in chunks[1]["term_uses"]}
        # 긴 용어가 먼저 맞고, "안전관리등급"은 다른 낱말로 본다
        self.assertEqual(sorted(uses), ["안전관리", "안전관리 대상 시설"])
        self.assertEqual([text[p["start"]:p["end"]] for p in uses["안전관리"]["positions"]], ["안전관리", "안전관리"])
        self.assertEqual(len(uses["안전관리"]["positions"]), 2)  # "안전관리를", "안전관리 책임자"
        self.assertEqual(uses["안전관리"]["chunk_id"], "c0")
        self.assertTrue(DEFINITION_TEXT[uses["안전관리"]["start"]:uses["안전관리"]["end"]].startswith("1. “안전관리”란"))
        self.assertEqual(chunks[0]["term_uses"], [])  # 정의 청크 자신은 잇지 않는다

    def test_middle_dot_variants_match_same_term(self) -> None:
        chunks = linked([chunk(["제4조(정의)"], "제4조(정의) “대상 사업·시설”이란 사업장을 말한다."),
                         chunk(["제9조(점검)"], "제9조(점검) 대상 사업․시설은 점검한다.")])  # U+2024
        self.assertEqual([u["term"] for u in chunks[1]["term_uses"]], ["대상 사업·시설"])

    def test_duplicate_definition_is_not_linked(self) -> None:
        chunks = linked([chunk(["제2조(정의)"], "제2조(정의) “기관”이란 공기업을 말한다."),
                         chunk(["제3조(정의)"], "제3조(정의) “기관”이란 준정부기관을 말한다."),
                         chunk(["제5조(지정)"], "제5조(지정) 기관은 지정한다.")])
        self.assertEqual(chunks[2]["term_uses"], [])
        self.assertEqual(annotate(chunks)["duplicate_terms"], 1)


if __name__ == "__main__":
    unittest.main()
