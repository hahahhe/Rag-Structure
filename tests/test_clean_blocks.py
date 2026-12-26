"""python -m unittest test_clean_blocks"""
import json
import tempfile
import unittest
from pathlib import Path

from rag.clean_blocks import build_blocks, load_run, parse_digest

DOC: dict = {
    "origin": {"filename": "demo.docx"},
    "body": {"self_ref": "#/body", "children": [{"$ref": "#/texts/0"}]},
    "texts": [{"self_ref": "#/texts/0", "label": "text", "orig": "제1조(목적) 본문", "text": "제1조(목적) 본문"}],
}


class IdTest(unittest.TestCase):
    def test_parse_digest_ignores_key_order(self) -> None:
        reordered = json.loads(json.dumps(DOC, sort_keys=True))
        self.assertEqual(parse_digest(DOC), parse_digest(reordered))

    def test_document_id_and_block_id_are_separate(self) -> None:
        blocks, _ = build_blocks(DOC, "file-sha")
        parse_id = parse_digest(DOC)
        self.assertEqual(blocks[0]["document_id"], "file-sha")
        self.assertEqual(blocks[0]["parse_id"], parse_id)
        # block 번호는 Docling이 붙이므로 파싱 결과에 묶는다
        self.assertEqual(blocks[0]["block_id"], f"{parse_id}:#/texts/0")


class RunRecordTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.json_path = self.dir / "demo.json"

    def write_run(self, record: dict) -> None:
        (self.dir / "demo.run.json").write_text(json.dumps(record), encoding="utf-8")

    def test_matching_run_is_loaded(self) -> None:
        self.write_run({"source_sha256": "file-sha", "parse_id": parse_digest(DOC)})
        self.assertEqual(load_run(self.json_path, self.dir, parse_digest(DOC))["source_sha256"], "file-sha")

    def test_missing_run_stops(self) -> None:
        with self.assertRaises(ValueError):
            load_run(self.json_path, self.dir, parse_digest(DOC))

    def test_run_of_another_parse_stops(self) -> None:
        # 파서를 다시 돌려 JSON이 바뀌었는데 실행 기록은 예전 것인 경우
        self.write_run({"source_sha256": "file-sha", "parse_id": "old"})
        with self.assertRaises(ValueError):
            load_run(self.json_path, self.dir, parse_digest(DOC))


if __name__ == "__main__":
    unittest.main()
