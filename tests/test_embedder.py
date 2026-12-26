import json
import math
import tempfile
import unittest
from pathlib import Path

from rag.embedder import (INPUT_FORMAT, EmbedResult, ModelInfo, embed_chunks, input_hash,
                      load_previous, process_file, validate_batch)

MODEL = ModelInfo("fake", "sha256:aaa", 3)


def chunk(n: int, text: str) -> dict:
    return {"chunk_id": f"p:c{n:04d}", "document_id": "d", "parse_id": "p", "embedding_text": text}


class FakeEmbedder:
    """입력 길이로 단위 벡터를 만든다. 호출된 입력을 기록한다."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.vector = vector

    def __call__(self, texts: list[str]) -> EmbedResult:
        self.calls.append(texts)
        vectors = [self.vector or [1.0, 0.0, 0.0] for _ in texts]
        return EmbedResult(vectors, sum(len(t) for t in texts))


class ValidateTest(unittest.TestCase):
    def test_count_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "출력 1건"):
            validate_batch(["a", "b"], EmbedResult([[1.0, 0.0, 0.0]], 0), 3)

    def test_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "차원"):
            validate_batch(["a"], EmbedResult([[1.0, 0.0]], 0), 3)

    def test_nan_and_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "NaN"):
            validate_batch(["a"], EmbedResult([[math.nan, 0.0, 0.0]], 0), 3)
        with self.assertRaisesRegex(ValueError, "0벡터"):
            validate_batch(["a"], EmbedResult([[0.0, 0.0, 0.0]], 0), 3)

    def test_returns_norms(self) -> None:
        self.assertEqual(validate_batch(["a"], EmbedResult([[3.0, 4.0, 0.0]], 0), 3), [5.0])


class EmbedChunksTest(unittest.TestCase):
    def test_batches_and_rows(self) -> None:
        fake = FakeEmbedder()
        chunks = [chunk(i, f"text {i}") for i in range(5)]
        rows, stats = embed_chunks(chunks, fake, MODEL, batch_size=2)
        self.assertEqual([len(c) for c in fake.calls], [2, 2, 1])
        self.assertEqual(stats["embedded"], 5)
        self.assertEqual(stats["norm_off"], 0)
        self.assertEqual(rows[3]["chunk_id"], "p:c0003")
        self.assertEqual(rows[3]["input_hash"], input_hash("text 3"))
        self.assertEqual(rows[3]["input_format"], INPUT_FORMAT)

    def test_empty_input_fails_before_calling(self) -> None:
        fake = FakeEmbedder()
        with self.assertRaisesRegex(ValueError, "빈 임베딩 입력"):
            embed_chunks([chunk(0, "ok"), chunk(1, "  ")], fake, MODEL)
        self.assertEqual(fake.calls, [])

    def test_norm_off_is_counted_not_fatal(self) -> None:
        rows, stats = embed_chunks([chunk(0, "a")], FakeEmbedder([2.0, 0.0, 0.0]), MODEL)
        self.assertEqual(stats["norm_off"], 1)
        self.assertEqual(len(rows), 1)

    def test_reuse_by_content_not_chunk_id(self) -> None:
        old, _ = embed_chunks([chunk(0, "same"), chunk(1, "old")], FakeEmbedder([0.0, 1.0, 0.0]), MODEL)
        previous = {(r["input_hash"], r["model_digest"], r["dimensions"], r["input_format"]): r["vector"]
                    for r in old}
        fake = FakeEmbedder()
        # 순서가 바뀌어 chunk_id가 달라져도 내용이 같으면 재사용한다
        rows, stats = embed_chunks([chunk(0, "new"), chunk(1, "same")], fake, MODEL, previous=previous)
        self.assertEqual(fake.calls, [["new"]])
        self.assertEqual(stats["reused"], 1)
        self.assertEqual(rows[1]["vector"], [0.0, 1.0, 0.0])

    def test_no_reuse_when_model_changes(self) -> None:
        old, _ = embed_chunks([chunk(0, "same")], FakeEmbedder(), MODEL)
        previous = {(r["input_hash"], r["model_digest"], r["dimensions"], r["input_format"]): r["vector"]
                    for r in old}
        fake = FakeEmbedder()
        embed_chunks([chunk(0, "same")], fake, ModelInfo("fake", "sha256:bbb", 3), previous=previous)
        self.assertEqual(fake.calls, [["same"]])


class ProcessFileTest(unittest.TestCase):
    def test_writes_rows_and_run_and_reuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Doc.chunks.jsonl"
            source.write_text("".join(json.dumps(chunk(i, f"t{i}")) + "\n" for i in range(3)),
                              encoding="utf-8")
            dest, stats = process_file(source, root / "emb", root / "runs", FakeEmbedder(), MODEL, 2)
            self.assertEqual(dest.name, "Doc.embeddings.jsonl")
            self.assertEqual(len(load_previous(dest)), 3)
            run = json.loads((root / "runs" / "Doc.embed.json").read_text(encoding="utf-8"))
            self.assertEqual(run["model_digest"], "sha256:aaa")
            self.assertEqual(run["stats"]["embedded"], 3)

            fake = FakeEmbedder()
            _, stats = process_file(source, root / "emb", root / "runs", fake, MODEL, 2)
            self.assertEqual(fake.calls, [])
            self.assertEqual(stats["reused"], 3)

    def test_failure_keeps_previous_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "Doc.chunks.jsonl"
            source.write_text(json.dumps(chunk(0, "a")) + "\n", encoding="utf-8")
            dest, _ = process_file(source, root / "emb", root / "runs", FakeEmbedder(), MODEL, 2)
            before = dest.read_bytes()
            source.write_text(json.dumps(chunk(0, "changed")) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                process_file(source, root / "emb", root / "runs",
                             FakeEmbedder([0.0, 0.0, 0.0]), MODEL, 2)
            self.assertEqual(dest.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
