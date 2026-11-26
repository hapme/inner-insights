import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ingest_embeddings import (
    DIMENSIONS, RunIdentity, encode, input_sha256, pending_chunks, read_chunks, save_batch,
)


def chunk(number=0):
    return {"source_file": "sample.pdf", "chunk_number": number,
            "page_start": 3, "page_end": 4, "content": "A passage.",
            "embedding_text": "Book: A\nChapter 1\n\nA passage.",
            "book_title": "A", "chapter_number": 1}


class ReadTests(unittest.TestCase):
    def test_limit_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.jsonl"
            path.write_text("\n".join(json.dumps(c) for c in [chunk(0), chunk(0)]), encoding="utf-8")
            self.assertEqual(len(list(read_chunks(path, 1))), 1)
            with self.assertRaisesRegex(ValueError, "duplicates"):
                list(read_chunks(path))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.identity = RunIdentity("file-hash", "model", "revision", "fp16")

    def connection(self, row):
        class Connection:
            def execute(self, query, parameters):
                return self

            def fetchall(self):
                return [row] if row is not None else []

            def commit(self):
                pass
        return Connection()

    def test_identical_rows_skip_but_changed_input_refuses_overwrite(self):
        c = chunk()
        row = (0, "file-hash", input_sha256(c), "model", "revision", "fp16")
        self.assertEqual(pending_chunks(self.connection(row), [c], self.identity), [])
        for changed in [RunIdentity("new-file", "model", "revision", "fp16"),
                        RunIdentity("file-hash", "model", "new-revision", "fp16"),
                        RunIdentity("file-hash", "other-model", "revision", "fp16")]:
            with self.subTest(identity=changed):
                with self.assertRaisesRegex(ValueError, "No row was overwritten"):
                    pending_chunks(self.connection(row), [c], changed)
        c["embedding_text"] = "A changed passage"
        with self.assertRaises(ValueError):
            pending_chunks(self.connection(row), [c], self.identity)

    def test_invalid_vectors_never_reach_database(self):
        for vectors in [np.zeros((1, DIMENSIONS)), np.ones((1, 384)),
                        np.full((1, DIMENSIONS), np.nan)]:
            with self.subTest(shape=vectors.shape):
                with self.assertRaises(ValueError):
                    save_batch(None, [chunk()], vectors, self.identity)


class TruncationTests(unittest.TestCase):
    def test_overlong_input_is_rejected_before_model_encode(self):
        class Model:
            max_seq_length = 512

            def tokenizer(self, texts, **kwargs):
                return {"length": [513]}

            def encode(self, *args, **kwargs):
                raise AssertionError("Overlong text must not be silently truncated")
        with self.assertRaisesRegex(ValueError, "512-token limit"):
            encode(Model(), [chunk()], 16)


if __name__ == "__main__":
    unittest.main()
