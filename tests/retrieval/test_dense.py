import csv
import tempfile
import unittest
from pathlib import Path

from hybrid_jus.retrieval.bm25.io import read_run
from hybrid_jus.retrieval.dense.chunking import chunk_text
from hybrid_jus.retrieval.dense.io import write_dense_run
from hybrid_jus.retrieval.dense.retriever import ChunkHit, DenseResult, aggregate_chunk_hits, model_slug, query_instruction


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()

    def decode(self, token_ids, skip_special_tokens: bool = True):
        return " ".join(token_ids)


class DenseTests(unittest.TestCase):
    def test_query_instruction_wraps_legal_query(self):
        prompt = query_instruction("licitação sem orçamento")

        self.assertIn("Instruct:", prompt)
        self.assertIn("Brazilian Portuguese legal search query", prompt)
        self.assertTrue(prompt.endswith("Query: licitação sem orçamento"))

    def test_model_slug_is_path_safe(self):
        self.assertEqual(model_slug("Qwen/Qwen3-Embedding-0.6B"), "qwen3-embedding-0-6b")

    def test_chunk_text_keeps_short_document_as_one_chunk(self):
        chunks = chunk_text("d1", "lei licitação contrato", FakeTokenizer(), max_tokens=10, overlap_tokens=2)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].doc_id, "d1")
        self.assertEqual(chunks[0].chunk_id, "d1::chunk-0")
        self.assertEqual(chunks[0].text, "lei licitação contrato")

    def test_chunk_text_overlaps_long_document(self):
        chunks = chunk_text("d1", "a b c d e f", FakeTokenizer(), max_tokens=4, overlap_tokens=1)

        self.assertEqual([chunk.text for chunk in chunks], ["a b c d", "d e f"])
        self.assertEqual(chunks[1].token_start, 3)

    def test_aggregate_chunk_hits_uses_best_chunk_score(self):
        results = aggregate_chunk_hits(
            [
                ChunkHit("d2", 0.7),
                ChunkHit("d1", 0.8),
                ChunkHit("d2", 0.9),
                ChunkHit("d3", 0.9),
            ],
            top_k=3,
        )

        self.assertEqual([(result.doc_id, result.rank, result.score) for result in results], [
            ("d2", 1, 0.9),
            ("d3", 2, 0.9),
            ("d1", 3, 0.8),
        ])

    def test_write_dense_run_is_compatible_with_existing_reader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.tsv"
            write_dense_run(
                path,
                [
                    ("q1", DenseResult("d1", 1, 0.8)),
                    ("q1", DenseResult("d2", 2, 0.7)),
                ],
                run_name="dense_test",
            )
            rows = read_run(path)
            with path.open("r", encoding="utf-8", newline="") as handle:
                raw_rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertEqual(rows["q1"], [("d1", 1, 0.8), ("d2", 2, 0.7)])
        self.assertEqual(raw_rows[0]["run-name"], "dense_test")


if __name__ == "__main__":
    unittest.main()
