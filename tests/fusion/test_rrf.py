import tempfile
import unittest
from pathlib import Path

from hybrid_jus.retrieval.bm25.io import BM25Result, read_run, write_run
from hybrid_jus.fusion.rrf.fusion import fuse_runs, rrf_run_name, write_fused_run
from hybrid_jus.fusion.rrf.run import fuse_dataset, tuning_qrels


class RRFTests(unittest.TestCase):
    def test_simple_rrf_fuses_bm25_and_dense_ranks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bm25_path = tmp / "bm25.tsv"
            dense_path = tmp / "dense.tsv"
            write_run(
                bm25_path,
                [
                    ("q1", BM25Result("d1", 1, 10.0)),
                    ("q1", BM25Result("d2", 2, 9.0)),
                ],
                run_name="bm25",
            )
            write_run(
                dense_path,
                [
                    ("q1", BM25Result("d2", 1, 0.9)),
                    ("q1", BM25Result("d3", 2, 0.8)),
                ],
                run_name="dense",
            )

            fused = fuse_runs({"bm25": bm25_path, "dense": dense_path}, k=60, top_k=3)

        self.assertEqual([result.doc_id for result in fused["q1"]], ["d2", "d1", "d3"])
        self.assertEqual([result.rank for result in fused["q1"]], [1, 2, 3])

    def test_weighted_rrf_can_prefer_dense_rank(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bm25_path = tmp / "bm25.tsv"
            dense_path = tmp / "dense.tsv"
            write_run(
                bm25_path,
                [
                    ("q1", BM25Result("d1", 1, 10.0)),
                    ("q1", BM25Result("d2", 20, 1.0)),
                ],
                run_name="bm25",
            )
            write_run(
                dense_path,
                [
                    ("q1", BM25Result("d2", 1, 0.9)),
                    ("q1", BM25Result("d1", 20, 0.1)),
                ],
                run_name="dense",
            )

            fused = fuse_runs(
                {"bm25": bm25_path, "dense": dense_path},
                k=10,
                weights={"bm25": 0.2, "dense": 0.8},
                top_k=2,
            )

        self.assertEqual(fused["q1"][0].doc_id, "d2")

    def test_write_fused_run_is_compatible_with_existing_reader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.tsv"
            write_fused_run(
                path,
                {"q1": fuse_runs_result("d1", "d2")},
                run_name=rrf_run_name("simple", 60, {"bm25": 1.0, "dense": 1.0}),
            )
            rows = read_run(path)

        self.assertEqual(rows["q1"], [("d1", 1, 0.5), ("d2", 2, 0.25)])

    def test_tuning_qrels_refuses_test_qrels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir)
            (dataset / "qrels_test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t1\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(FileNotFoundError, "refusing to tune on qrels_test.tsv"):
                tuning_qrels(dataset)

    def test_tuning_qrels_prefers_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset = Path(tmpdir)
            validation = dataset / "qrels_validation.tsv"
            train = dataset / "qrels_train.tsv"
            validation.write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\n", encoding="utf-8")
            train.write_text("query-id\tcorpus-id\tscore\nq2\td2\t1\n", encoding="utf-8")

            self.assertEqual(tuning_qrels(dataset), validation)

    def test_fuse_dataset_can_write_to_model_scoped_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset = tmp / "prepared" / "br_taxqa"
            dataset.mkdir(parents=True)
            bm25_dir = tmp / "runs" / "bm25" / "br_taxqa"
            dense_dir = tmp / "runs" / "dense" / "qwen3-embedding-4b" / "br_taxqa"
            bm25_dir.mkdir(parents=True)
            dense_dir.mkdir(parents=True)
            write_run(
                bm25_dir / "run.tsv",
                [("q1", BM25Result("d1", 1, 10.0))],
                run_name="bm25",
            )
            write_run(
                dense_dir / "run.tsv",
                [("q1", BM25Result("d2", 1, 0.9))],
                run_name="dense",
            )

            output = fuse_dataset(
                dataset_dir=dataset,
                bm25_runs=tmp / "runs" / "bm25",
                dense_runs=tmp / "runs" / "dense" / "qwen3-embedding-4b",
                output_root=tmp / "runs" / "rrf",
                mode="simple",
                k=60,
                top_k=100,
                weights={"bm25": 1.0, "dense": 1.0},
                output_subdir="qwen3-embedding-4b",
            )

        self.assertEqual(
            output,
            Path(tmpdir) / "runs" / "rrf" / "simple" / "qwen3-embedding-4b" / "br_taxqa" / "run.tsv",
        )


def fuse_runs_result(first_doc: str, second_doc: str):
    from hybrid_jus.fusion.rrf.fusion import FusionResult

    return [
        FusionResult(first_doc, 1, 0.5),
        FusionResult(second_doc, 2, 0.25),
    ]


if __name__ == "__main__":
    unittest.main()
