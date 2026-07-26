import tempfile
import unittest
from pathlib import Path

from hybrid_jus.experiments.config import RunSpec, build_run_command, expected_run_files, load_config, run_root


class ExperimentConfigTests(unittest.TestCase):
    def test_load_config_and_build_rerank_command(self):
        config = load_config(Path("experiments/jua_paper_rrf_vs_baselines.yaml"))
        run = config.run_by_id("rerank_qwen3_4b_ft")

        command = build_run_command(run)

        self.assertEqual(run_root(run), Path("outputs/runs/rerank/qwen3-embedding-4b-jua-jurisprudencia"))
        self.assertIn("hybrid_jus.reranking.embedding.run", command)
        self.assertIn("ufca-llms/Qwen3-Embedding-4B-jua-jurisprudencia", command)
        self.assertEqual(len(expected_run_files(run, config.datasets)), 5)

    def test_rrf_run_can_use_model_scoped_output_subdir(self):
        config = load_config(Path("experiments/jua_paper_rrf_vs_baselines.yaml"))
        run = config.run_by_id("rrf_qwen3_8b_simple")

        command = build_run_command(run)

        self.assertEqual(run_root(run), Path("outputs/runs/rrf/simple/qwen3-embedding-8b"))
        self.assertEqual(
            expected_run_files(run, config.datasets)[0],
            Path("outputs/runs/rrf/simple/qwen3-embedding-8b/br_taxqa/run.tsv"),
        )
        self.assertIn("--output-subdir", command)
        self.assertIn("qwen3-embedding-8b", command)

    def test_unknown_run_kind_is_rejected(self):
        run = RunSpec(
            run_id="unsupported",
            kind="unsupported",
            dataset="jua",
            output=Path("outputs/runs/unsupported"),
        )

        with self.assertRaisesRegex(ValueError, "unsupported run kind"):
            build_run_command(run)

    def test_rrf_vs_baselines_config_has_main_significance_battery(self):
        config = load_config(Path("experiments/jua_paper_rrf_vs_baselines.yaml"))
        comparison_ids = {comparison.comparison_id for comparison in config.comparisons}

        self.assertEqual(len(config.comparisons), 13)
        self.assertIn("bm25_vs_rrf_qwen3_4b_simple", comparison_ids)
        self.assertIn("dense_qwen3_4b_vs_rrf_qwen3_4b_simple", comparison_ids)
        self.assertIn("rerank_qwen3_4b_vs_rrf_qwen3_4b_simple", comparison_ids)
        self.assertIn("best_non_rrf_vs_best_rrf", comparison_ids)


    def test_duplicate_run_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "experiments.yaml"
            path.write_text(
                """
runs:
  - id: same
    kind: bm25
  - id: same
    kind: bm25
""",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
