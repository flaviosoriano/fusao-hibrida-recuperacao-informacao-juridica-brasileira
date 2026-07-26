import unittest
from pathlib import Path

from hybrid_jus.pipeline.orchestrator import PipelineConfig, build_commands, select_summary_metrics


class PipelineOrchestratorTests(unittest.TestCase):
    def test_build_commands_follow_required_flow(self):
        config = PipelineConfig(
            prepared=Path("prepared"),
            dataset="br_taxqa",
            dense_model="Qwen/Qwen3-Embedding-4B",
            retrieval_top_k=100,
            final_top_k=20,
        )

        steps = [step for step, _command in build_commands(config)]

        self.assertEqual(steps, ["bm25", "dense", "rrf", "evaluate"])

    def test_build_commands_support_bm25_rerank_flow(self):
        config = PipelineConfig(
            pipeline="bm25-rerank",
            prepared=Path("prepared"),
            dataset="br_taxqa",
            rerank_model="Qwen/Qwen3-Embedding-4B",
            candidate_top_k=1000,
            final_top_k=100,
        )

        commands = dict(build_commands(config))

        self.assertEqual(list(commands), ["bm25", "rerank", "evaluate", "statistical-tests"])
        self.assertIn("hybrid_jus.reranking.embedding.run", commands["rerank"])
        self.assertIn("--candidate-runs", commands["rerank"])
        self.assertIn("outputs/runs/bm25", commands["rerank"])
        self.assertIn("outputs/runs/rerank/qwen3-embedding-4b", commands["evaluate"])
        self.assertIn("Recall@10", commands["statistical-tests"])
        self.assertIn("outputs/results/rerank/qwen3-embedding-4b/statistical_tests.csv", commands["statistical-tests"])

    def test_build_commands_use_dense_slug_for_rrf_input(self):
        config = PipelineConfig(prepared=Path("prepared"), dataset="br_taxqa")
        commands = dict(build_commands(config))

        rrf_command = commands["rrf"]

        self.assertIn("outputs/runs/dense/qwen3-embedding-4b", rrf_command)
        self.assertIn("--top-k", rrf_command)
        self.assertIn("100", rrf_command)

    def test_build_commands_can_exclude_titles(self):
        config = PipelineConfig(prepared=Path("prepared"), dataset="br_taxqa", include_title=False)
        commands = dict(build_commands(config))

        self.assertIn("--exclude-title", commands["bm25"])
        self.assertIn("--exclude-title", commands["dense"])

    def test_summary_keeps_ndcg10_and_mrr10(self):
        summary = select_summary_metrics(
            [
                {
                    "dataset": "br_taxqa",
                    "queries": "5",
                    "NDCG@10": "0.7",
                    "MRR@10": "0.8",
                    "P@1": "1.0",
                }
            ]
        )

        self.assertEqual(summary[0]["NDCG@10"], "0.7")
        self.assertEqual(summary[0]["MRR@10"], "0.8")
        self.assertNotIn("P@1", summary[0])


if __name__ == "__main__":
    unittest.main()
