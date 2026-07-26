import random
import tempfile
import unittest
from pathlib import Path

from hybrid_jus.evaluation.collect_statistical_reports import collect_rows
from hybrid_jus.evaluation.statistical_tests import (
    OVERALL_MACRO_DATASET,
    OVERALL_MACRO_STRATIFIED_DATASET,
    OVERALL_MICRO_DATASET,
    QueryScore,
    apply_holm_by_dataset_and_metric,
    apply_holm_by_metric,
    bootstrap_mean_confidence_interval,
    build_batch_reports,
    build_summary_rows,
    paired_randomization_p_value,
    parse_metrics,
    stratified_macro_bootstrap_confidence_interval,
    stratified_macro_statistic,
)
from hybrid_jus.retrieval.bm25.io import BM25Result, write_run


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["query-id\tcorpus-id\tscore\n"]
    lines.extend(f"{query_id}\t{doc_id}\t{score}\n" for query_id, doc_id, score in rows)
    path.write_text("".join(lines), encoding="utf-8")


def write_ranked_run(
    path: Path,
    run_name: str,
    relevant_by_query: dict[str, str],
    strong_queries: set[str],
) -> None:
    rows = []
    for query_id, relevant_doc in relevant_by_query.items():
        other_doc = "d2" if relevant_doc == "d1" else "d1"
        ranking = [relevant_doc, other_doc] if query_id in strong_queries else [other_doc, relevant_doc]
        for rank, doc_id in enumerate(ranking, start=1):
            rows.append((query_id, BM25Result(doc_id=doc_id, rank=rank, score=float(3 - rank))))
    write_run(path, rows, run_name=run_name)


class StatisticalTestsConfigTests(unittest.TestCase):
    def test_parse_metrics_accepts_recall_at_10(self):
        measures = parse_metrics(["NDCG@10", "Recall@10", "recall@10"])

        self.assertIn("NDCG@10", measures)
        self.assertIn("Recall@10", measures)

    def test_summary_rows_include_micro_and_macro_overall(self):
        measures = parse_metrics(["NDCG@10"])
        rows = build_summary_rows(
            query_scores=[
                QueryScore(dataset="d1", query_id="q1", metric="NDCG@10", baseline=0.0, treatment=1.0),
                QueryScore(dataset="d1", query_id="q2", metric="NDCG@10", baseline=0.0, treatment=1.0),
                QueryScore(dataset="d2", query_id="q1", metric="NDCG@10", baseline=1.0, treatment=0.0),
            ],
            measures=measures,
            iterations=0,
            alpha=0.05,
            rng=random.Random(13),
        )

        by_dataset = {row["dataset"]: row for row in rows}
        self.assertIn(OVERALL_MICRO_DATASET, by_dataset)
        self.assertIn(OVERALL_MACRO_DATASET, by_dataset)
        self.assertAlmostEqual(by_dataset[OVERALL_MICRO_DATASET]["baseline_mean"], 1.0 / 3.0)
        self.assertAlmostEqual(by_dataset[OVERALL_MICRO_DATASET]["treatment_mean"], 2.0 / 3.0)
        self.assertEqual(by_dataset[OVERALL_MICRO_DATASET]["queries"], 3)
        self.assertAlmostEqual(by_dataset[OVERALL_MACRO_DATASET]["baseline_mean"], 0.5)
        self.assertAlmostEqual(by_dataset[OVERALL_MACRO_DATASET]["treatment_mean"], 0.5)
        self.assertEqual(by_dataset[OVERALL_MACRO_DATASET]["queries"], 2)
        self.assertIn("p_value_holm", by_dataset[OVERALL_MACRO_DATASET])
        self.assertIn("significant_holm", by_dataset[OVERALL_MACRO_DATASET])

    def test_holm_correction_is_applied_per_metric(self):
        rows = apply_holm_by_metric(
            [
                {"dataset": "d1", "metric": "NDCG@10", "p_value": 0.01, "alpha": 0.05},
                {"dataset": "d2", "metric": "NDCG@10", "p_value": 0.03, "alpha": 0.05},
                {"dataset": "d3", "metric": "NDCG@10", "p_value": 0.04, "alpha": 0.05},
                {"dataset": "d1", "metric": "MRR@10", "p_value": 0.04, "alpha": 0.05},
            ]
        )

        self.assertAlmostEqual(rows[0]["p_value_holm"], 0.03)
        self.assertAlmostEqual(rows[1]["p_value_holm"], 0.06)
        self.assertAlmostEqual(rows[2]["p_value_holm"], 0.06)
        self.assertAlmostEqual(rows[3]["p_value_holm"], 0.04)
        self.assertTrue(rows[0]["significant_holm"])
        self.assertFalse(rows[1]["significant_holm"])
        self.assertFalse(rows[2]["significant_holm"])
        self.assertTrue(rows[3]["significant_holm"])

    def test_collect_statistical_reports_outputs_long_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            report = root / "comparison.csv"
            report.write_text(
                "dataset,metric,queries,baseline_mean,treatment_mean,delta,relative_delta_pct,p_value,p_value_holm,significant,significant_holm,alpha,treatment_wins,baseline_wins,ties,test,iterations\n"
                "overall_macro,NDCG@10,5,0.4,0.5,0.1,25.0,0.01,0.02,True,True,0.05,4,1,0,test,10000\n",
                encoding="utf-8",
            )
            config = root / "experiments.yaml"
            config.write_text(
                f"""
comparisons:
  - id: bm25_vs_rrf
    baseline: bm25
    treatment: rrf_qwen3_4b_simple
    report: {report}
    per_query_report: {root / "per_query.csv"}
""",
                encoding="utf-8",
            )

            rows = collect_rows(config)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["comparison"], "bm25_vs_rrf")
        self.assertEqual(rows[0]["baseline"], "bm25")
        self.assertEqual(rows[0]["treatment"], "rrf_qwen3_4b_simple")
        self.assertEqual(rows[0]["dataset"], "overall_macro")
        self.assertEqual(rows[0]["p_value_holm"], "0.02")

    def test_one_sided_randomization_p_value_is_more_favorable_for_positive_deltas(self):
        deltas = [1.0, 0.5, 0.25, 0.25]
        one_sided = paired_randomization_p_value(deltas, iterations=256, rng=random.Random(13), alternative="greater")
        two_sided = paired_randomization_p_value(deltas, iterations=256, rng=random.Random(13), alternative="two-sided")

        self.assertLessEqual(one_sided, two_sided)
        self.assertLess(one_sided, 1.0)

    def test_bootstrap_confidence_interval_is_degenerate_for_constant_deltas(self):
        low, high = bootstrap_mean_confidence_interval([0.2, 0.2, 0.2], iterations=128, rng=random.Random(13))

        self.assertAlmostEqual(low, 0.2)
        self.assertAlmostEqual(high, 0.2)

    def test_stratified_macro_statistic_weights_datasets_equally(self):
        statistic = stratified_macro_statistic(
            {
                "large": [1.0, 1.0, 1.0, 1.0],
                "small": [-1.0],
            }
        )

        self.assertAlmostEqual(statistic, 0.0)

    def test_stratified_macro_bootstrap_is_degenerate_for_constant_dataset_deltas(self):
        low, high = stratified_macro_bootstrap_confidence_interval(
            {
                "d1": [0.2, 0.2],
                "d2": [0.4],
            },
            iterations=128,
            rng=random.Random(13),
        )

        self.assertAlmostEqual(low, 0.3)
        self.assertAlmostEqual(high, 0.3)

    def test_holm_correction_is_applied_per_dataset_and_metric_family(self):
        rows = apply_holm_by_dataset_and_metric(
            [
                {"comparison": "c1", "dataset": OVERALL_MICRO_DATASET, "metric": "NDCG@10", "p_value": 0.01, "alpha": 0.05},
                {"comparison": "c2", "dataset": OVERALL_MICRO_DATASET, "metric": "NDCG@10", "p_value": 0.03, "alpha": 0.05},
                {"comparison": "c1", "dataset": OVERALL_MACRO_DATASET, "metric": "NDCG@10", "p_value": 0.04, "alpha": 0.05},
                {"comparison": "c2", "dataset": OVERALL_MACRO_DATASET, "metric": "NDCG@10", "p_value": 0.02, "alpha": 0.05},
            ]
        )

        self.assertAlmostEqual(rows[0]["p_value_adjusted"], 0.02)
        self.assertAlmostEqual(rows[1]["p_value_adjusted"], 0.03)
        self.assertAlmostEqual(rows[2]["p_value_adjusted"], 0.04)
        self.assertAlmostEqual(rows[3]["p_value_adjusted"], 0.04)
        self.assertEqual(rows[0]["adjustment_family"], "overall_micro:NDCG@10")
        self.assertEqual(rows[2]["adjustment_family"], "overall_macro:NDCG@10")

    def test_build_batch_reports_outputs_rrf_vs_rerank_tables(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prepared = root / "prepared"
            runs = root / "runs"

            dataset_queries = {
                "d1": {"q1": "d1", "q2": "d2"},
                "d2": {"q3": "d1", "q4": "d2"},
            }
            for dataset, relevant_by_query in dataset_queries.items():
                write_qrels(
                    prepared / dataset / "qrels_test.tsv",
                    [(query_id, doc_id, 1) for query_id, doc_id in relevant_by_query.items()],
                )

            pair_specs = [
                (
                    "rerank_qwen3_4b",
                    runs / "rerank" / "qwen3-embedding-4b",
                    {"q1", "q4"},
                    "rrf_qwen3_4b_simple",
                    runs / "rrf" / "simple" / "qwen3-embedding-4b",
                    {"q1", "q2", "q3", "q4"},
                ),
                (
                    "rerank_qwen3_8b",
                    runs / "rerank" / "qwen3-embedding-8b",
                    {"q2", "q3"},
                    "rrf_qwen3_8b_simple",
                    runs / "rrf" / "simple" / "qwen3-embedding-8b",
                    {"q1", "q2", "q3"},
                ),
                (
                    "rerank_qwen3_4b_ft",
                    runs / "rerank" / "qwen3-embedding-4b-jua-jurisprudencia",
                    {"q1", "q3"},
                    "rrf_qwen3_4b_ft_simple",
                    runs / "rrf" / "simple" / "qwen3-embedding-4b-jua-jurisprudencia",
                    {"q1", "q2", "q3", "q4"},
                ),
                (
                    "rerank_qwen3_0_6b_ft",
                    runs / "rerank" / "qwen3-embedding-0-6b-jua-v2",
                    {"q4"},
                    "rrf_qwen3_0_6b_ft_simple",
                    runs / "rrf" / "simple" / "qwen3-embedding-0-6b-jua-v2",
                    {"q1", "q2", "q4"},
                ),
            ]

            for rerank_name, rerank_root, rerank_strong, rrf_name, rrf_root, rrf_strong in pair_specs:
                for dataset, relevant_by_query in dataset_queries.items():
                    write_ranked_run(
                        rerank_root / dataset / "run.tsv",
                        run_name=rerank_name,
                        relevant_by_query=relevant_by_query,
                        strong_queries=rerank_strong,
                    )
                    write_ranked_run(
                        rrf_root / dataset / "run.tsv",
                        run_name=rrf_name,
                        relevant_by_query=relevant_by_query,
                        strong_queries=rrf_strong,
                    )

            config = root / "rrf_vs_rerank.yaml"
            config.write_text(
                f"""
defaults:
  prepared: {prepared}
  dataset: all
  metrics: [NDCG@10, MRR@10, MAP@10, Recall@10]
  iterations: 32
  alpha: 0.05

datasets:
  - d1
  - d2

runs:
  - id: rerank_qwen3_4b
    kind: rerank
    model: Qwen/Qwen3-Embedding-4B
    candidate_runs: {runs / "bm25"}
    output: {runs / "rerank"}
    cache: {root / "cache" / "rerank"}
  - id: rerank_qwen3_8b
    kind: rerank
    model: Qwen/Qwen3-Embedding-8B
    candidate_runs: {runs / "bm25"}
    output: {runs / "rerank"}
    cache: {root / "cache" / "rerank"}
  - id: rerank_qwen3_4b_ft
    kind: rerank
    model: ufca-llms/Qwen3-Embedding-4B-jua-jurisprudencia
    candidate_runs: {runs / "bm25"}
    output: {runs / "rerank"}
    cache: {root / "cache" / "rerank"}
  - id: rerank_qwen3_0_6b_ft
    kind: rerank
    model: ufca-llms/Qwen3-Embedding-0.6B-jua-v2
    candidate_runs: {runs / "bm25"}
    output: {runs / "rerank"}
    cache: {root / "cache" / "rerank"}
  - id: rrf_qwen3_4b_simple
    kind: rrf
    bm25_runs: {runs / "bm25"}
    dense_runs: {runs / "dense" / "qwen3-embedding-4b"}
    output: {runs / "rrf"}
    output_subdir: qwen3-embedding-4b
    mode: simple
    k: 60
  - id: rrf_qwen3_8b_simple
    kind: rrf
    bm25_runs: {runs / "bm25"}
    dense_runs: {runs / "dense" / "qwen3-embedding-8b"}
    output: {runs / "rrf"}
    output_subdir: qwen3-embedding-8b
    mode: simple
    k: 60
  - id: rrf_qwen3_4b_ft_simple
    kind: rrf
    bm25_runs: {runs / "bm25"}
    dense_runs: {runs / "dense" / "qwen3-embedding-4b-jua-jurisprudencia"}
    output: {runs / "rrf"}
    output_subdir: qwen3-embedding-4b-jua-jurisprudencia
    mode: simple
    k: 60
  - id: rrf_qwen3_0_6b_ft_simple
    kind: rrf
    bm25_runs: {runs / "bm25"}
    dense_runs: {runs / "dense" / "qwen3-embedding-0-6b-jua-v2"}
    output: {runs / "rrf"}
    output_subdir: qwen3-embedding-0-6b-jua-v2
    mode: simple
    k: 60

comparisons:
  - id: rrf_qwen3_4b_vs_rerank_qwen3_4b
    baseline: rerank_qwen3_4b
    treatment: rrf_qwen3_4b_simple
    report: {root / "reports" / "c1.csv"}
    per_query_report: {root / "reports" / "c1_per_query.csv"}
  - id: rrf_qwen3_8b_vs_rerank_qwen3_8b
    baseline: rerank_qwen3_8b
    treatment: rrf_qwen3_8b_simple
    report: {root / "reports" / "c2.csv"}
    per_query_report: {root / "reports" / "c2_per_query.csv"}
  - id: rrf_qwen3_4b_ft_vs_rerank_qwen3_4b_ft
    baseline: rerank_qwen3_4b_ft
    treatment: rrf_qwen3_4b_ft_simple
    report: {root / "reports" / "c3.csv"}
    per_query_report: {root / "reports" / "c3_per_query.csv"}
  - id: rrf_qwen3_0_6b_ft_vs_rerank_qwen3_0_6b_ft
    baseline: rerank_qwen3_0_6b_ft
    treatment: rrf_qwen3_0_6b_ft_simple
    report: {root / "reports" / "c4.csv"}
    per_query_report: {root / "reports" / "c4_per_query.csv"}
""",
                encoding="utf-8",
            )

            summary_rows, query_rows = build_batch_reports(config, seed=13)

        self.assertEqual(len(summary_rows), 80)
        self.assertEqual(len(query_rows), 64)

        row = next(
            row
            for row in summary_rows
            if row["comparison"] == "rrf_qwen3_4b_vs_rerank_qwen3_4b"
            and row["dataset"] == OVERALL_MICRO_DATASET
            and row["metric"] == "NDCG@10"
        )
        self.assertEqual(row["rerank_system"], "rerank_qwen3_4b")
        self.assertEqual(row["rrf_system"], "rrf_qwen3_4b_simple")
        self.assertEqual(row["baseline_system"], "rerank_qwen3_4b")
        self.assertEqual(row["treatment_system"], "rrf_qwen3_4b_simple")
        self.assertEqual(row["baseline_mean"], row["rerank_mean"])
        self.assertEqual(row["treatment_mean"], row["rrf_mean"])
        self.assertGreater(row["delta_mean"], 0.0)
        self.assertEqual(row["adjustment_method"], "holm-bonferroni")
        self.assertEqual(row["adjustment_family"], "overall_micro:NDCG@10")
        self.assertEqual(row["metric_role"], "primary")
        self.assertEqual(row["paired_units"], 4)
        self.assertEqual(row["queries"], 4)

        stratified = next(
            row
            for row in summary_rows
            if row["comparison"] == "rrf_qwen3_4b_vs_rerank_qwen3_4b"
            and row["dataset"] == OVERALL_MACRO_STRATIFIED_DATASET
            and row["metric"] == "NDCG@10"
        )
        self.assertGreater(stratified["delta_mean"], 0.0)
        self.assertEqual(stratified["paired_units"], 4)
        self.assertEqual(stratified["queries"], 4)
        self.assertEqual(stratified["test"], "paired_approximate_randomization_one_sided_stratified_macro")
        self.assertEqual(stratified["adjustment_family"], "overall_macro_stratified:NDCG@10")

        per_query = next(
            row
            for row in query_rows
            if row["comparison"] == "rrf_qwen3_4b_vs_rerank_qwen3_4b"
            and row["dataset"] == "d1"
            and row["query_id"] == "q2"
            and row["metric"] == "NDCG@10"
        )
        self.assertGreater(per_query["delta"], 0.0)
        self.assertAlmostEqual(per_query["delta"], per_query["rrf"] - per_query["rerank"])


if __name__ == "__main__":
    unittest.main()
