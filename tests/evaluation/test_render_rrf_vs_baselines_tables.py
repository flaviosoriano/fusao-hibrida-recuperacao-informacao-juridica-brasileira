import csv
from pathlib import Path

from hybrid_jus.evaluation.render_rrf_vs_baselines_tables import render_tables


def write_stats_report(path: Path) -> None:
    rows = []
    comparisons = [
        ("bm25_vs_rrf_qwen3_4b_simple", "bm25", "rrf_qwen3_4b_simple"),
        ("dense_qwen3_4b_vs_rrf_qwen3_4b_simple", "dense_qwen3_4b", "rrf_qwen3_4b_simple"),
    ]
    for index, (comparison, baseline_system, treatment_system) in enumerate(comparisons):
        for dataset in ["br_taxqa", "overall_micro", "overall_macro", "overall_macro_stratified"]:
            for metric in ["NDCG@10", "MRR@10", "MAP@10", "Recall@10"]:
                delta = 0.01 * (index + 1)
                rows.append(
                    {
                        "comparison": comparison,
                        "dataset": dataset,
                        "metric": metric,
                        "baseline_system": baseline_system,
                        "treatment_system": treatment_system,
                        "baseline_mean": 0.4,
                        "treatment_mean": 0.4 + delta,
                        "delta_mean": delta,
                        "ci95_low": delta - 0.001,
                        "ci95_high": delta + 0.001,
                        "p_value": 0.01,
                        "p_value_adjusted": 0.02,
                        "significant_raw": "True",
                        "significant_adjusted": "True",
                        "wins": 7,
                        "losses": 3,
                        "ties": 2,
                    }
                )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_render_tables_writes_markdown_outputs(tmp_path: Path) -> None:
    input_path = tmp_path / "statistical_tests.csv"
    output_dir = tmp_path / "tables"
    write_stats_report(input_path)

    outputs = render_tables(input_path=input_path, output_dir=output_dir, metric="NDCG@10")

    assert [path.name for path in outputs] == [
        "overall_macro.md",
        "overall_macro_stratified.md",
        "overall_micro.md",
        "ndcg_10_by_dataset.md",
        "overall_macro_wide.csv",
        "overall_macro_stratified_wide.csv",
        "overall_micro_wide.csv",
    ]
    assert all(path.exists() for path in outputs)
    assert "RRF 4B vs BM25" in (output_dir / "overall_micro.md").read_text(encoding="utf-8")
    assert "bm25" in (output_dir / "overall_micro.md").read_text(encoding="utf-8")
    assert "+0.0100**" in (output_dir / "ndcg_10_by_dataset.md").read_text(encoding="utf-8")
