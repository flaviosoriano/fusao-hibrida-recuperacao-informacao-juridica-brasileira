import csv
from pathlib import Path

from hybrid_jus.evaluation.visualize_rrf_vs_rerank import render_visualizations


def write_stats_report(path: Path) -> None:
    rows = []
    comparisons = [
        "rrf_qwen3_4b_vs_rerank_qwen3_4b",
        "rrf_qwen3_8b_vs_rerank_qwen3_8b",
        "rrf_qwen3_4b_ft_vs_rerank_qwen3_4b_ft",
        "rrf_qwen3_0_6b_ft_vs_rerank_qwen3_0_6b_ft",
    ]
    for index, comparison in enumerate(comparisons):
        for dataset in ["overall_micro", "overall_macro"]:
            delta = 0.01 * (index + 1)
            rows.append(
                {
                    "comparison": comparison,
                    "metric": "NDCG@10",
                    "dataset": dataset,
                    "delta_mean": delta,
                    "ci95_low": delta - 0.005,
                    "ci95_high": delta + 0.005,
                    "significant_adjusted": str(index == 0),
                    "wins": 5 + index,
                    "losses": 2,
                    "ties": 1,
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_render_visualizations_writes_expected_figures(tmp_path: Path) -> None:
    input_path = tmp_path / "statistical_tests.csv"
    output_dir = tmp_path / "figures"
    write_stats_report(input_path)

    outputs = render_visualizations(
        input_path=input_path,
        output_dir=output_dir,
        metric="NDCG@10",
        aggregate="overall_micro",
        fmt="png",
        dpi=80,
    )

    assert [path.name for path in outputs] == [
        "overall_ndcg_10_deltas.png",
        "ndcg_10_delta_heatmap.png",
        "overall_micro_ndcg_10_wins_losses_ties.png",
    ]
    assert all(path.exists() and path.stat().st_size > 0 for path in outputs)
