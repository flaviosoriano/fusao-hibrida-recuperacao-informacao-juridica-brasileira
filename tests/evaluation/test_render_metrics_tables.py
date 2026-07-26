from pathlib import Path

from hybrid_jus.evaluation.render_metrics_tables import render_tables


def write_metrics(path: Path, ndcg: float, mrr: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "dataset,qrels,run,queries,NDCG@10,MRR@10",
                f"jua,qrels.tsv,run.tsv,2,{ndcg},{mrr}",
                f"overall,multiple,multiple,2,{ndcg},{mrr}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_render_tables_from_configured_reports(tmp_path: Path) -> None:
    first_report = tmp_path / "first" / "metrics.csv"
    second_report = tmp_path / "second" / "metrics.csv"
    write_metrics(first_report, 0.2, 0.3)
    write_metrics(second_report, 0.4, 0.1)

    config = tmp_path / "experiment.yaml"
    config.write_text(
        "\n".join(
            [
                "runs:",
                "  - id: bm25",
                "    kind: bm25",
                f"    report: {first_report}",
                "  - id: dense_qwen3_4b",
                "    kind: dense",
                f"    report: {second_report}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "tables"
    outputs = render_tables(
        config_path=config,
        output_dir=output_dir,
        metrics=("NDCG@10", "MRR@10"),
        dataset_order=("jua", "overall"),
    )

    assert outputs == [
        output_dir / "model_metrics_by_dataset.md",
        output_dir / "model_metrics_by_dataset.csv",
        output_dir / "model_metrics_overall.md",
        output_dir / "model_metrics_overall.csv",
    ]
    table = outputs[0].read_text(encoding="utf-8")
    assert "| BM25 | bm25 | 2 | 0.2000 | **0.3000** |" in table
    assert "| Dense Qwen3 4B | dense | 2 | **0.4000** | 0.1000 |" in table

    csv_rows = outputs[1].read_text(encoding="utf-8").splitlines()
    assert csv_rows[0] == "dataset,run_id,model,kind,queries,NDCG@10,MRR@10"
    assert "jua,bm25,BM25,bm25,2,0.2000,0.3000" in csv_rows
