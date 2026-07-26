import csv
import json
import tempfile
import unittest
from pathlib import Path

from hybrid_jus.retrieval.bm25.io import BM25Result, document_text, read_run, write_run
from hybrid_jus.retrieval.bm25.run import resolve_workers, retrieve_dataset
from hybrid_jus.retrieval.bm25.retriever import BM25Index, tokenize
from hybrid_jus.evaluation.evaluate_runs import METRICS, evaluate_datasets, evaluate_run, overall_row, write_report


class BM25Tests(unittest.TestCase):
    def test_tokenizer_preserves_portuguese_and_legal_citations(self):
        tokens = tokenize("Lei 14.133/2021, licitação pública e Acórdão-TCU.")

        self.assertIn("lei", tokens)
        self.assertIn("14.133/2021", tokens)
        self.assertIn("licitação", tokens)
        self.assertIn("acórdão-tcu", tokens)

    def test_exact_lexical_match_ranks_first(self):
        index = BM25Index.from_documents(
            [
                ("d1", "licitação pregão Lei 14.133/2021"),
                ("d2", "aposentadoria pensão Lei"),
                ("d3", "orçamento público"),
            ]
        )

        results = index.search("pregão Lei 14.133/2021", top_k=3)

        self.assertEqual(results[0].doc_id, "d1")
        self.assertGreater(results[0].score, results[-1].score)

    def test_document_text_includes_non_duplicate_title(self):
        text = document_text({"title": "Licitações", "text": "Pesquisa de mercado."})

        self.assertEqual(text, "Licitações\n\nPesquisa de mercado.")

    def test_run_writer_preserves_order_and_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.tsv"
            write_run(
                path,
                [
                    ("q1", BM25Result(doc_id="d2", rank=1, score=2.0)),
                    ("q1", BM25Result(doc_id="d1", rank=2, score=1.0)),
                ],
                run_name="bm25_test",
            )

            rows = read_run(path)

        self.assertEqual(rows["q1"], [("d2", 1, 2.0), ("d1", 2, 1.0)])

    def test_evaluate_run_uses_paper_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            qrels_path = root / "qrels_test.tsv"
            run_path = root / "run.tsv"
            qrels_path.write_text(
                "query-id\tcorpus-id\tscore\n"
                "q1\td1\t2\n"
                "q1\td3\t1\n"
                "q2\td4\t1\n",
                encoding="utf-8",
            )
            write_run(
                run_path,
                [
                    ("q1", BM25Result(doc_id="d2", rank=1, score=3.0)),
                    ("q1", BM25Result(doc_id="d1", rank=2, score=2.0)),
                    ("q1", BM25Result(doc_id="d3", rank=3, score=1.0)),
                    ("q2", BM25Result(doc_id="d5", rank=1, score=1.0)),
                ],
                run_name="bm25_test",
            )

            scores = evaluate_run(qrels_path=qrels_path, run_path=run_path)

        self.assertEqual(scores["queries"], 2)
        self.assertAlmostEqual(scores["MRR@10"], 0.25)
        self.assertAlmostEqual(scores["Recall@10"], 0.5)
        self.assertIn("P@10", scores)
        self.assertIn("NDCG@1", scores)
        self.assertIn("Recall@100", scores)
        self.assertIn("MRR@5", scores)
        self.assertIn("MAP@20", scores)
        self.assertGreater(scores["NDCG@10"], 0.0)
        self.assertGreater(scores["MAP@10"], 0.0)

    def test_report_writer_supports_csv_tsv_and_json(self):
        rows = [{"dataset": "tiny", "qrels": "qrels.tsv", "run": "run.tsv", "queries": 1}]
        rows[0].update({metric: 1.0 for metric in METRICS})
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "metrics.csv"
            tsv_path = root / "metrics.tsv"
            json_path = root / "metrics.json"

            write_report(rows, csv_path)
            write_report(rows, tsv_path)
            write_report(rows, json_path)

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            with tsv_path.open("r", encoding="utf-8", newline="") as handle:
                tsv_rows = list(csv.DictReader(handle, delimiter="\t"))
            json_rows = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertEqual(csv_rows[0]["dataset"], "tiny")
        self.assertIn("P@10", csv_rows[0])
        self.assertEqual(tsv_rows[0]["dataset"], "tiny")
        self.assertIn("P@10", tsv_rows[0])
        self.assertIn("MAP@100", tsv_rows[0])
        self.assertEqual(json_rows[0]["dataset"], "tiny")

    def test_overall_row_is_simple_mean_across_datasets(self):
        rows = [
            {"dataset": "small", "qrels": "q1.tsv", "run": "r1.tsv", "queries": 1},
            {"dataset": "large", "qrels": "q2.tsv", "run": "r2.tsv", "queries": 3},
        ]
        rows[0].update({metric: 1.0 for metric in METRICS})
        rows[1].update({metric: 0.0 for metric in METRICS})

        row = overall_row(rows)

        self.assertEqual(row["dataset"], "overall")
        self.assertEqual(row["queries"], 4)
        self.assertAlmostEqual(row["NDCG@10"], 0.5)
        self.assertAlmostEqual(row["MRR@10"], 0.5)
        self.assertAlmostEqual(row["MAP@10"], 0.5)
        self.assertAlmostEqual(row["Recall@10"], 0.5)
        self.assertAlmostEqual(row["P@100"], 0.5)

    def test_evaluate_datasets_reports_missing_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset = root / "prepared" / "tiny"
            dataset.mkdir(parents=True)
            (dataset / "qrels_test.tsv").write_text(
                "query-id\tcorpus-id\tscore\nq1\td1\t1\n",
                encoding="utf-8",
            )

            with self.assertRaises(FileNotFoundError):
                evaluate_datasets(
                    prepared_dir=root / "prepared",
                    runs_dir=root / "runs",
                    dataset="tiny",
                )

    def test_evaluate_datasets_rejects_explicit_qrels_for_all_datasets(self):
        with self.assertRaises(ValueError):
            evaluate_datasets(
                prepared_dir=Path("prepared"),
                runs_dir=Path("runs"),
                dataset="all",
                qrels_path=Path("qrels.tsv"),
            )

    def test_retrieve_dataset_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset = root / "prepared" / "tiny"
            dataset.mkdir(parents=True)
            (dataset / "corpus.jsonl").write_text(
                '{"_id": "d1", "title": "", "text": "licitação pregão"}\n'
                '{"_id": "d2", "title": "", "text": "aposentadoria"}\n',
                encoding="utf-8",
            )
            (dataset / "queries.jsonl").write_text(
                '{"_id": "q1", "text": "pregão"}\n',
                encoding="utf-8",
            )

            run_path = retrieve_dataset(
                dataset_dir=dataset,
                output_dir=root / "runs",
                top_k=10,
                k1=1.5,
                b=0.75,
                include_title=True,
                workers=1,
            )

            with run_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertEqual(rows[0]["query-id"], "q1")
        self.assertEqual(rows[0]["corpus-id"], "d1")

    def test_parallel_retrieve_matches_serial_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset = root / "prepared" / "tiny"
            dataset.mkdir(parents=True)
            (dataset / "corpus.jsonl").write_text(
                '{"_id": "d1", "title": "", "text": "licitação pregão contrato"}\n'
                '{"_id": "d2", "title": "", "text": "aposentadoria pensão benefício"}\n'
                '{"_id": "d3", "title": "", "text": "orçamento público licitação"}\n',
                encoding="utf-8",
            )
            (dataset / "queries.jsonl").write_text(
                '{"_id": "q1", "text": "pregão licitação"}\n'
                '{"_id": "q2", "text": "aposentadoria benefício"}\n',
                encoding="utf-8",
            )

            serial_path = retrieve_dataset(
                dataset_dir=dataset,
                output_dir=root / "serial",
                top_k=10,
                k1=1.5,
                b=0.75,
                include_title=True,
                workers=1,
            )
            parallel_path = retrieve_dataset(
                dataset_dir=dataset,
                output_dir=root / "parallel",
                top_k=10,
                k1=1.5,
                b=0.75,
                include_title=True,
                workers=2,
            )

            serial_rows = serial_path.read_text(encoding="utf-8")
            parallel_rows = parallel_path.read_text(encoding="utf-8")

        self.assertEqual(parallel_rows, serial_rows)

    def test_resolve_workers(self):
        self.assertGreaterEqual(resolve_workers(0), 1)
        self.assertEqual(resolve_workers(1), 1)
        self.assertEqual(resolve_workers(3), 3)
        with self.assertRaises(ValueError):
            resolve_workers(-1)


if __name__ == "__main__":
    unittest.main()
