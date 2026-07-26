import csv
import tempfile
import unittest
from pathlib import Path

from hybrid_jus.data_prep.prepare_benchmark_datasets import (
    clean_text,
    normalize_corpus,
    normalize_qrels,
    normalize_queries,
    split_validation,
    write_qrels,
)


class BenchmarkDatasetPreparationTests(unittest.TestCase):
    def test_clean_text_unescapes_html_and_removes_nan_literal(self):
        self.assertEqual(clean_text("<p>Lei&nbsp;14.133</p> nan"), "Lei 14.133")

    def test_normas_tcu_concatenates_assunto_and_textonorma(self):
        mapping = {
            "doc_id": ["id"],
            "doc_text": ["ASSUNTO", "TEXTONORMA"],
            "title": ["ASSUNTO"],
        }
        rows = [{"id": "n1", "ASSUNTO": "Licitações", "TEXTONORMA": "<p>Texto da norma.</p>"}]

        corpus = normalize_corpus(rows, mapping, "normas_tcu")

        self.assertEqual(corpus, [{"_id": "n1", "title": "Licitações", "text": "Licitações\n\nTexto da norma."}])

    def test_juris_tcu_uses_excerto_without_enunciado(self):
        mapping = {
            "doc_id": ["id"],
            "doc_text": ["EXCERTO"],
            "title": ["ENUNCIADO"],
        }
        rows = [{"id": "j1", "ENUNCIADO": "Resumo removido do texto.", "EXCERTO": "Trecho jurídico."}]

        corpus = normalize_corpus(rows, mapping, "juris_tcu")

        self.assertEqual(corpus[0]["text"], "Trecho jurídico.")
        self.assertNotIn("Resumo removido", corpus[0]["text"])

    def test_juris_tcu_accepts_packaged_hf_text_field(self):
        mapping = {
            "doc_id": ["_id", "id"],
            "doc_text": ["EXCERTO", "excerto", "text"],
            "title": ["title"],
        }
        rows = [{"_id": "85434", "title": "358.0/2020.0", "text": "Relatório do acórdão."}]

        corpus = normalize_corpus(rows, mapping, "juris_tcu")

        self.assertEqual(corpus, [{"_id": "85434", "title": "358.0/2020.0", "text": "Relatório do acórdão."}])

    def test_queries_and_qrels_preserve_ids_and_scores(self):
        query_mapping = {"query_id": ["query_id"], "query_text": ["question"]}
        qrel_mapping = {
            "qrel_query_id": ["query_id"],
            "qrel_doc_id": ["doc_id"],
            "qrel_score": ["score"],
        }

        queries = normalize_queries([{"query_id": 7, "question": "Pergunta fiscal?"}], query_mapping, "br_taxqa")
        qrels = normalize_qrels([{"query_id": 7, "doc_id": 42, "score": 2}], qrel_mapping)

        self.assertEqual(queries, [{"_id": "7", "text": "Pergunta fiscal?"}])
        self.assertEqual(qrels, [{"query-id": "7", "corpus-id": "42", "score": 2.0}])

    def test_normas_tcu_accepts_packaged_hf_text_field(self):
        mapping = {
            "doc_id": ["_id", "id"],
            "doc_text": ["ASSUNTO", "assunto", "TEXTONORMA", "textonorma", "text"],
            "title": ["title"],
        }
        rows = [{"_id": "NORMA-33728", "title": "28/2024", "text": "Subdelega competências."}]

        corpus = normalize_corpus(rows, mapping, "normas_tcu")

        self.assertEqual(corpus, [{"_id": "NORMA-33728", "title": "28/2024", "text": "Subdelega competências."}])

    def test_validation_split_has_no_query_overlap(self):
        rows = [{"query-id": f"q{i}", "corpus-id": f"d{i}", "score": 1.0} for i in range(10)]

        train, validation = split_validation(rows, validation_ratio=0.2, seed=42)

        train_ids = {row["query-id"] for row in train}
        validation_ids = {row["query-id"] for row in validation}
        self.assertEqual(len(validation_ids), 2)
        self.assertFalse(train_ids & validation_ids)

    def test_qrels_writer_contract(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "qrels.tsv"
            write_qrels([{"query-id": "q1", "corpus-id": "d1", "score": 1.0}], path)

            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))

        self.assertEqual(rows, [{"query-id": "q1", "corpus-id": "d1", "score": "1.0"}])



if __name__ == "__main__":
    unittest.main()
