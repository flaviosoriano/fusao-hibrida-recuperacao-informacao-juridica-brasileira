import unittest

from hybrid_jus.reranking.embedding.reranker import Candidate, limit_candidates, rerank_candidates, run_name


class EmbeddingRerankerTests(unittest.TestCase):
    def test_limit_candidates_keeps_first_stage_top_k(self):
        ranking = [("d3", 3, 0.3), ("d1", 1, 0.9), ("d2", 2, 0.5)]

        candidates = limit_candidates(ranking, candidate_top_k=2)

        self.assertEqual(candidates, [Candidate("d1", 1, 0.9), Candidate("d2", 2, 0.5)])

    def test_rerank_candidates_uses_embedding_score_then_candidate_rank_then_doc_id(self):
        candidates = [
            Candidate("d1", 3, 0.1),
            Candidate("d2", 1, 0.9),
            Candidate("d3", 2, 0.8),
            Candidate("d4", 4, 0.7),
        ]
        scores = {"d1": 0.8, "d2": 0.8, "d3": 0.9}

        results = rerank_candidates(candidates, scores_by_doc=scores, top_k=3)

        self.assertEqual(
            [(result.doc_id, result.rank, result.score) for result in results],
            [("d3", 1, 0.9), ("d2", 2, 0.8), ("d1", 3, 0.8)],
        )

    def test_run_name_records_candidate_cutoff_and_model(self):
        self.assertEqual(
            run_name("qwen3-embedding-4b", candidate_top_k=1000, top_k=100, max_length=8192),
            "bm25_rerank_qwen3-embedding-4b_cand-1000_top-100_maxlen-8192",
        )


if __name__ == "__main__":
    unittest.main()
