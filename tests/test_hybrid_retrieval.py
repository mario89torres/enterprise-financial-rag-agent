import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from app.retrieval import HybridRetriever, lexical_support, load_corpus  # noqa: E402

RAW = os.path.join(REPO_ROOT, "data", "raw_docs")


class TestCorpus(unittest.TestCase):
    def test_markdown_reports_are_ingested_with_periods(self):
        chunks = load_corpus(RAW)
        self.assertGreaterEqual(len(chunks), 6)
        self.assertEqual({c["metadata"]["periodo"] for c in chunks}, {"3T24", "4T24"})
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))


class TestBM25Only(unittest.TestCase):
    def setUp(self):
        self.r = HybridRetriever(load_corpus(RAW))

    def test_mode_is_bm25_without_embeddings(self):
        self.assertEqual(self.r.mode, "bm25")

    def test_period_filter(self):
        hits = self.r.search_hits("cartera automotriz", periodo_filter="4T24", top_k=3)
        self.assertTrue(hits)
        self.assertTrue(all(h.chunk["metadata"]["periodo"] == "4T24" for h in hits))
        self.assertIn("Automotriz", hits[0].chunk["content"])


class TestHybridWithChroma(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import chromadb  # noqa: F401
            from tests._hash_embedder import HashEmbedder
        except ImportError as exc:
            raise unittest.SkipTest(f"chromadb not installed: {exc}")
        cls.r = HybridRetriever(load_corpus(RAW), embedding_function=HashEmbedder())

    def test_dense_index_is_active(self):
        self.assertEqual(self.r.mode, "hybrid", self.r.dense_error)

    def test_rrf_fuses_both_rankings(self):
        hits = self.r.search_hits("ROE e ICOR", top_k=4)
        self.assertTrue(any(h.bm25_rank and h.dense_rank for h in hits))
        scores = [h.score for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_dense_respects_period_filter(self):
        hits = self.r.search_hits("utilidad neta", periodo_filter="3T24", top_k=3)
        self.assertTrue(all(h.chunk["metadata"]["periodo"] == "3T24" for h in hits))


class TestEvidenceSupport(unittest.TestCase):
    def test_off_topic_question_has_no_support(self):
        text = " ".join(c["content"] for c in load_corpus(RAW))
        self.assertEqual(lexical_support("¿Cuánto invirtió Meridian en compra de criptomonedas durante 2024?", text), 0.0)
        self.assertGreater(lexical_support("¿Cuál fue el ROE en el 4T24?", text), 0.9)


if __name__ == "__main__":
    unittest.main()
