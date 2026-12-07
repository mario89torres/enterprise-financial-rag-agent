import json
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from app.agent.orchestrator import MockAgentOrchestrator  # noqa: E402
from app.retrieval import HybridRetriever, load_corpus  # noqa: E402
from evaluate import evaluate  # noqa: E402

ITEMS = json.load(open(os.path.join(REPO_ROOT, "data", "evaluation_dataset.json"), encoding="utf-8"))
RAW = os.path.join(REPO_ROOT, "data", "raw_docs")


class TestAgentOnEvalSet(unittest.TestCase):
    def check(self, retriever):
        summary, rows = evaluate(MockAgentOrchestrator(retriever), ITEMS)
        failed = [r["id"] for r in rows if not r["correct"]]
        self.assertEqual(summary["false_abstentions"], 0, rows)
        self.assertEqual(summary["abstention_recall"], 1.0, failed)
        self.assertGreaterEqual(summary["answer_accuracy"], 0.9, failed)
        return summary

    def test_bm25(self):
        self.check(HybridRetriever(load_corpus(RAW)))

    def test_hybrid_with_chroma(self):
        try:
            from tests._hash_embedder import HashEmbedder
        except ImportError as exc:
            self.skipTest(str(exc))
        r = HybridRetriever(load_corpus(RAW), embedding_function=HashEmbedder())
        self.assertEqual(r.mode, "hybrid", r.dense_error)
        self.check(r)

    def test_calculator_uses_evidence_and_requested_periods(self):
        o = MockAgentOrchestrator(HybridRetriever(load_corpus(RAW)))
        res = o.answer_question("Compara la Utilidad Neta del 3T24 contra el 4T24.")
        calc = res["calculations"][0]
        self.assertEqual((calc["from"], calc["to"], calc["formatted"]), ("3T24", "4T24", "+4.51%"))
        self.assertEqual(res["chart_data"]["values"], [14248.0, 14890.0])
        # 3T23 is not in the corpus: no calculation between the wrong periods
        res = o.answer_question("¿Cuál fue la Utilidad Neta de Meridian en el 3T24 y cuánto creció respecto al 3T23?")
        self.assertEqual(res["calculations"], [])
        self.assertIn("7.8%", res["answer"])


if __name__ == "__main__":
    unittest.main()
