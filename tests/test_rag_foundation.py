import json
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from app.agent.tools import calculator


class TestFinancialRagAgent(unittest.TestCase):
    def test_evaluation_dataset_schema_and_abstention_case(self):
        eval_path = os.path.join(REPO_ROOT, "data", "evaluation_dataset.json")
        with open(eval_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        self.assertGreaterEqual(len(items), 4)
        periods = {item["required_period"] for item in items}
        self.assertIn("none", periods)
        for item in items:
            for key in ("id", "question", "expected_answer", "required_period", "key_metrics"):
                self.assertIn(key, item)

    def test_sample_reports_exist_and_are_sanitized(self):
        raw_dir = os.path.join(REPO_ROOT, "data", "raw_docs")
        md_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".md"))
        self.assertGreaterEqual(len(md_files), 2)
        for fn in md_files:
            with open(os.path.join(raw_dir, fn), "r", encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn("Meridian", content)
            self.assertGreater(len(content), 100)

    def test_calculator_module_exports_tools(self):
        public_callables = [n for n in dir(calculator) if not n.startswith("_") and callable(getattr(calculator, n))]
        self.assertGreaterEqual(len(public_callables), 1)


if __name__ == "__main__":
    unittest.main()
