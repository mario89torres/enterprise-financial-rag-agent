"""Scores the agent on data/evaluation_dataset.json.

Metrics
* answer_accuracy   - answerable questions whose answer contains every key metric
* abstention_recall - out-of-scope questions where the agent abstained
* false_abstentions - answerable questions where the agent wrongly abstained
* citation_period_accuracy - answerable questions whose citations come from the required period(s)

Usage:  python scripts/evaluate.py [--json report.json] [--min-accuracy 0.9]
Runs the offline extractive orchestrator (no API key needed) on the configured retriever
(hybrid when an embedding model is available, otherwise BM25).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.agent.orchestrator import MockAgentOrchestrator  # noqa: E402


def evaluate(orchestrator, items):
    rows = []
    for it in items:
        res = orchestrator.answer_question(it["question"])
        oos = it["required_period"] == "none"
        found = [k for k in it["key_metrics"] if k in res["answer"]]
        cited = {c.split("Periodo: `")[1].split("`")[0] for c in res.get("citations", []) if "Periodo: `" in c}
        want = {"3T24", "4T24"} if it["required_period"] == "both" else {it["required_period"]}
        rows.append({
            "id": it["id"], "category": it.get("category", ""), "out_of_scope": oos,
            "abstained": res.get("abstained", False),
            "correct": res.get("abstained", False) if oos else len(found) == len(it["key_metrics"]),
            "metrics_found": f"{len(found)}/{len(it['key_metrics'])}",
            "citation_period_ok": None if oos else (want <= cited if it["required_period"] == "both" else cited <= want and bool(cited)),
        })
    ans = [r for r in rows if not r["out_of_scope"]]
    oos = [r for r in rows if r["out_of_scope"]]
    summary = {
        "retrieval_mode": orchestrator.pipeline.retriever.mode,
        "questions": len(rows),
        "answer_accuracy": round(sum(r["correct"] for r in ans) / len(ans), 3),
        "abstention_recall": round(sum(r["abstained"] for r in oos) / len(oos), 3) if oos else None,
        "false_abstentions": sum(r["abstained"] for r in ans),
        "citation_period_accuracy": round(sum(bool(r["citation_period_ok"]) for r in ans) / len(ans), 3),
        "overall_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the full report to this file")
    ap.add_argument("--min-accuracy", type=float, default=0.0, help="exit 1 if overall accuracy is below this")
    args = ap.parse_args()
    items = json.loads((ROOT / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
    orch = MockAgentOrchestrator()
    summary, rows = evaluate(orch, items)
    if orch.pipeline.retriever.dense_error:
        print(f"[note] dense retrieval unavailable -> BM25 only ({orch.pipeline.retriever.dense_error})")
    print(f"{'id':8} {'category':13} {'ok':4} {'metrics':8} {'abstained':9} citations")
    for r in rows:
        print(f"{r['id']:8} {r['category']:13} {'yes' if r['correct'] else 'NO':4} {r['metrics_found']:8} "
              f"{str(r['abstained']):9} {r['citation_period_ok']}")
    print(json.dumps(summary, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if summary["overall_accuracy"] >= args.min_accuracy else 1)


if __name__ == "__main__":
    main()
