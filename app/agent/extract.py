"""Deterministic extraction of figures from retrieved report chunks.

Charts and calculator inputs come from the retrieved text, never from hard-coded numbers:
if a figure is not in the evidence, no chart or calculation is produced.
"""
import re
from typing import Any, Dict, List, Optional


def _num(s: str) -> float:
    return float(s.replace(",", ""))


PATTERNS = {
    "utilidad_neta": (re.compile(r"Utilidad Neta(?:\s+récord)?\s+de\s+([\d,]+(?:\.\d+)?)\s+millones", re.I), "Utilidad Neta (mdp)"),
    "roe": (re.compile(r"\*\*ROE[^*]*:\*\*\s*([\d.]+)%"), "ROE (%)"),
    "icor": (re.compile(r"\*\*Índice de Cartera Vencida[^*]*:\*\*\s*([\d.]+)%"), "ICOR (%)"),
}
CARTERA_RE = re.compile(r"\*\*Crédito (Comercial|Corporativo|de Gobierno|al Consumo):\*\*\s*([\d,]+)\s*mdp")


def metric_for_question(question: str) -> Optional[str]:
    q = question.lower()
    if "utilidad" in q:
        return "utilidad_neta"
    if "roe" in q:
        return "roe"
    if "icor" in q or "cartera vencida" in q:
        return "icor"
    return None


def values_by_period(metric: str, chunks: List[Dict[str, Any]]) -> Dict[str, float]:
    pattern = PATTERNS[metric][0]
    out: Dict[str, float] = {}
    for c in chunks:
        m = pattern.search(c["content"])
        p = c["metadata"].get("periodo")
        if m and p and p not in out:
            out[p] = _num(m.group(1))
    return dict(sorted(out.items(), key=lambda kv: (kv[0][-2:], kv[0][0])))  # chronological: 3T24 < 4T24


def chart_from_evidence(question: str, chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    q = question.lower()
    metric = metric_for_question(question)
    if metric and any(w in q for w in ("compara", "comparativa", "evolución", "evolucion", "variación", "variacion", "contra")):
        vals = values_by_period(metric, chunks)
        if len(vals) >= 2:
            return {"type": "bar", "title": f"{PATTERNS[metric][1]} por periodo", "metric_label": PATTERNS[metric][1],
                    "categories": list(vals), "values": list(vals.values())}
    if any(w in q for w in ("distribución", "distribucion", "composición", "composicion", "segmento")) and "cartera" in q:
        for c in chunks:
            rows = CARTERA_RE.findall(c["content"])
            if rows:
                return {"type": "bar", "title": f"Cartera de crédito vigente {c['metadata'].get('periodo')} (mdp)",
                        "metric_label": "Saldo (mdp)", "categories": [r[0] for r in rows], "values": [_num(r[1]) for r in rows]}
    return None
