"""Agentic RAG orchestrators over the Meridian (fictional) quarterly reports.

Pipeline for every question:
  1. Period detection (3T24 / 4T24) -> metadata filter for the retriever.
  2. Hybrid retrieval (BM25 + Chroma dense, RRF fusion) -> app/retrieval/hybrid.py.
  3. Evidence guardrail: if the question's specific terms are not supported by the
     retrieved text, the agent abstains instead of answering.
  4. Deterministic calculator tool for period-over-period changes, using figures
     extracted from the retrieved evidence.
  5. Synthesis: Gemini when GEMINI_API_KEY is set, otherwise an extractive answer.
"""
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

from app.agent.extract import chart_from_evidence, metric_for_question, values_by_period
from app.agent.tools.calculator import financial_calculator
from app.config import settings
from app.retrieval import HybridRetriever, lexical_support, load_corpus

try:
    from google import genai
    from google.genai import types
except ImportError:  # optional dependency
    genai = None
    types = None

ABSTAIN_MESSAGE = "No se encontró información sobre esta consulta en los reportes financieros disponibles (3T24 / 4T24)."
MIN_SUPPORT = float(os.getenv("MIN_EVIDENCE_SUPPORT", "0.25"))
COMPARE_WORDS = ("variacion", "variación", "crecio", "creció", "cambio", "compara", "contra", "diferencia", "evolución", "evolucion")


@lru_cache(maxsize=1)
def default_retriever() -> HybridRetriever:
    return HybridRetriever(
        load_corpus(settings.data_raw_dir),
        embedding_model_name=settings.embedding_model_name,
        persist_dir=settings.chroma_persist_dir,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
    )


def _citation(c: Dict[str, Any]) -> str:
    m = c["metadata"]
    loc = f"Sección: *{m['section']}*" if m.get("section") else f"Página: *{m.get('page')}*"
    return f"**{m['source']}** ({loc}, Periodo: `{m['periodo']}`)"


class RAGPipeline:
    """Retrieval, guardrail and tools shared by both orchestrators."""

    def __init__(self, retriever: Optional[HybridRetriever] = None):
        self.retriever = retriever or default_retriever()

    def run(self, question: str) -> Dict[str, Any]:
        periodos = list(dict.fromkeys(p.upper() for p in re.findall(r"\b([1-4][tTqQ]\d{2})\b", question)))
        periodos = [p.replace("Q", "T") for p in periodos]
        known = {c["metadata"].get("periodo") for c in self.retriever.chunks}
        en_corpus = [p for p in periodos if p in known]
        filtro = en_corpus[0] if len(en_corpus) == 1 else None
        hits = self.retriever.search_hits(question, periodo_filter=filtro, top_k=4 if len(en_corpus) != 1 else 3)

        support = max((lexical_support(question, h.chunk["content"]) for h in hits), default=0.0)
        trace = [{
            "tool": "tool_retrieval_engine",
            "title": f"Recuperación híbrida ({self.retriever.mode.upper()})",
            "details": f"Filtro de periodo: `{filtro or 'todos'}`. Fragmentos: "
                       + ", ".join(f"{h.chunk['id']} (RRF {h.score}, BM25 #{h.bm25_rank}, denso #{h.dense_rank})" for h in hits),
        }]
        state: Dict[str, Any] = {"question": question, "periodos": en_corpus, "filtro": filtro, "hits": hits,
                                 "support": round(support, 2), "trace": trace, "calculations": [], "chart_data": None}

        if periodos and not en_corpus:
            trace.append({"tool": "guardrail_evidence_check", "title": "Guardrail de periodo",
                          "details": f"Periodo(s) {', '.join(periodos)} fuera del corpus ({', '.join(sorted(known))}): el agente se abstiene."})
            state["abstain"] = True
            return state
        if not hits or support < MIN_SUPPORT:
            trace.append({"tool": "guardrail_evidence_check", "title": "Guardrail de evidencia",
                          "details": f"Soporte léxico {support:.2f} < {MIN_SUPPORT}: el agente se abstiene."})
            state["abstain"] = True
            return state
        state["abstain"] = False
        trace.append({"tool": "guardrail_evidence_check", "title": "Guardrail de evidencia",
                      "details": f"Soporte léxico {support:.2f} ≥ {MIN_SUPPORT}: hay evidencia para responder."})

        chunks = [h.chunk for h in hits]
        metric = metric_for_question(question)
        if metric and any(w in question.lower() for w in COMPARE_WORDS):
            vals = values_by_period(metric, chunks)
            if periodos:  # compare exactly the periods the user asked about, or nothing
                vals = {p: v for p, v in vals.items() if p in periodos} if len(periodos) >= 2 else {}
            if len(vals) >= 2:
                (p_old, v_old), (p_new, v_new) = list(vals.items())[0], list(vals.items())[-1]
                res = financial_calculator(v_new, v_old, "pct_change")
                state["calculations"].append({"metric": metric, "from": p_old, "to": p_new, **res})
                trace.append({"tool": "tool_financial_calculator", "title": "Calculadora financiera determinista",
                              "details": f"{metric}: {p_old}={v_old} → {p_new}={v_new} ⇒ {res.get('formatted')}"})

        state["chart_data"] = chart_from_evidence(question, chunks)
        if state["chart_data"]:
            trace.append({"tool": "tool_chart_visualizer", "title": "Gráfica desde la evidencia",
                          "details": state["chart_data"]["title"]})
        return state

    @staticmethod
    def answer_chunks(state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Best chunk per requested period (multi-period questions) or the top-2 distinct chunks."""
        chunks = [h.chunk for h in state["hits"]]
        if len(state["periodos"]) > 1:
            picked = []
            for p in state["periodos"]:
                best = next((c for c in chunks if c["metadata"]["periodo"] == p), None)
                if best:
                    picked.append(best)
            return picked or chunks[:2]
        return chunks[:2]


class MockAgentOrchestrator:
    """Offline orchestrator: same retrieval, guardrail and tools; extractive synthesis (no LLM)."""

    def __init__(self, retriever: Optional[HybridRetriever] = None):
        self.pipeline = RAGPipeline(retriever)

    def answer_question(self, question: str) -> Dict[str, Any]:
        s = self.pipeline.run(question)
        base = {"periodo_identificado": ", ".join(s["periodos"]) or None, "execution_trace": s["trace"],
                "tools_executed": [t["tool"] for t in s["trace"]], "retrieval_mode": self.pipeline.retriever.mode}
        if s["abstain"]:
            return {**base, "answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True, "chart_data": None}
        picked = RAGPipeline.answer_chunks(s)
        parts = [c["content"] for c in picked]
        for calc in s["calculations"]:
            parts.append(f"**Cálculo verificado ({calc['metric']}, {calc['from']} → {calc['to']}):** {calc.get('formatted')}")
        return {**base, "answer": "\n\n---\n\n".join(parts), "citations": [_citation(c) for c in picked],
                "abstained": False, "chart_data": s["chart_data"], "calculations": s["calculations"]}


class GeminiAgentOrchestrator:
    """Gemini synthesis on top of the same pipeline; falls back to the extractive answer offline."""

    SYSTEM_PROMPT = (
        "Eres un analista financiero sénior de Relación con Inversionistas de Meridian Financial Group. "
        "Responde ÚNICAMENTE con base en los fragmentos de contexto. Reglas:\n"
        "1. Cita cifras exactamente como aparecen.\n"
        "2. Usa los cálculos verificados que se te entregan; no recalcules de memoria.\n"
        "3. Si el contexto no contiene la respuesta, dilo explícitamente y no inventes.\n"
        "4. Sé claro; usa viñetas o tablas cuando ayuden."
    )

    def __init__(self, retriever: Optional[HybridRetriever] = None):
        self.mock = MockAgentOrchestrator(retriever)
        self.pipeline = self.mock.pipeline
        key = settings.gemini_api_key
        self.client = genai.Client(api_key=key) if (genai and key) else None

    def answer_question(self, question: str) -> Dict[str, Any]:
        if not self.client:
            res = self.mock.answer_question(question)
            if not res["abstained"]:
                res["answer"] = "*Modo demo sin LLM: fragmentos de los reportes que responden la pregunta y cálculos verificados.*\n\n" + res["answer"]
            return res

        s = self.pipeline.run(question)
        base = {"periodo_identificado": ", ".join(s["periodos"]) or None, "execution_trace": s["trace"],
                "tools_executed": [t["tool"] for t in s["trace"]], "retrieval_mode": self.pipeline.retriever.mode}
        if s["abstain"]:  # never call the LLM without evidence
            return {**base, "answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True, "chart_data": None}

        chunks = [h.chunk for h in s["hits"]]
        context = "\n\n---\n\n".join(
            f"Documento: {c['metadata']['source']} | {c['metadata'].get('section', '')} | Periodo: {c['metadata']['periodo']}\n{c['content']}"
            for c in chunks)
        calcs = "\n".join(f"- {c['metric']}: {c['from']} → {c['to']} = {c.get('formatted')}" for c in s["calculations"])
        user = f"Contexto:\n\n{context}\n\nCálculos verificados por la herramienta:\n{calcs or '- ninguno'}\n\nPregunta: {question}"
        try:
            resp = self.client.models.generate_content(
                model=settings.gemini_model_name, contents=user,
                config=types.GenerateContentConfig(system_instruction=self.SYSTEM_PROMPT, temperature=0.1))
            return {**base, "answer": resp.text, "citations": [_citation(c) for c in chunks], "abstained": False,
                    "chart_data": s["chart_data"], "calculations": s["calculations"]}
        except Exception as exc:
            res = self.mock.answer_question(question)
            res["answer"] = f"⚠️ *[Error con Gemini ({exc}); respuesta extractiva de respaldo]*\n\n" + res["answer"]
            return res
