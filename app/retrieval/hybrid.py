"""Hybrid retrieval: BM25 (lexical) + Chroma (dense embeddings), fused with Reciprocal Rank Fusion.

* BM25 always runs (rank-bm25, no model download needed).
* Dense retrieval runs when an embedding function is available: either the
  sentence-transformers model named in EMBEDDING_MODEL_NAME (default BAAI/bge-m3)
  or one injected by the caller (tests use a deterministic hashing embedder).
  If the model cannot be loaded, the retriever falls back to BM25-only and says so
  in `self.mode` and `self.dense_error` instead of failing silently.
* Results from both retrievers are merged with RRF: score = sum(1 / (k + rank)).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi

STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "en", "para", "por",
    "con", "sin", "fue", "fueron", "es", "son", "cual", "cuales", "que", "quien", "sobre", "como", "y",
    "o", "u", "e", "su", "sus", "se", "lo", "le", "les", "mas", "muy", "este", "esta", "estos", "estas",
    "ese", "esa", "cuanto", "cuanta", "cuantos", "cuantas", "contra", "entre", "desde", "hasta", "durante",
    "the", "of", "and", "in", "to", "what", "how", "much", "was", "were", "is", "for",
}
# Words that appear in every report: they never count as evidence for a specific question.
GENERIC = {
    "meridian", "grupo", "financiero", "financial", "group", "reporte", "reportes", "reportado", "reportados",
    "reporto", "resultados", "trimestre", "trimestral", "periodo", "ano", "anual", "mdp", "millones", "pesos",
    "compara", "comparar", "comparacion", "variacion", "porcentual", "yoy", "qoq", "cifra", "cifras",
}
PERIOD_RE = re.compile(r"^[1-4][tq]\d{2}$")
YEAR_RE = re.compile(r"^(19|20)\d{2}$")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> List[str]:
    text = strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*%?", text) if t not in STOPWORDS]


def specific_terms(query: str) -> List[str]:
    """Query terms that must be supported by the evidence (no stopwords, periods, years or generic words)."""
    out = []
    for t in tokenize(query):
        if t in GENERIC or PERIOD_RE.match(t) or YEAR_RE.match(t) or len(t) < 3:
            continue
        out.append(t)
    return out


def _matches(term: str, vocab: set) -> bool:
    if term in vocab:
        return True
    stem = term[:5] if len(term) >= 6 else None  # light stemming: crecio ~ crecimiento
    return bool(stem) and any(v.startswith(stem) for v in vocab)


def lexical_support(query: str, chunk_text: str) -> float:
    """Share of the query's specific terms found in the chunk (0.0 - 1.0)."""
    terms = specific_terms(query)
    if not terms:
        return 1.0
    vocab = set(tokenize(chunk_text))
    return sum(_matches(t, vocab) for t in terms) / len(terms)


@dataclass
class Hit:
    chunk: Dict[str, Any]
    score: float
    bm25_rank: Optional[int]
    dense_rank: Optional[int]


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Dict[str, Any]],
        embedding_function: Optional[Callable] = None,
        embedding_model_name: str = "",
        persist_dir: str = "",
        rrf_k: int = 60,
        candidate_pool: int = 8,
    ):
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.pool = candidate_pool
        self._bm25 = BM25Okapi([tokenize(c["content"]) for c in self.chunks]) if self.chunks else None

        self.mode = "bm25"
        self.dense_error: Optional[str] = None
        self._collection = None
        if self.chunks and (embedding_function is not None or embedding_model_name):
            try:
                self._collection = self._build_collection(embedding_function, embedding_model_name, persist_dir)
                self.mode = "hybrid"
            except Exception as exc:  # model not installed / offline: degrade loudly, not silently
                self.dense_error = f"{type(exc).__name__}: {exc}"

    # ---- dense index -------------------------------------------------------------
    def _build_collection(self, embedding_function, model_name: str, persist_dir: str):
        import chromadb

        if embedding_function is None:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

            embedding_function = SentenceTransformerEmbeddingFunction(model_name=model_name, normalize_embeddings=True)
        client = chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        name = "mfg_reports"
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name=name, embedding_function=embedding_function, metadata={"hnsw:space": "cosine"})
        col.add(
            ids=[c["id"] for c in self.chunks],
            documents=[c["content"] for c in self.chunks],
            metadatas=[{k: v for k, v in c["metadata"].items() if isinstance(v, (str, int, float, bool))} for c in self.chunks],
        )
        return col

    # ---- search --------------------------------------------------------------------
    def _allowed(self, chunk: Dict[str, Any], periodo: Optional[str]) -> bool:
        return not periodo or chunk["metadata"].get("periodo") == periodo.upper()

    def _bm25_ranking(self, query: str, periodo: Optional[str]) -> List[int]:
        if not self._bm25:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        return [i for i in order if scores[i] > 0 and self._allowed(self.chunks[i], periodo)][: self.pool]

    def _dense_ranking(self, query: str, periodo: Optional[str]) -> List[int]:
        if self._collection is None:
            return []
        where = {"periodo": periodo.upper()} if periodo else None
        n = min(self.pool, len(self.chunks))
        res = self._collection.query(query_texts=[query], n_results=n, where=where)
        id_to_idx = {c["id"]: i for i, c in enumerate(self.chunks)}
        return [id_to_idx[i] for i in res["ids"][0] if i in id_to_idx]

    def search_hits(self, query: str, periodo_filter: Optional[str] = None, top_k: int = 3) -> List[Hit]:
        bm25 = self._bm25_ranking(query, periodo_filter)
        dense = self._dense_ranking(query, periodo_filter)
        fused: Dict[int, float] = {}
        for ranking in (bm25, dense):
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        order = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        return [
            Hit(
                chunk=self.chunks[i],
                score=round(fused[i], 5),
                bm25_rank=bm25.index(i) + 1 if i in bm25 else None,
                dense_rank=dense.index(i) + 1 if i in dense else None,
            )
            for i in order
        ]

    def search(self, query: str, periodo_filter: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        return [h.chunk for h in self.search_hits(query, periodo_filter, top_k)]
