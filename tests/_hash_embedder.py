"""Deterministic, dependency-free embedding function for tests (no model download).

Hashes accent-stripped tokens into a fixed-size bag-of-words vector. It is NOT a semantic
model; it only lets the tests exercise the real Chroma + RRF code path offline.
"""
import hashlib
import math

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from app.retrieval.hybrid import tokenize


class HashEmbedder(EmbeddingFunction[Documents]):
    DIM = 256

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for doc in input:
            v = [0.0] * self.DIM
            for t in tokenize(doc):
                v[int(hashlib.md5(t.encode()).hexdigest(), 16) % self.DIM] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out

    @staticmethod
    def name() -> str:
        return "test-hash-embedder"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedder()
