"""Hybrid retrieval over ONE contract: semantic (embeddings) + lexical (regex), fused with reciprocal rank fusion.

Each ContractIndex is built per contract, so findings from one contract can never leak into another
(equivalent to a per-contract_id namespace/collection in a vector DB).
"""
import hashlib
import re
from pathlib import Path

import numpy as np

from .config import EMBED_MODEL, KEYWORDS, QUERIES
from .extract import Chunk

CACHE_DIR = Path(".cache")


class TfidfEmbedder:
    """Offline fallback / test embedder (no API). Fitted on the contract's own chunks."""
    name = "tfidf"

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(texts)
        return self

    def _enc(self, texts):
        m = self.v.transform(texts)
        return m.toarray().astype("float32")

    def embed_docs(self, texts):
        return self._enc(texts)

    def embed_queries(self, texts):
        return self._enc(texts)


class GeminiEmbedder:
    name = "gemini"

    def __init__(self, api_key: str, model: str = EMBED_MODEL, dim: int = 768):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model, self.dim = model, dim

    def fit(self, texts):
        return self

    def _embed(self, texts, task):
        from google.genai import types
        out = []
        for i in range(0, len(texts), 64):
            r = self.client.models.embed_content(
                model=self.model, contents=texts[i:i + 64],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            out += [e.values for e in r.embeddings]
        a = np.array(out, dtype="float32")
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)   # truncated dims are not unit-norm

    def embed_docs(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_queries(self, texts):
        return self._embed(texts, "RETRIEVAL_QUERY")


def _lex_score(text: str, category: str) -> float:
    t = text.lower()
    return float(sum(len(re.findall(p, t)) for p in KEYWORDS[category]))


class ContractIndex:
    def __init__(self, chunks: list[Chunk], embedder, cache: bool = True):
        self.chunks, self.embedder = chunks, embedder
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        key = hashlib.sha256((embedder.name + getattr(embedder, "model", "") + "\x00".join(texts)).encode()).hexdigest()[:20]
        f = CACHE_DIR / f"emb_{key}.npy"
        if cache and embedder.name == "gemini" and f.exists():
            self.emb = np.load(f)
        else:
            self.emb = embedder.embed_docs(texts)
            if cache and embedder.name == "gemini":
                CACHE_DIR.mkdir(exist_ok=True)
                np.save(f, self.emb)

    def search(self, category: str, k: int = 6, neighbours: int = 1, rrf_k: int = 60):
        """Return (chunks_in_document_order, debug). Neighbour expansion recovers provisos/exceptions
        that sit in the next paragraph of the same clause."""
        q = self.embedder.embed_queries(QUERIES[category])
        # semantic: best similarity over the category's queries
        sem = (self.emb @ q.T).max(axis=1) if self.emb.shape[1] == q.shape[1] else np.zeros(len(self.chunks))
        lex = np.array([_lex_score(c.text, category) for c in self.chunks])
        score = np.zeros(len(self.chunks))
        for arr in (sem, lex):
            order = np.argsort(-arr, kind="stable")
            for rank, idx in enumerate(order):
                if arr[idx] > 0:                       # zero lexical/semantic signal adds nothing
                    score[idx] += 1.0 / (rrf_k + rank + 1)
        top = [int(i) for i in np.argsort(-score, kind="stable")[:k] if score[i] > 0]
        keep = set(top)
        for i in top:
            for d in range(1, neighbours + 1):
                keep.update(j for j in (i - d, i + d) if 0 <= j < len(self.chunks))
        ids = sorted(keep)
        return [self.chunks[i] for i in ids], {"top": top, "lex_hits": int((lex > 0).sum()), "ids": ids}
