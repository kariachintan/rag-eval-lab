"""Lexical retrievers implemented from scratch so the lab has no dependencies.

* BM25     - the standard probabilistic ranking function.
* TF-IDF   - cosine similarity over tf-idf vectors.

Dense (embedding) retrieval is deliberately absent from the default run: it
needs a model download or an API. The Retriever protocol is small enough that
adding one is a single class.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

from .chunking import Chunk

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on", "for", "it", "my", "i", "do", "you",
        "can", "how", "what", "does", "be", "by", "with", "at", "we", "your", "this", "that", "from", "not", "if", "as"}


def stem(t: str) -> str:
    """Very light stemming: plural -s only. Enough for desk/desks, not for return/returned."""
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]: ...


class BM25:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(c.indexed)) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: dict[str, int] = defaultdict(int)
        for t in self.tf:
            for term in t:
                df[term] += 1
        n = len(chunks)
        self.idf = {term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()}

    def search(self, query: str, k: int) -> list[Hit]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for term in q:
                if term in tf:
                    f = tf[term]
                    s += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scores.append(Hit(self.chunks[i], round(s, 4)))
        scores.sort(key=lambda h: (-h.score, h.chunk.id))
        return scores[:k]


class TfIdfCosine:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        tfs = [Counter(tokenize(c.indexed)) for c in chunks]
        df: dict[str, int] = defaultdict(int)
        for t in tfs:
            for term in t:
                df[term] += 1
        n = len(chunks)
        self.idf = {term: math.log((1 + n) / (1 + d)) + 1 for term, d in df.items()}
        self.vecs = [self._vec(t) for t in tfs]

    def _vec(self, tf: Counter) -> dict[str, float]:
        v = {t: (1 + math.log(f)) * self.idf.get(t, 0.0) for t, f in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, k: int) -> list[Hit]:
        qv = self._vec(Counter(tokenize(query)))
        hits = []
        for c, v in zip(self.chunks, self.vecs):
            s = sum(qv[t] * v[t] for t in qv if t in v)
            if s > 0:
                hits.append(Hit(c, round(s, 4)))
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:k]


RETRIEVERS = {"bm25": BM25, "tfidf": TfIdfCosine}
