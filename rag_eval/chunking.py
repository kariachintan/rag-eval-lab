"""Chunking strategies. Each returns Chunk objects that remember their source doc."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .corpus import Document

SENT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str        # body text only: what an answer may quote
    title: str = ""  # doc title: indexed for retrieval, never quoted as an answer

    @property
    def indexed(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


def whole_document(docs: list[Document]) -> list[Chunk]:
    """One chunk per document. Baseline: nothing can be split wrongly, but
    retrieval scores get diluted by everything else in the doc."""
    return [Chunk(f"{d.id}#0", d.id, d.text, d.title) for d in docs]


def fixed_window(size: int = 40, overlap: int = 10) -> Callable[[list[Document]], list[Chunk]]:
    """Fixed word windows with overlap. Common default in RAG frameworks; can cut
    a sentence (and its number) in half."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    def run(docs: list[Document]) -> list[Chunk]:
        out = []
        for d in docs:
            words = d.text.split()
            step = size - overlap
            for n, start in enumerate(range(0, max(1, len(words) - overlap), step)):
                piece = " ".join(words[start:start + size])
                if piece:
                    out.append(Chunk(f"{d.id}#{n}", d.id, piece, d.title))
        return out

    return run


def sentence_window(sentences: int = 2) -> Callable[[list[Document]], list[Chunk]]:
    """Sliding window of N sentences. Respects sentence boundaries so a fact and
    its number stay together; more chunks than fixed windows."""

    def run(docs: list[Document]) -> list[Chunk]:
        out = []
        for d in docs:
            sents = [s for s in SENT_RE.split(d.text) if s.strip()]
            for n in range(len(sents)):
                piece = " ".join(sents[n:n + sentences])
                out.append(Chunk(f"{d.id}#{n}", d.id, piece, d.title))
        return out

    return run


STRATEGIES: dict[str, Callable[[list[Document]], list[Chunk]]] = {
    "whole-doc": whole_document,
    "fixed-40w-10o": fixed_window(40, 10),
    "sentence-2": sentence_window(2),
}
