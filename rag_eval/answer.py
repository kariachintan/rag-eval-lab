"""Answerers: turn retrieved chunks into an answer, or abstain.

* ExtractiveAnswerer (default, offline) - returns the retrieved sentence that
  best overlaps the question, with its source chunk id. Abstains when the
  best overlap is weak. Grounded by construction.
* AnthropicAnswerer (optional) - asks Claude to answer from the chunks only and
  to say ABSTAIN if they do not contain the answer. Its output is checked by
  `grounding_check` like any other text.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from .chunking import SENT_RE
from .retrievers import Hit, tokenize

ABSTAIN = "I don't know based on the knowledge base."
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Answer:
    text: str
    abstained: bool
    source: str | None         # chunk id
    confidence: float           # 0-1, meaning depends on answerer


class Answerer(Protocol):
    name: str

    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


@dataclass
class ExtractiveAnswerer:
    """`threshold` = minimum fraction of question terms found in the chosen sentence."""

    threshold: float = 0.4
    name: str = "extractive"

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        q = set(tokenize(question))
        if not hits or not q:
            return Answer(ABSTAIN, True, None, 0.0)
        best, best_score, best_src = "", 0.0, None
        for h in hits:
            for sent in SENT_RE.split(h.chunk.text):
                s = set(tokenize(sent))
                if not s:
                    continue
                overlap = len(q & s) / len(q)
                if overlap > best_score:
                    best, best_score, best_src = sent.strip(), overlap, h.chunk.id
        if best_score < self.threshold:
            return Answer(ABSTAIN, True, best_src, round(best_score, 2))
        return Answer(best, False, best_src, round(best_score, 2))


class ProviderError(RuntimeError):
    pass


SYSTEM = (
    "Answer the question using ONLY the provided passages. Quote numbers exactly as written. "
    "If the passages do not contain the answer, reply with exactly: ABSTAIN. "
    "Reply with the answer sentence only, followed by the passage id in square brackets."
)


class AnthropicAnswerer:
    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None, client=None):
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model or os.environ.get("RAG_EVAL_MODEL")
        if client is not None:
            self._client = client
            return
        if not api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")
        if not self.model:
            raise ProviderError("RAG_EVAL_MODEL is not set")
        try:
            import anthropic  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("install the optional extra: pip install -e '.[llm]'") from exc
        self._client = anthropic.Anthropic(api_key=api_key)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(ABSTAIN, True, None, 0.0)
        passages = "\n\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)
        try:
            resp = self._client.messages.create(model=self.model, max_tokens=200, system=SYSTEM,
                                                messages=[{"role": "user", "content": f"PASSAGES:\n{passages}\n\nQUESTION: {question}"}])
        except Exception as exc:
            raise ProviderError(f"model call failed: {exc}") from exc
        text = "".join(getattr(b, "text", "") for b in resp.content).strip()
        if not text or text.upper().startswith("ABSTAIN"):
            return Answer(ABSTAIN, True, None, 0.0)
        m = re.search(r"\[([^\]]+)\]\s*$", text)
        src = m.group(1) if m else None
        return Answer(re.sub(r"\s*\[[^\]]+\]\s*$", "", text), False, src, 1.0 if src else 0.5)


def grounding_check(answer: Answer, hits: list[Hit]) -> tuple[bool, list[str]]:
    """Every number in a non-abstained answer must appear in the retrieved text,
    and the cited source must be one of the retrieved chunks."""
    if answer.abstained:
        return True, []
    context = " ".join(h.chunk.text for h in hits)
    ctx_nums = set(NUM_RE.findall(context))
    problems = [n for n in NUM_RE.findall(answer.text) if n not in ctx_nums]
    if answer.source and answer.source not in {h.chunk.id for h in hits}:
        problems.append(f"source {answer.source} not retrieved")
    return not problems, problems


def answerer_from_env() -> Answerer:
    kind = os.environ.get("RAG_EVAL_ANSWERER", "extractive").lower()
    if kind == "extractive":
        return ExtractiveAnswerer()
    if kind == "anthropic":
        return AnthropicAnswerer()
    raise ProviderError(f"unknown answerer {kind!r} (use 'extractive' or 'anthropic')")
