"""Run the matrix of chunking x retriever and score each configuration."""
from __future__ import annotations

from dataclasses import dataclass, field

from .answer import Answer, Answerer, ExtractiveAnswerer, grounding_check
from .chunking import STRATEGIES, Chunk
from .corpus import Document, Question
from .retrievers import RETRIEVERS, Hit


@dataclass
class QuestionResult:
    qid: str
    question: str
    answerable: bool
    retrieved_docs: list[str]
    gold_rank: int | None          # 1-based rank of gold doc, None if not retrieved
    answer: Answer
    answer_correct: bool | None    # None for unanswerables
    grounded: bool
    grounding_problems: list[str]


@dataclass
class ConfigResult:
    chunking: str
    retriever: str
    answerer: str
    k: int
    n_chunks: int
    results: list[QuestionResult] = field(default_factory=list)

    # ---- retrieval metrics (document level) -----------------------------
    def _answerable(self):
        return [r for r in self.results if r.answerable]

    def recall_at(self, k: int) -> float:
        rs = self._answerable()
        return round(sum(1 for r in rs if r.gold_rank is not None and r.gold_rank <= k) / len(rs), 3) if rs else 0.0

    @property
    def mrr(self) -> float:
        rs = self._answerable()
        return round(sum(1 / r.gold_rank for r in rs if r.gold_rank) / len(rs), 3) if rs else 0.0

    # ---- answer metrics ----------------------------------------------------
    @property
    def answer_accuracy(self) -> float:
        rs = self._answerable()
        return round(sum(1 for r in rs if r.answer_correct) / len(rs), 3) if rs else 0.0

    @property
    def false_abstain_rate(self) -> float:
        rs = self._answerable()
        return round(sum(1 for r in rs if r.answer.abstained) / len(rs), 3) if rs else 0.0

    @property
    def correct_abstain_rate(self) -> float:
        us = [r for r in self.results if not r.answerable]
        return round(sum(1 for r in us if r.answer.abstained) / len(us), 3) if us else 0.0

    @property
    def grounded_rate(self) -> float:
        answered = [r for r in self.results if not r.answer.abstained]
        return round(sum(1 for r in answered if r.grounded) / len(answered), 3) if answered else 1.0


def dedupe_docs(hits: list[Hit]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.append(h.chunk.doc_id)
    return seen


def evaluate_config(docs: list[Document], questions: list[Question], chunking: str, retriever: str,
                    answerer: Answerer | None = None, k: int = 5) -> ConfigResult:
    chunks: list[Chunk] = STRATEGIES[chunking](docs)
    index = RETRIEVERS[retriever](chunks)
    answerer = answerer or ExtractiveAnswerer()
    cfg = ConfigResult(chunking, retriever, answerer.name, k, len(chunks))
    for q in questions:
        hits = index.search(q.question, k)
        doc_order = dedupe_docs(hits)
        rank = doc_order.index(q.gold_doc) + 1 if q.gold_doc in doc_order else None
        ans = answerer.answer(q.question, hits)
        ok, problems = grounding_check(ans, hits)
        correct = None
        if q.answerable:
            correct = (not ans.abstained) and q.gold_answer.lower() in ans.text.lower()
        cfg.results.append(QuestionResult(q.id, q.question, q.answerable, doc_order, rank, ans, correct, ok, problems))
    return cfg


def evaluate_matrix(docs, questions, answerer: Answerer | None = None, k: int = 5,
                    chunkings: list[str] | None = None, retrievers: list[str] | None = None) -> list[ConfigResult]:
    out = []
    for c in chunkings or STRATEGIES:
        for r in retrievers or RETRIEVERS:
            out.append(evaluate_config(docs, questions, c, r, answerer, k))
    return out


def sweep_threshold(docs, questions, chunking: str = "sentence-2", retriever: str = "bm25", k: int = 5,
                    thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)) -> list[tuple[float, ConfigResult]]:
    """How the extractive abstention threshold trades false abstains against correct abstains."""
    return [(t, evaluate_config(docs, questions, chunking, retriever, ExtractiveAnswerer(threshold=t), k)) for t in thresholds]
