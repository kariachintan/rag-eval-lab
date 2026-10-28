"""Markdown and JSON reports."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

from .evaluate import ConfigResult


def summary_rows(cfgs: list[ConfigResult]) -> list[dict]:
    return [{
        "chunking": c.chunking, "retriever": c.retriever, "answerer": c.answerer, "chunks": c.n_chunks,
        "recall@1": c.recall_at(1), "recall@3": c.recall_at(3), "recall@5": c.recall_at(5), "mrr": c.mrr,
        "answer_acc": c.answer_accuracy, "false_abstain": c.false_abstain_rate,
        "correct_abstain": c.correct_abstain_rate, "grounded": c.grounded_rate,
    } for c in cfgs]


def to_markdown(cfgs: list[ConfigResult]) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = summary_rows(cfgs)
    n_q = len(cfgs[0].results) if cfgs else 0
    n_u = sum(1 for r in cfgs[0].results if not r.answerable) if cfgs else 0
    lines = [
        "# RAG evaluation report", "",
        f"Generated {now}, Python {platform.python_version()}. {n_q} questions ({n_u} unanswerable), k={cfgs[0].k if cfgs else '-'}. "
        f"Answerer: `{cfgs[0].answerer if cfgs else '-'}`" + (" (offline extractive, not a model)" if cfgs and cfgs[0].answerer == "extractive" else ""),
        "",
        "| chunking | retriever | chunks | R@1 | R@3 | R@5 | MRR | answer acc | false abstain | correct abstain | grounded |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['chunking']} | {r['retriever']} | {r['chunks']} | {r['recall@1']} | {r['recall@3']} | {r['recall@5']} | {r['mrr']} | "
                     f"{r['answer_acc']} | {r['false_abstain']} | {r['correct_abstain']} | {r['grounded']} |")
    lines += ["", "Metric notes: recall and MRR are document-level (chunks deduped to their source doc). "
              "answer acc = gold answer span found in the answer. false abstain = answerable questions where the answerer said it did not know. "
              "correct abstain = unanswerable questions where it did. grounded = answers whose numbers and cited source all appear in retrieved text."]
    best = max(cfgs, key=lambda c: (c.answer_accuracy, c.correct_abstain_rate, c.mrr)) if cfgs else None
    if best:
        lines += ["", f"## Misses for the best configuration ({best.chunking} + {best.retriever})", "",
                  "| q | question | gold rank | answered | note |", "|---|---|---|---|---|"]
        for r in best.results:
            miss = (r.answerable and not r.answer_correct) or (not r.answerable and not r.answer.abstained) or not r.grounded
            if miss:
                note = "wrong/partial answer" if r.answerable and not r.answer.abstained else "abstained on answerable" if r.answerable else "answered an unanswerable"
                if not r.grounded:
                    note += f"; ungrounded: {r.grounding_problems}"
                lines.append(f"| {r.qid} | {r.question} | {r.gold_rank or '-'} | {'no' if r.answer.abstained else r.answer.text[:70].replace('|', '/')} | {note} |")
        if lines[-1].startswith("|---"):
            lines.append("| - | no misses | | | |")
    lines += ["", "---", "", "All documents, questions and numbers are synthetic. Results describe this harness only."]
    return "\n".join(lines) + "\n"


def to_json(cfgs: list[ConfigResult]) -> str:
    return json.dumps({"configs": summary_rows(cfgs), "details": [
        {"chunking": c.chunking, "retriever": c.retriever, "questions": [
            {"id": r.qid, "answerable": r.answerable, "gold_rank": r.gold_rank, "abstained": r.answer.abstained,
             "answer": r.answer.text, "source": r.answer.source, "correct": r.answer_correct, "grounded": r.grounded}
            for r in c.results]} for c in cfgs]}, indent=2)
