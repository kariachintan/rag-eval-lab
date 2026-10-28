"""rag-eval run [--chunking X] [--retriever Y] [-k N] [--report FILE] [--json]
   rag-eval ask "question" [--chunking X] [--retriever Y] [-k N]
   rag-eval list"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .answer import ProviderError, answerer_from_env, grounding_check
from .chunking import STRATEGIES
from .corpus import DataError, load_corpus, load_questions
from .evaluate import evaluate_matrix, sweep_threshold
from .report import to_json, to_markdown
from .retrievers import RETRIEVERS

EXIT_OK, EXIT_USAGE, EXIT_DATA, EXIT_PROVIDER = 0, 2, 3, 4


def main(argv: list[str] | None = None, out=None) -> int:
    out = out or sys.stdout
    p = argparse.ArgumentParser(prog="rag-eval")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list chunking strategies and retrievers")

    def common(sp):
        sp.add_argument("--chunking", action="append", choices=list(STRATEGIES))
        sp.add_argument("--retriever", action="append", choices=list(RETRIEVERS))
        sp.add_argument("-k", type=int, default=5)

    r = sub.add_parser("run", help="evaluate the chunking x retriever matrix")
    common(r)
    r.add_argument("--report", help="write a markdown report")
    r.add_argument("--json", action="store_true")
    sw = sub.add_parser("sweep", help="sweep the extractive abstention threshold")
    common(sw)
    a = sub.add_parser("ask", help="ask one question and show retrieval + answer")
    common(a)
    a.add_argument("question")
    args = p.parse_args(argv)

    if args.command == "list":
        print("chunking:  " + ", ".join(STRATEGIES), file=out)
        print("retriever: " + ", ".join(RETRIEVERS), file=out)
        return EXIT_OK

    try:
        docs, questions = load_corpus(), load_questions()
    except DataError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_DATA
    try:
        answerer = answerer_from_env()
    except ProviderError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_PROVIDER

    if args.command == "ask":
        chunking = (args.chunking or ["sentence-2"])[0]
        retriever = (args.retriever or ["bm25"])[0]
        chunks = STRATEGIES[chunking](docs)
        index = RETRIEVERS[retriever](chunks)
        hits = index.search(args.question, args.k)
        print(f"[{chunking} + {retriever}, k={args.k}, answerer={answerer.name}]", file=out)
        if not hits:
            print("retrieved: nothing matched", file=out)
        for h in hits:
            print(f"  {h.score:>7}  {h.chunk.id:<10} {h.chunk.indexed[:90]}", file=out)
        try:
            ans = answerer.answer(args.question, hits)
        except ProviderError as exc:
            print(f"error: {exc}", file=out)
            return EXIT_PROVIDER
        ok, problems = grounding_check(ans, hits)
        print(f"answer: {ans.text}", file=out)
        print(f"source: {ans.source or '-'}  confidence: {ans.confidence}  grounded: {ok}{'' if ok else ' ' + str(problems)}", file=out)
        return EXIT_OK

    if args.command == "sweep":
        chunking = (args.chunking or ["sentence-2"])[0]
        retriever = (args.retriever or ["bm25"])[0]
        print(f"[{chunking} + {retriever}, k={args.k}, extractive answerer]", file=out)
        print(f"{'threshold':>9} {'acc':>5} {'false-abstain':>13} {'correct-abstain':>15}", file=out)
        for t, c in sweep_threshold(docs, questions, chunking, retriever, args.k):
            print(f"{t:>9} {c.answer_accuracy:>5} {c.false_abstain_rate:>13} {c.correct_abstain_rate:>15}", file=out)
        return EXIT_OK

    try:
        cfgs = evaluate_matrix(docs, questions, answerer, args.k, args.chunking, args.retriever)
    except ProviderError as exc:
        print(f"error: {exc}", file=out)
        return EXIT_PROVIDER
    if args.json:
        print(to_json(cfgs), file=out)
    else:
        print(f"{'chunking':<14} {'retriever':<9} {'chunks':>6} {'R@1':>5} {'R@3':>5} {'MRR':>6} {'acc':>5} {'f-abst':>6} {'c-abst':>6} {'grnd':>5}", file=out)
        for c in cfgs:
            print(f"{c.chunking:<14} {c.retriever:<9} {c.n_chunks:>6} {c.recall_at(1):>5} {c.recall_at(3):>5} {c.mrr:>6} "
                  f"{c.answer_accuracy:>5} {c.false_abstain_rate:>6} {c.correct_abstain_rate:>6} {c.grounded_rate:>5}", file=out)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(to_markdown(cfgs), encoding="utf-8")
        print(f"report written to {args.report}", file=out)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
