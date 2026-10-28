# rag-eval-lab

![CI](https://github.com/kariachintan/rag-eval-lab/actions/workflows/ci.yml/badge.svg)

A small, offline harness for measuring the design choices that decide whether a retrieval-augmented assistant is trustworthy: how you chunk, how you retrieve, when the system should say "I don't know", and whether the answer is actually grounded in what was retrieved. Runs the whole matrix in about a second with no API key.

> The knowledge base is a synthetic help center for a fictional retailer: every policy, number and product is invented. This is a portfolio project built from public knowledge; it is not an employer project and contains no employer corpus, prompts, or architecture.

## Who it is for and what problem it solves

**Audience:** engineers building or reviewing RAG features, and the leads who have to decide whether one is good enough to ship.

**Problem:** RAG demos look great on the questions the author tried. What ships is judged on paraphrased questions, questions the corpus cannot answer, and the one time the assistant invents a number. Those need measuring, not vibes. Most teams also lack a cheap way to see how chunking and retrieval choices interact before paying for embeddings and a model.

**MVP scope (complete):**
- Synthetic corpus (20 docs) and 40 questions: 25 that reuse corpus wording, 10 paraphrased with different vocabulary, 5 unanswerable
- Three chunking strategies: whole document, fixed 40-word window with overlap, 2-sentence sliding window
- Two retrievers implemented from scratch: BM25 and TF-IDF cosine
- An extractive answerer with an abstention threshold (offline default) and an optional Claude answerer instructed to abstain
- Metrics: document-level recall@k and MRR, answer accuracy, false-abstain and correct-abstain rates, grounding rate (numbers and cited source must appear in retrieved text)
- `run` (the matrix), `sweep` (abstention threshold tradeoff), `ask` (inspect one question), markdown + JSON reports, CI

## Stack and why

- **Python 3.10+, standard library only.** BM25 and TF-IDF are ~60 lines each; writing them keeps the lab dependency-free and makes the ranking inspectable. Dense retrieval is intentionally not in the default run because it requires a model download or an API; the `Retriever` protocol is one method, so adding one is a single class.
- **pytest + GitHub Actions** (3.10, 3.12), CI runs the full matrix and uploads the report.
- **`anthropic` as an optional extra** for the generative answerer. Its output goes through the same grounding check as everything else.

## Quick start (no credentials needed)

```bash
pip install -e ".[dev]"
rag-eval list
rag-eval run --report reports/latest.md
rag-eval sweep
rag-eval ask "Can I pay with a check?"
make test
```

### Optional: generative answerer

```bash
cp .env.example .env     # git-ignored
pip install -e ".[llm]"
export RAG_EVAL_ANSWERER=anthropic ANTHROPIC_API_KEY=... RAG_EVAL_MODEL=<model id>
rag-eval run --report reports/anthropic.md
```

## Walkthrough (actual output)

```
$ rag-eval run
chunking       retriever chunks   R@1   R@3    MRR   acc f-abst c-abst  grnd
whole-doc      bm25          20 0.857 0.914  0.886 0.486  0.257    0.8   1.0
whole-doc      tfidf         20 0.857 0.914  0.886 0.486  0.257    0.8   1.0
fixed-40w-10o  bm25          38 0.857 0.914  0.886   0.4  0.257    0.8   1.0
fixed-40w-10o  tfidf         38 0.829 0.914  0.871 0.371  0.257    0.8   1.0
sentence-2     bm25          69 0.857 0.914  0.881 0.514  0.257    0.8   1.0
sentence-2     tfidf         69 0.857 0.886  0.871 0.514  0.257    0.8   1.0
```

```
$ rag-eval sweep
threshold   acc false-abstain correct-abstain
      0.2 0.629         0.029             0.4
      0.3 0.629         0.143             0.6
      0.4 0.514         0.257             0.8
      0.5 0.486         0.343             1.0
      0.7 0.229         0.714             1.0
```

```
$ rag-eval ask "Can I pay with a check?"
[sentence-2 + bm25, k=5, answerer=extractive]
   3.8  kb-08#1  Desk control box reset. Error E02 indicates a disconnected motor cable; check both leg...
   ...
answer: Error E02 indicates a disconnected motor cable; check both leg cables.
source: kb-08#1  confidence: 0.5  grounded: True
```

## What the results say

- **Retrieval is fine on easy questions and worse on paraphrases.** All 25 corpus-wording questions rank the gold doc first; the 10 paraphrased ones are what pull R@1 to 0.86. "Can I pay with a check?" retrieves "check both leg cables" because lexical retrievers match tokens, not meaning. This is the gap dense retrieval exists to close, and the harness now shows exactly where.
- **Chunking matters less than expected for retrieval here and more for answering.** Fixed windows cut sentences and drop answer accuracy (0.40 vs 0.51); sentence windows keep a fact and its number together.
- **The extractive answerer is the weak link,** at ~0.5 accuracy even when the right document is rank 1. A term-overlap sentence picker is a baseline, not a product; this is the point where a generative answerer earns its cost. The harness is built so that swap is one env var and the grounding check still applies.
- **Abstention is a dial, not a feature.** Threshold 0.2 answers almost everything, including 60% of unanswerables; 0.5 abstains on every unanswerable but also on a third of answerable questions. The sweep makes the tradeoff explicit so the choice is deliberate.
- **Grounding is 1.0 for the extractive answerer by construction.** The metric exists for the generative path, where it is the thing that catches an invented number.

## Architecture

```mermaid
flowchart LR
    C[corpus.py<br/>docs + questions] --> CH[chunking.py<br/>whole / fixed / sentence]
    CH --> R[retrievers.py<br/>BM25, TF-IDF]
    R --> A{answer.py}
    A -->|default| E[ExtractiveAnswerer<br/>overlap + abstain threshold]
    A -->|opt-in| L[AnthropicAnswerer<br/>answer or ABSTAIN]
    E & L --> G[grounding_check]
    G --> EV[evaluate.py<br/>recall@k, MRR, accuracy, abstain rates]
    EV --> RP[report.py / cli.py]
```

## Design tradeoffs

- **Document-level recall, not chunk-level.** Chunks of one doc are deduped before ranking, so a strategy that produces many chunks is not rewarded for flooding the top-k.
- **Titles are indexed but never quoted.** An early version let the answerer return "Standing desk warranty." as the answer because the title had high term overlap and few words. Chunks now carry the title separately: retrievers see it, the answerer does not.
- **Light stemming only (plural `-s`).** Enough to fix desk/desks; deliberately not a full stemmer, so the lab stays explainable and the paraphrase gap stays visible.
- **The gold answer is a substring, not an exact match.** Lenient enough to reward correct sentences, strict enough that quoting the wrong sentence fails.
- **No dense retriever in the default matrix.** Keeping the default run free and offline was worth more than a complete comparison; the protocol makes adding one cheap.

## Limitations

- Twenty documents and forty questions is a toy. The numbers show mechanisms, not benchmark-grade performance.
- Lexical retrievers only by default; no embeddings, no reranker, no hybrid.
- The grounding check verifies numbers and the cited source, not every factual claim in prose.
- The generative answerer was tested against a fake client, not a live API, in this repository's verification run.
- English only.

## Verification

Run on Python 3.12.3, 2026-10-28:

```
$ python -m pytest --cov=rag_eval --cov-report=term-missing
25 passed in 1.09s
TOTAL  450 stmts  20 miss  96% coverage
```

chunking, evaluate, retrievers at 100%; uncovered lines are the real-SDK construction path and interactive CLI branches. Tests include a check that the paraphrased questions are harder than the easy ones, that the answerer never returns a title, that the grounding check catches an invented number and a non-retrieved source, and a fake model client for both the answer and ABSTAIN paths. The full matrix output is in [`reports/latest.md`](reports/latest.md).

## License

MIT
