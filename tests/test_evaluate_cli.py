import io
import json

from rag_eval.cli import EXIT_OK, EXIT_PROVIDER, main
from rag_eval.evaluate import evaluate_config, evaluate_matrix, sweep_threshold
from rag_eval.report import to_json, to_markdown


def test_evaluate_config_metrics_are_consistent(docs, questions):
    c = evaluate_config(docs, questions, "sentence-2", "bm25")
    assert c.n_chunks == 69 and len(c.results) == 40
    assert c.recall_at(1) <= c.recall_at(3) <= c.recall_at(5)
    assert 0 <= c.mrr <= 1 and c.grounded_rate == 1.0  # extractive answers are grounded by construction
    assert all(r.answer_correct is None for r in c.results if not r.answerable)


def test_paraphrased_questions_are_harder(docs, questions):
    c = evaluate_config(docs, questions, "whole-doc", "bm25")
    easy = [r for r in c.results if r.qid.startswith("q")]
    hard = [r for r in c.results if r.qid.startswith("h")]
    assert all(r.gold_rank == 1 for r in easy)
    assert any(r.gold_rank != 1 for r in hard)


def test_matrix_and_sweep(docs, questions):
    cfgs = evaluate_matrix(docs, questions, chunkings=["whole-doc"], retrievers=["bm25", "tfidf"])
    assert [(c.chunking, c.retriever) for c in cfgs] == [("whole-doc", "bm25"), ("whole-doc", "tfidf")]
    sw = sweep_threshold(docs, questions, thresholds=(0.2, 0.7))
    assert sw[0][1].false_abstain_rate < sw[1][1].false_abstain_rate
    assert sw[0][1].correct_abstain_rate <= sw[1][1].correct_abstain_rate


def test_reports(docs, questions):
    cfgs = evaluate_matrix(docs, questions, chunkings=["sentence-2"], retrievers=["bm25"])
    md = to_markdown(cfgs)
    assert "| sentence-2 | bm25 |" in md and "## Misses" in md and "synthetic" in md
    data = json.loads(to_json(cfgs))
    assert data["configs"][0]["recall@1"] == cfgs[0].recall_at(1)


def run(*argv):
    out = io.StringIO()
    return main(list(argv), out=out), out.getvalue()


def test_cli_list_run_ask_sweep(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_ANSWERER", "extractive")
    assert "bm25" in run("list")[1]
    code, text = run("run", "--chunking", "whole-doc", "--retriever", "bm25", "--report", str(tmp_path / "r.md"))
    assert code == EXIT_OK and "whole-doc" in text and (tmp_path / "r.md").exists()
    code, text = run("run", "--chunking", "whole-doc", "--retriever", "tfidf", "--json")
    assert json.loads(text)["configs"][0]["retriever"] == "tfidf"
    code, text = run("ask", "Do you ship internationally?")
    assert code == EXIT_OK and "internationally" in text and "grounded: True" in text
    code, text = run("ask", "qqq zzz")
    assert "nothing matched" in text and "don't know" in text
    code, text = run("sweep", "-k", "3")
    assert code == EXIT_OK and "threshold" in text


def test_cli_bad_answerer(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_ANSWERER", "oracle")
    assert run("run")[0] == EXIT_PROVIDER
