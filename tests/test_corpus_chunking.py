import json

import pytest

from rag_eval.chunking import STRATEGIES, fixed_window, sentence_window, whole_document
from rag_eval.corpus import DataError, load_corpus, load_questions


def test_corpus_and_questions_load(docs, questions):
    assert len(docs) == 20 and len(questions) == 40
    assert sum(1 for q in questions if not q.answerable) == 5
    gold = {q.gold_doc for q in questions if q.answerable}
    assert gold <= {d.id for d in docs}


@pytest.mark.parametrize("text, msg", [("{bad", "invalid JSON"), ('{"nope": []}', "expected"), ('{"documents": [{"id": "x"}]}', "missing key"),
                                       ('{"documents": [{"id":"a","title":"t","text":"x"},{"id":"a","title":"t","text":"y"}]}', "duplicate")])
def test_corpus_errors(tmp_path, text, msg):
    f = tmp_path / "c.json"
    f.write_text(text)
    with pytest.raises(DataError, match=msg):
        load_corpus(f)


def test_missing_file(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_questions(tmp_path / "q.json")


def test_whole_document(docs):
    chunks = whole_document(docs)
    assert len(chunks) == len(docs)
    assert chunks[0].title and chunks[0].title not in chunks[0].text
    assert chunks[0].indexed.startswith(chunks[0].title)


def test_fixed_window_overlap(docs):
    chunks = fixed_window(10, 3)(docs[:1])
    words = docs[0].text.split()
    assert chunks[0].text == " ".join(words[:10])
    assert chunks[1].text.split()[:3] == words[7:10]
    with pytest.raises(ValueError):
        fixed_window(5, 5)


def test_sentence_window_keeps_sentences_whole(docs):
    for c in sentence_window(2)(docs):
        assert c.text.endswith(".")
        assert c.doc_id in c.id


def test_every_strategy_covers_every_doc(docs):
    for name, fn in STRATEGIES.items():
        assert {c.doc_id for c in fn(docs)} == {d.id for d in docs}, name
