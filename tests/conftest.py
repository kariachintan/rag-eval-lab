import pytest

from rag_eval.corpus import load_corpus, load_questions


@pytest.fixture(scope="session")
def docs():
    return load_corpus()


@pytest.fixture(scope="session")
def questions():
    return load_questions()
