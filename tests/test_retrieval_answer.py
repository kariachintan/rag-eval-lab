from rag_eval.answer import ABSTAIN, Answer, AnthropicAnswerer, ExtractiveAnswerer, ProviderError, grounding_check
from rag_eval.chunking import Chunk, whole_document
from rag_eval.retrievers import BM25, TfIdfCosine, Hit, stem, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The desks are 2 desks") == ["desk", "2", "desk"]
    assert stem("class") == "class" and stem("bus") == "bus" and stem("cars") == "car"


def test_bm25_and_tfidf_rank_gold_doc_first(docs):
    chunks = whole_document(docs)
    for R in (BM25, TfIdfCosine):
        hits = R(chunks).search("How long is the password reset link valid?", 3)
        assert hits[0].chunk.doc_id == "kb-04", R.name
        assert hits == sorted(hits, key=lambda h: -h.score)


def test_retrievers_handle_no_match_and_empty_query(docs):
    idx = BM25(whole_document(docs))
    assert idx.search("zzzz qqqq", 5) == []
    assert idx.search("the a of", 5) == []
    assert BM25([]).search("desk", 3) == []


def test_extractive_quotes_best_sentence(docs):
    chunks = whole_document(docs)
    hits = BM25(chunks).search("How much does express shipping cost?", 3)
    ans = ExtractiveAnswerer().answer("How much does express shipping cost?", hits)
    assert not ans.abstained and "12 dollars" in ans.text and ans.source == "kb-02#0"


def test_extractive_never_quotes_title(docs):
    chunks = whole_document(docs)
    hits = BM25(chunks).search("standing desk warranty", 3)
    ans = ExtractiveAnswerer(threshold=0.0).answer("standing desk warranty", hits)
    assert ans.text != "Standing desk warranty."


def test_extractive_abstains_without_hits_or_below_threshold():
    assert ExtractiveAnswerer().answer("anything", []).abstained
    c = Chunk("x#0", "x", "Cats sleep a lot.", "Cats")
    ans = ExtractiveAnswerer(threshold=0.9).answer("Do dogs bark loudly at night?", [Hit(c, 1.0)])
    assert ans.abstained and ans.text == ABSTAIN


def test_grounding_check_catches_invented_numbers():
    c = Chunk("x#0", "x", "Shipping costs 12 dollars.", "")
    ok, problems = grounding_check(Answer("It costs 15 dollars.", False, "x#0", 1.0), [Hit(c, 1.0)])
    assert not ok and problems == ["15"]
    ok, problems = grounding_check(Answer("It costs 12 dollars.", False, "y#9", 1.0), [Hit(c, 1.0)])
    assert not ok and "not retrieved" in problems[0]
    assert grounding_check(Answer(ABSTAIN, True, None, 0.0), [])[0]


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        outer = self

        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                if isinstance(outer.reply, Exception):
                    raise outer.reply

                class B:
                    text = outer.reply

                class R:
                    content = [B()]

                return R()

        self.messages = messages


def test_anthropic_answerer_parses_and_abstains():
    c = Chunk("kb-02#0", "kb-02", "Express shipping costs 12 dollars.", "Shipping")
    a = AnthropicAnswerer(client=FakeClient("Express shipping costs 12 dollars. [kb-02#0]"), model="fake")
    ans = a.answer("cost?", [Hit(c, 1.0)])
    assert not ans.abstained and ans.source == "kb-02#0" and "[" not in ans.text
    assert AnthropicAnswerer(client=FakeClient("ABSTAIN"), model="fake").answer("q", [Hit(c, 1.0)]).abstained
    assert AnthropicAnswerer(client=FakeClient("x"), model="fake").answer("q", []).abstained


def test_anthropic_answerer_errors(monkeypatch):
    c = Chunk("kb-02#0", "kb-02", "t", "")
    import pytest

    with pytest.raises(ProviderError, match="failed"):
        AnthropicAnswerer(client=FakeClient(RuntimeError("boom")), model="fake").answer("q", [Hit(c, 1.0)])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        AnthropicAnswerer()
