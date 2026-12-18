from grounded_qa.generate import REFUSAL, Answerer, build_messages, is_refusal, parse_citations
from grounded_qa.ingest import chunk_documents, load_documents
from grounded_qa.retrieval import Retriever


def test_parse_citations_keeps_valid_unique_in_order():
    assert parse_citations("A [2]. B [1][2]. C [9].", n_passages=3) == [2, 1]


def test_is_refusal():
    assert is_refusal(REFUSAL)
    assert is_refusal("I don’t know based on the provided documents.")
    assert not is_refusal("You get 25 days [1].")


def test_prompt_numbers_passages(corpus_dir):
    hits = Retriever(chunk_documents(load_documents(corpus_dir))).search("annual leave", k=2)
    messages = build_messages("How much leave?", hits)
    assert "[1] (Leave Policy > Annual Leave)" in messages[1]["content"]
    assert REFUSAL in messages[0]["content"]


def test_answerer_with_fake_llm(corpus_dir, fake_llm):
    hits = Retriever(chunk_documents(load_documents(corpus_dir))).search("annual leave", k=2)
    llm = fake_llm("You get 25 days per year [1].")
    ans = Answerer("test-model", client=llm).answer("How much leave?", hits)
    assert ans.citations == [1] and not ans.refused
    assert llm.calls[0]["temperature"] == 0
    assert ans.usage == {"prompt_tokens": 100, "completion_tokens": 20}


def test_answerer_refuses_without_calling_llm_when_nothing_retrieved(fake_llm):
    llm = fake_llm("should not be used")
    ans = Answerer("m", client=llm).answer("anything", [])
    assert ans.refused and llm.calls == []
