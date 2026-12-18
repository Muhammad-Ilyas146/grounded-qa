import pytest

from grounded_qa.ingest import chunk_documents, load_documents
from grounded_qa.retrieval import BM25, Retriever, reciprocal_rank_fusion, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("What are the batteries reported?") == ["battery", "report"]
    assert tokenize("days") == tokenize("day")
    assert tokenize("glass") == ["glass"]  # 'ss' is not a plural


def test_bm25_prefers_rarer_matching_term():
    index = BM25(["leave leave policy", "policy wipe laptop", "policy"])
    scores = index.scores("laptop policy")
    assert scores.argmax() == 1


def test_bm25_no_match_scores_zero():
    assert BM25(["alpha beta"]).scores("gamma").tolist() == [0.0]


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 3]])
    assert fused[1] == fused[2] > fused[3]


@pytest.fixture
def chunks(corpus_dir):
    return chunk_documents(load_documents(corpus_dir))


def test_bm25_retriever_finds_section(chunks):
    hits = Retriever(chunks).search("how many days of annual leave", k=2)
    assert hits[0].chunk.section == "Annual Leave"
    assert [h.rank for h in hits] == [1, 2]


def test_contextual_header_lets_heading_words_match(chunks):
    # "stolen" only appears in the heading, never in the chunk body.
    with_headers = Retriever(chunks, contextual_headers=True).search("stolen", k=1)
    without = Retriever(chunks, contextual_headers=False).search("stolen", k=1)
    assert with_headers[0].chunk.section == "Lost or Stolen Devices"
    assert with_headers[0].score > 0 and without[0].score == 0


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_dense_and_hybrid(chunks, embedder, mode):
    hits = Retriever(chunks, mode, embedder).search("report a lost laptop", k=3)
    assert hits[0].chunk.section == "Lost or Stolen Devices"


def test_dense_requires_embedder(chunks):
    with pytest.raises(ValueError):
        Retriever(chunks, "dense")


def test_embedding_cache(chunks, embedder, tmp_path):
    Retriever(chunks, "dense", embedder, cache_dir=str(tmp_path))
    assert len(list(tmp_path.glob("emb-*.npy"))) == 1
    embedder.embed_documents = None  # a second build must not re-embed
    Retriever(chunks, "dense", embedder, cache_dir=str(tmp_path))


def test_empty_index():
    assert Retriever([]).search("anything") == []
