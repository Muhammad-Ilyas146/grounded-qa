"""Retrieval: BM25 (keyword), dense embeddings (meaning) and a hybrid of both.

BM25 is exact about words: "mileage rate" finds the Mileage section instantly, but
"How much time off when a parent dies?" never says "bereavement". Embeddings match meaning but
can blur specific terms like "Class 7" or "PI 965". Hybrid search runs both and merges the two
rankings with Reciprocal Rank Fusion, which needs no score calibration between them.
"""

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from grounded_qa.ingest import Chunk

# ----------------------------------------------------------------------------------------
# Tokenization for BM25
# ----------------------------------------------------------------------------------------

STOPWORDS = set(
    """
a an and are as at be been but by can could do does for from had has have how i if in into is it
its may me my no not of on or our should so than that the their them then there these they this
to up us was we were what when where which who why will with would you your am did get got any
""".split()
)


def _stem(word: str) -> str:
    """Tiny suffix stripper: enough to make 'days'/'day', 'batteries'/'battery' and
    'reported'/'report' match."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths, strict=True)):
            s = 0.0
            for term in q:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[term] * tf * (self.k1 + 1) / norm
            out[i] = s
        return out


# ----------------------------------------------------------------------------------------
# Dense embeddings
# ----------------------------------------------------------------------------------------


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local CPU embeddings via fastembed (ONNX). Free, no API key; downloads the model once."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.name = f"fastembed:{model}"
        self.model = TextEmbedding(model_name=model)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self.model.query_embed([text]))), dtype=np.float32)


class OpenAIEmbedder:
    """Any OpenAI-compatible embeddings endpoint (OpenAI, Gemini's OpenAI endpoint, Ollama...)."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 64):
            resp = self.client.embeddings.create(model=self.model, input=texts[start : start + 64])
            vectors += [d.embedding for d in resp.data]
        return np.array(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class DenseIndex:
    """Cosine-similarity search over normalized vectors. Embeddings are cached on disk, keyed by
    model name and chunk text, so restarting the API does not re-embed an unchanged corpus."""

    def __init__(self, texts: list[str], embedder: Embedder, cache_dir: str | None = None):
        self.embedder = embedder
        key = hashlib.sha256((embedder.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()
        cache = Path(cache_dir) / f"emb-{key[:16]}.npy" if cache_dir else None
        if cache and cache.exists():
            self.matrix = np.load(cache)
        else:
            self.matrix = _normalize(embedder.embed_documents(texts))
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.matrix)

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ _normalize(self.embedder.embed_query(query))


# ----------------------------------------------------------------------------------------
# Fusion and the retriever
# ----------------------------------------------------------------------------------------


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)). Rank-based, so BM25 scores and
    cosine similarities never need to be put on the same scale."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        mode: str = "bm25",
        embedder: Embedder | None = None,
        contextual_headers: bool = True,
        cache_dir: str | None = None,
    ):
        if mode in ("dense", "hybrid") and embedder is None:
            raise ValueError(f"Retriever mode '{mode}' needs an embedder")
        self.chunks, self.mode = chunks, mode
        texts = [c.index_text(contextual_headers) for c in chunks]
        self.bm25 = BM25(texts) if mode in ("bm25", "hybrid") else None
        self.dense = DenseIndex(texts, embedder, cache_dir) if mode in ("dense", "hybrid") else None

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        if self.mode == "hybrid":
            depth = min(len(self.chunks), max(20, k))
            rankings = [
                list(np.argsort(-index.scores(query))[:depth]) for index in (self.bm25, self.dense)
            ]
            fused = reciprocal_rank_fusion(rankings)
            ordered = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        else:
            scores = (self.bm25 or self.dense).scores(query)
            top = np.argsort(-scores)[:k]
            ordered = [(int(i), float(scores[i])) for i in top]
        return [Hit(self.chunks[i], score, rank) for rank, (i, score) in enumerate(ordered, 1)]


def build_embedder(settings) -> Embedder:
    if settings.embeddings == "openai":
        return OpenAIEmbedder(settings.embedding_model, settings.llm_base_url, settings.llm_api_key)
    return FastEmbedEmbedder(settings.embedding_model)
