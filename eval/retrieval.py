"""Retrieval evaluation: does the right section come back, and how high?

A retrieved chunk is relevant when it comes from the gold document AND the gold section.
Metrics over the answerable questions:
  hit@k  share of questions with a relevant chunk in the top k
  MRR    mean of 1/rank of the first relevant chunk (0 if not in the top 10)
Broken down by question type: 'lexical' questions reuse the documents' wording, 'paraphrase'
questions say the same thing in other words ("time off when a parent dies" vs "bereavement").

    python -m eval.retrieval                       # offline BM25 ablations
    python -m eval.retrieval --dense               # + dense and hybrid (fastembed, local)
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from grounded_qa.ingest import chunk_documents, load_documents
from grounded_qa.retrieval import Retriever

QUESTIONS = Path("data/eval/questions.jsonl")


@dataclass(frozen=True)
class Config:
    name: str
    mode: str = "bm25"
    chunk_words: int = 120
    overlap: int = 20
    headers: bool = True
    strategy: str = "sections"


OFFLINE = [
    Config("BM25, fixed 120-word windows", strategy="fixed", headers=False),
    Config(
        "BM25, fixed 40-word windows", chunk_words=40, overlap=8, strategy="fixed", headers=False
    ),
    Config("BM25, section chunks", headers=False),
    Config("BM25, section chunks + contextual headers"),
]
DENSE = [
    Config("Dense (bge-small), section chunks + headers", mode="dense"),
    Config("Hybrid BM25 + dense (RRF)", mode="hybrid"),
]


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(config: Config, questions: list[dict], docs, embedder=None) -> dict:
    chunks = chunk_documents(docs, config.chunk_words, config.overlap, config.strategy)
    retriever = Retriever(chunks, config.mode, embedder, config.headers)
    rows = []
    for q in questions:
        if q["type"] == "unanswerable":
            continue
        hits = retriever.search(q["question"], k=10)
        rank = next(
            (
                h.rank
                for h in hits
                if h.chunk.doc_id == q["gold_doc"]
                and q["gold_section"] in h.chunk.section.split(" | ")
            ),
            None,
        )
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "rank": rank,
                "words_at_3": sum(len(h.chunk.text.split()) for h in hits[:3]),
            }
        )

    def summarize(subset):
        n = len(subset)
        return {
            "n": n,
            "hit@1": sum(r["rank"] == 1 for r in subset) / n,
            "hit@3": sum(r["rank"] is not None and r["rank"] <= 3 for r in subset) / n,
            "hit@5": sum(r["rank"] is not None and r["rank"] <= 5 for r in subset) / n,
            "mrr": sum(1 / r["rank"] for r in subset if r["rank"]) / n,
            "words_at_3": sum(r["words_at_3"] for r in subset) / n,
        }

    return {
        "config": config.name,
        "chunks": len(chunks),
        "all": summarize(rows),
        "lexical": summarize([r for r in rows if r["type"] == "lexical"]),
        "paraphrase": summarize([r for r in rows if r["type"] == "paraphrase"]),
        "misses_at_5": [r["id"] for r in rows if r["rank"] is None or r["rank"] > 5],
    }


def to_markdown(results: list[dict]) -> str:
    lines = [
        "| Retriever | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@3 lexical | Hit@3 paraphrase "
        "| Context words @3 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["all"]
        lines.append(
            f"| {r['config']} | {r['chunks']} | {a['hit@1']:.0%} | {a['hit@3']:.0%} | "
            f"{a['hit@5']:.0%} | {a['mrr']:.2f} | {r['lexical']['hit@3']:.0%} | "
            f"{r['paraphrase']['hit@3']:.0%} | {a['words_at_3']:.0f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true", help="also run dense and hybrid")
    parser.add_argument("--embeddings", default="fastembed", choices=["fastembed", "openai"])
    parser.add_argument("--out", default="eval/results/retrieval.json")
    args = parser.parse_args()

    docs = load_documents("data/corpus")
    questions = load_questions()
    configs, embedder = list(OFFLINE), None
    if args.dense:
        from grounded_qa.config import get_settings
        from grounded_qa.retrieval import build_embedder

        settings = get_settings().model_copy(update={"embeddings": args.embeddings})
        embedder = build_embedder(settings)
        configs += DENSE

    results = [evaluate(c, questions, docs, embedder) for c in configs]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    n = results[0]["all"]["n"]
    print(
        f"{n} answerable questions "
        f"({results[0]['lexical']['n']} lexical, {results[0]['paraphrase']['n']} paraphrased)\n"
    )
    print(to_markdown(results))


if __name__ == "__main__":
    main()
