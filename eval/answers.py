"""End-to-end answer evaluation with an LLM judge.

For every question: retrieve, answer, then measure
  correct         the answer matches the reference answer (LLM judge)
  grounded        every claim is supported by the passages it cites (LLM judge)
  cited_gold      at least one citation points at a chunk from the gold section
  refusal         unanswerable questions are refused; answerable ones are not
plus latency (p50 / p95) and token usage.

    LLM_API_KEY=... LLM_MODEL=... python -m eval.answers
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from openai import RateLimitError

from eval.retrieval import load_questions
from grounded_qa.config import get_settings
from grounded_qa.generate import Answerer, format_passages
from grounded_qa.ingest import chunk_documents, load_documents
from grounded_qa.retrieval import Retriever, build_embedder

JUDGE_PROMPT = """You grade an answer produced by a question-answering system.

Question: {question}
Reference answer: {reference}
Passages the system was given:
{passages}

System answer:
{answer}

Return ONE JSON object:
{{"correct": true|false, "grounded": true|false, "reason": "<one sentence>"}}
- correct: the system answer gives the same key facts as the reference (numbers, limits, who/what).
  Extra correct detail is fine. Missing or wrong key facts is not.
- grounded: every factual claim in the system answer is supported by the passages it cites.
"""


def judge(client, model: str, question: str, reference: str, hits, answer: str) -> dict:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=question,
                    reference=reference,
                    passages=format_passages(hits),
                    answer=answer,
                ),
            }
        ],
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        return {"correct": False, "grounded": False, "reason": "judge returned invalid JSON"}


def evaluate_one(
    answerer: Answerer, retriever: Retriever, q: dict, judge_model: str, k: int, delay: float
) -> dict:
    hits = retriever.search(q["question"], k)
    ans = answerer.answer(q["question"], hits)
    row = {
        "id": q["id"],
        "type": q["type"],
        "answer": ans.text,
        "refused": ans.refused,
        "latency_ms": ans.latency_ms,
        "usage": ans.usage,
    }
    if q["type"] == "unanswerable":
        row["ok"] = ans.refused
        return row
    cited = [hits[n - 1].chunk for n in ans.citations]
    row["cited_gold"] = any(
        c.doc_id == q["gold_doc"] and c.section == q["gold_section"] for c in cited
    )
    if ans.refused:
        row.update(correct=False, grounded=True, reason="refused an answerable question")
    else:
        if delay:
            time.sleep(delay)
        row.update(
            judge(answerer.client, judge_model, q["question"], q["reference"], hits, ans.text)
        )
    return row


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    latencies = sorted(r["latency_ms"] for r in rows)
    tokens = [sum(v or 0 for v in r["usage"].values()) for r in rows]
    return {
        "answer_accuracy": sum(r["correct"] for r in answerable) / len(answerable),
        "grounded": sum(r["grounded"] for r in answerable) / len(answerable),
        "cited_gold_section": sum(r["cited_gold"] for r in answerable) / len(answerable),
        "wrongly_refused": sum(r["refused"] for r in answerable) / len(answerable),
        "unanswerable_refused": sum(r["ok"] for r in unanswerable) / max(1, len(unanswerable)),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": latencies[int(0.95 * (len(latencies) - 1))],
        "avg_tokens_per_question": statistics.mean(tokens),
    }


def run(
    answerer: Answerer,
    retriever: Retriever,
    questions: list[dict],
    judge_model: str,
    k: int = 5,
    delay: float = 0.0,
    checkpoint: Path | None = None,
) -> dict | None:
    """Evaluate every question. Progress is saved to `checkpoint` after each question, so a run
    stopped by rate limits resumes where it left off. Returns None if it had to stop early."""
    done: dict[str, dict] = {}
    if checkpoint and checkpoint.exists():
        done = {r["id"]: r for r in json.loads(checkpoint.read_text())}
        print(f"Resuming: {len(done)}/{len(questions)} questions already evaluated", flush=True)

    calls = 0
    for i, q in enumerate(questions, 1):
        if q["id"] in done:
            continue
        if calls and delay:
            time.sleep(delay)  # stay under free-tier rate limits
        print(f"[{i}/{len(questions)}] {q['id']}", flush=True)
        try:
            done[q["id"]] = evaluate_one(answerer, retriever, q, judge_model, k, delay)
        except RateLimitError:
            print(
                f"Rate limit reached after {len(done)}/{len(questions)} questions. "
                "Progress saved; run again to continue.",
                flush=True,
            )
            return None
        finally:
            if checkpoint:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text(json.dumps(list(done.values()), indent=2))
        calls += 1

    rows = [done[q["id"]] for q in questions]
    return {**summarize(rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", default=None, choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--out", default="eval/results/answers.json")
    parser.add_argument("--checkpoint", default=".cache/answers-progress.json")
    parser.add_argument(
        "--delay", type=float, default=0.0, help="seconds between API calls (rate limits)"
    )
    args = parser.parse_args()

    s = get_settings()
    if not s.llm_configured:
        raise SystemExit("Set LLM_API_KEY (and LLM_BASE_URL / LLM_MODEL for non-OpenAI providers).")
    mode = args.retriever or s.retriever
    chunks = chunk_documents(load_documents(s.docs_dir), s.chunk_words, s.chunk_overlap)
    embedder = build_embedder(s) if mode != "bm25" else None
    retriever = Retriever(chunks, mode, embedder, s.contextual_headers, s.cache_dir)
    answerer = Answerer(s.llm_model, base_url=s.llm_base_url, api_key=s.llm_api_key, max_retries=5)
    result = run(
        answerer,
        retriever,
        load_questions(),
        s.judge_model or s.llm_model,
        s.top_k,
        args.delay,
        Path(args.checkpoint),
    )
    if result is None:
        raise SystemExit(2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(
        f"| Model | Retriever | Accuracy | Grounded | Cited gold section | Unanswerable refused "
        f"| Wrongly refused | p50 latency |\n|---|---|---|---|---|---|---|---|\n"
        f"| {s.llm_model} | {mode} | {result['answer_accuracy']:.0%} | {result['grounded']:.0%} "
        f"| {result['cited_gold_section']:.0%} | {result['unanswerable_refused']:.0%} "
        f"| {result['wrongly_refused']:.0%} | {result['latency_p50_ms']:.0f} ms |"
    )


if __name__ == "__main__":
    main()
