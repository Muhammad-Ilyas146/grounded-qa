"""Answer questions from retrieved passages, with numbered citations and an explicit refusal.

Two rules carry most of the weight:
1. Every claim is cited with [n], pointing at a numbered passage, so a reader (or an evaluator)
   can check it.
2. If the passages don't contain the answer, the model must say exactly REFUSAL instead of
   falling back on general knowledge. In a company knowledge base, a confident guess about a
   policy is worse than "I don't know".
"""

import re
import time
from dataclasses import dataclass, field

from grounded_qa.retrieval import Hit

REFUSAL = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions for employees and customers of a company, using ONLY the
numbered passages provided.

Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After every sentence that uses a passage, cite it like [1] or [2][3].
- Be concise: answer in 1-3 sentences, including the specific numbers, limits or deadlines.
- If the passages do not contain the answer, reply with exactly this sentence and nothing else:
  {REFUSAL}
"""


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.chunk.doc_title} > {h.chunk.section})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}",
        },
    ]


def parse_citations(text: str, n_passages: int) -> list[int]:
    """Citation numbers that point at real passages, in order of first appearance."""
    seen: list[int] = []
    for m in re.findall(r"\[(\d+)\]", text):
        n = int(m)
        if 1 <= n <= n_passages and n not in seen:
            seen.append(n)
    return seen


def is_refusal(text: str) -> bool:
    return "don't know based on the provided documents" in text.lower().replace("’", "'")


@dataclass
class Answer:
    text: str
    refused: bool
    citations: list[int]
    latency_ms: int
    usage: dict = field(default_factory=dict)


class Answerer:
    def __init__(
        self,
        model: str,
        client=None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_retries: int = 2,
    ):
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url, api_key=api_key or "not-needed", max_retries=max_retries
            )
        self.client, self.model = client, model

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(REFUSAL, True, [], 0)
        started = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=build_messages(question, hits),
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        return Answer(
            text=text,
            refused=is_refusal(text),
            citations=parse_citations(text, len(hits)),
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            },
        )
