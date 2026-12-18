# grounded-qa

[![CI](https://github.com/Muhammad-Ilyas146/grounded-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Muhammad-Ilyas146/grounded-qa/actions/workflows/ci.yml)

Question answering over a company's documents that **cites its sources and says "I don't know"**
instead of guessing, plus an evaluation that measures each retrieval choice rather than assuming
it helps.

```
GET /search?q=How long do I have to report a damaged parcel?&k=2

[
  {"n": 1, "chunk_id": "shipment-claims#reporting-damage-0",
   "document": "Damaged and Lost Shipment Claims", "section": "Reporting Damage",
   "text": "Customers must report visible damage within 7 days of delivery. ...", "score": 7.0021},
  {"n": 2, "chunk_id": "it-security#phishing-0",
   "document": "IT Security Policy", "section": "Phishing", "text": "...", "score": 4.1645}
]
```

`POST /ask` sends the retrieved passages to an LLM and returns `answer`, `refused`, the
`citations` it used (with their source text) and every `retrieved` passage.

The documents are a fictional freight company's handbook ("Lumen Freight": 12 documents covering
HR policy, IT security, shipping claims, pricing). Questions an employee or customer would
actually ask, with a clear right answer in one section.

## What's in it

- **Ingestion**: Markdown, text and PDF. Chunks follow section headings and never mix two
  sections; long sections are split into overlapping word windows.
- **Contextual headers**: each chunk is indexed as `Document > Section` + text, so a question
  can match words that only appear in the heading.
- **Three retrievers**: BM25 (implemented here, ~40 lines), dense embeddings (local
  `bge-small-en-v1.5` via fastembed, or any OpenAI-compatible embeddings endpoint), and
  **hybrid** search that merges both with Reciprocal Rank Fusion. Embeddings are cached on disk.
- **Grounded answers**: the model only sees numbered passages, must cite them as `[n]`, and must
  reply with a fixed refusal sentence when they don't contain the answer. Citations are parsed
  and returned with the source text so a UI can show them.
- **Any LLM**: OpenAI, Gemini, Groq, or a local Ollama model, through the OpenAI-compatible API.
- **FastAPI service**: `/search` (retrieval only, needs no LLM), `/ask`, `/documents` (upload
  and re-index), `/health`.
- **Evaluation**: 49 hand-written questions with gold document and section, and two harnesses:
  retrieval metrics (offline) and end-to-end answer quality with an LLM judge (98% accurate,
  all unanswerable questions refused).
- 34 tests (fake LLM and fake embedder, no network), Docker, GitHub Actions CI that also reruns
  the retrieval evaluation.

## Evaluation

### The question set

[`data/eval/questions.jsonl`](data/eval/questions.jsonl) has 49 questions, each tagged:

| Type | Count | Example |
|---|---|---|
| lexical | 17 | "What is the mileage reimbursement rate?" (uses the document's own words) |
| paraphrase | 26 | "How much time off do I get when a parent dies?" (answer is under *Bereavement Leave*) |
| unanswerable | 6 | "Who is the CEO of Lumen Freight?" (not in any document; the right answer is a refusal) |

Paraphrased questions are the majority on purpose: real users don't know what the policy
section is called. A test checks that every gold reference points at a real heading.

### Retrieval

A retrieved chunk counts as relevant when it comes from the gold document and gold section.
Hit@k is the share of the 43 answerable questions with a relevant chunk in the top k; MRR is the
mean of 1/rank. "Context words @3" is how much text the top 3 chunks put in front of the LLM.

Reproduce with `python -m eval.retrieval` (BM25 rows, offline) and
`python -m eval.retrieval --dense` (all rows; downloads a ~130 MB model). CI runs the full
evaluation on every push and prints the table in the run summary.

| Retriever | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | Hit@3 lexical | Hit@3 paraphrase | Context words @3 |
|---|---|---|---|---|---|---|---|---|
| BM25, fixed 120-word windows | 24 | 79% | 91% | 93% | 0.85 | 100% | 85% | 311 |
| BM25, fixed 40-word windows | 63 | 79% | 84% | 86% | 0.83 | 100% | 73% | 118 |
| BM25, section chunks | 63 | 74% | 86% | 86% | 0.80 | 100% | 77% | 96 |
| BM25, section chunks + contextual headers | 63 | 81% | 86% | 86% | 0.84 | 100% | 77% | 96 |
| **Dense (bge-small), section chunks + headers** | 63 | **86%** | **98%** | **100%** | **0.92** | 100% | **96%** | 101 |
| Hybrid BM25 + dense (RRF) | 63 | 81% | 91% | 91% | 0.86 | 100% | 85% | 97 |

**What the table shows**

- **Dense retrieval wins on this set.** It finds the right section in the top 3 for 42 of 43
  questions and in the top 5 for all of them, and closes the paraphrase gap (96% vs 77% for
  BM25) without losing any lexical questions.
- **Hybrid search did not help here, it hurt.** It is the usual default advice, but with
  equal-weight RRF, BM25's wrong guesses on paraphrased questions pull the right dense result
  down the fused list (Hit@3 91% vs 98% for dense alone). Hybrid earns its place when questions
  contain exact identifiers (part numbers, error codes, names) that embeddings blur; this question
  set has few of those. The takeaway is to measure on your own questions rather than assume.

**Within the BM25 rows**

- **Keyword search is perfect on lexical questions and weak on paraphrases.** Every lexical
  question is found in the top 3; about a quarter of paraphrased ones are not. The misses are
  exactly the vocabulary-gap cases: "my parcel arrived broken" vs *Required Evidence*, "my
  uninsured 20 kg box is destroyed" vs *Liability Limits*. Dense retrieval closes that gap.
- **Big chunks look better but aren't a fair win.** 120-word windows score the highest Hit@3,
  but each one spans about three sections, so a "hit" is easier and the model gets 3x more text
  to read (311 words vs 96). At equal chunk size (40-word windows vs section chunks, both 63
  chunks), section chunks with contextual headers match or beat fixed windows on every metric
  while sending less text.
- **Contextual headers move Hit@1 from 74% to 81%** at no cost: the heading words ("Probation",
  "Lost or Stolen Devices") become searchable.

### Answers

End to end on all 49 questions: dense retrieval, top 5 passages, `gemini-3.5-flash-lite` answering,
and the same model as judge. Run in CI with the
[Answer evaluation](.github/workflows/answer-eval.yml) workflow.

| Model | Accuracy | Grounded | Cited the gold section | Unanswerable refused | Wrongly refused | p50 / p95 latency | Tokens / question |
|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 98% (42/43) | 100% | 98% (42/43) | 100% (6/6) | 0% | 881 / 2380 ms | 441 |

- **accuracy**: the judge compares the answer with the reference answer (key numbers, limits, conditions)
- **grounded**: every claim is supported by the passages given to the model
- **cited the gold section**: at least one `[n]` citation points at the right section
- **refusals**: the 6 unanswerable questions should get "I don't know based on the provided
  documents"; answerable ones should not

**The two misses, both worth knowing about:**

- *q13, "Can unused vacation days be moved to next year?"* The model found and cited the right
  section and said 5 days carry over, but dropped the condition that they must be used by
  31 March. Marked wrong, correctly: in a policy answer, a dropped condition is the error that
  costs people.
- *q16, "How much time off do I get when a parent dies?"* The answer was right but had no
  citation at all. The judge still called it "grounded", which shows a limit of LLM judges:
  the citation check in code caught what the judge let through.

**Caveats.** 49 questions is a small sample (one question is about 2 points). The answering model
also grades itself; a stronger judge (`JUDGE_MODEL`) is the fairer setup. Latency was measured from
a GitHub runner on the free tier.

Reproduce with any OpenAI-compatible model:

```bash
LLM_API_KEY=... LLM_MODEL=gpt-4o-mini python -m eval.answers --retriever dense
```

Progress is saved after every question, so a run stopped by rate limits continues where it left
off when started again.

## Run it

```bash
cp .env.example .env          # add an LLM key for /ask; /search works without one
docker compose up --build
open http://localhost:8000/docs
```

Or locally:

```bash
pip install -e ".[dev,local-embeddings]"
uvicorn grounded_qa.api:app --reload
curl "localhost:8000/search?q=mileage%20rate&k=3"
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How long do I have to report a damaged parcel?"}'
```

To use your own documents, point `DOCS_DIR` at a folder of `.md`, `.txt` or `.pdf` files, or
upload them with `POST /documents`.

| Setting | Default | |
|---|---|---|
| `RETRIEVER` | `bm25` | `bm25` (no model download), `dense` (best on the evaluation) or `hybrid` |
| `TOP_K` | `5` | passages given to the LLM |
| `EMBEDDINGS` | `fastembed` | `fastembed` (local) or `openai` (any compatible endpoint) |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | OpenAI, `gpt-4o-mini` | see `.env.example` for Gemini, Groq, Ollama |
| `CONTEXTUAL_HEADERS` | `true` | |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `120` / `20` | only matters for sections longer than this |

## Layout

```
src/grounded_qa/
  ingest.py      load documents, split by section, chunk
  retrieval.py   BM25, dense index + embedding cache, RRF hybrid
  generate.py    prompt, citations, refusal detection
  api.py         FastAPI app
  config.py      settings from environment
eval/
  retrieval.py   hit@k / MRR ablations
  answers.py     LLM-judge evaluation
data/corpus/     the 12 example documents
data/eval/       the 49 evaluation questions
tests/           34 tests, no network needed
```

## Limitations

- The corpus is small (12 documents, 63 chunks) and written for this project. The numbers show
  how the design choices compare on it; they are not a benchmark for other document sets.
- BM25 and the vector index are rebuilt in memory on startup and on every upload. That's fine for
  thousands of chunks; beyond that the index belongs in a vector database.
- Hybrid fusion uses equal weights. A weighted RRF, or a cross-encoder reranker over the
  merged candidates, is the obvious next experiment given the result above.
- One retrieval pass per question. Questions that need facts from two separate sections are the
  next thing to add, with query decomposition.
