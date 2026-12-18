import json
from pathlib import Path

from eval.retrieval import OFFLINE, evaluate, load_questions
from grounded_qa.ingest import load_documents, split_sections


def test_every_gold_reference_exists():
    """Guards the evaluation set: each gold section must be a real heading in the corpus."""
    docs = {d.doc_id: d for d in load_documents("data/corpus")}
    for q in load_questions():
        if q["type"] == "unanswerable":
            continue
        sections = [s for s, _ in split_sections(docs[q["gold_doc"]].text)]
        assert q["gold_section"] in sections, q["id"]


def test_question_ids_unique():
    lines = Path("data/eval/questions.jsonl").read_text().splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert len(ids) == len(set(ids))


def test_retrieval_eval_runs():
    result = evaluate(OFFLINE[-1], load_questions(), load_documents("data/corpus"))
    assert result["all"]["n"] == 43
    assert 0 < result["all"]["mrr"] <= 1
