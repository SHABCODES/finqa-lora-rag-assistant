"""Tests for the evaluation script's scoring and summary, without a server."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from evaluate_pipeline import evaluate, score_answer


def test_summary_counts(tmp_path):
    cases = [
        {"kind": "answerable", "question": "a", "reference": "$5 million"},
        {"kind": "unanswerable", "question": "b"},
        {"kind": "unanswerable", "question": "c"},
    ]

    def ask(question):
        if question == "c":
            raise TimeoutError("too slow")
        answer = "5 million" if question == "a" else "I cannot find this in the provided context."
        return {"answer": answer, "retries": 0, "tool_calls_made": []}

    summary = evaluate(cases, ask, tmp_path / "out.json")

    assert summary["answerable"]["correct"] == 1
    assert summary["unanswerable"] == {"total": 1, "abstained": 1}
    assert summary["errors"] == 1
    assert len(json.loads((tmp_path / "out.json").read_text())["records"]) == 3


def test_scorer_rejects_wrong_number():
    assert not score_answer("$9 million", "$5 million")
