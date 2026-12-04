"""Critic fixes and the optional verifier."""

from unittest.mock import MagicMock, patch

import pytest

from agents import resources
from agents.graph import compile_graph, make_initial_state
from agents.scoring import groundedness_score

CONTEXT = "At the end of fiscal 2022 the net carrying amount was $2.4 million."


def test_question_numbers_do_not_cause_rejection():
    question = "What was the amount as of January 28, 2023?"
    answer = "As of January 28, 2023 the amount was $2.4 million."
    assert groundedness_score(answer, CONTEXT, question=question)
    assert not groundedness_score(answer.replace("2.4", "9.9"), CONTEXT, question=question)


def test_only_question_numbers_falls_back_to_word_overlap():
    assert not groundedness_score(
        "Acme flew rockets in 2022.", CONTEXT, question="How many rockets in 2022?",
    )


def test_punctuation_does_not_break_word_match():
    assert groundedness_score("Mentoring, programs.", "They run mentoring programs")


@pytest.mark.parametrize(("verdict", "abstains"), [("NO", True), ("YES", False)])
def test_verifier(monkeypatch, verdict, abstains):
    monkeypatch.setenv("FINQA_VERIFY", "1")
    doc = MagicMock()
    doc.page_content = CONTEXT
    doc.metadata = {}
    db = MagicMock()
    db.similarity_search.return_value = [doc]
    resources.register("vectordb", db)
    try:
        with patch(
            "agents.nodes.analyst._generate", side_effect=["$2.4 million", verdict],
        ):
            final = compile_graph().invoke(make_initial_state("What was the amount?"))
        assert final["abstained"] is abstains
        assert final["rejected_answers"] == (["$2.4 million"] if abstains else [])
    finally:
        resources.clear()
