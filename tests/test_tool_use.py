"""Tests for the Analyst's tool calls, with the model and vector store mocked."""

from unittest.mock import MagicMock, patch

import pytest

from agents import resources
from agents.graph import compile_graph, make_initial_state
from agents.tool_use import ARITHMETIC_PATTERN, extract_expression, round_result

CONTEXT = "Revenue was $58,048 million in 2023 and $50,582 million in 2022."


def _doc(text):
    doc = MagicMock()
    doc.page_content = text
    doc.metadata = {}
    return doc


@pytest.fixture
def vectordb():
    db = MagicMock()
    db.similarity_search.return_value = [_doc(CONTEXT)]
    resources.register("vectordb", db)
    yield db
    resources.clear()


def _run(question, outputs, role="analyst"):
    with patch("agents.nodes.analyst._generate", side_effect=outputs) as generate:
        final = compile_graph().invoke(make_initial_state(question, role=role))
    return final, generate


@pytest.mark.parametrize("question", [
    "What is the difference between 2023 and 2022 revenue?",
    "How much did revenue increase?",
    "What was the percentage change in revenue?",
])
def test_detects_arithmetic_questions(question):
    assert ARITHMETIC_PATTERN.search(question)


def test_ignores_lookup_questions():
    assert not ARITHMETIC_PATTERN.search("What was the total net cash used in 2023?")


def test_accepts_expression_built_from_context():
    assert extract_expression("$58,048 - $50,582 = 7,466", CONTEXT) == "58,048 - 50,582"


@pytest.mark.parametrize("output", [
    "NONE", "", "99999 - 50582", "2023 - 2022", "58048", "58048 - 58048",
    "58048 million - 50 billion", "__import__('os')",
])
def test_rejects_unusable_expressions(output):
    assert extract_expression(output, CONTEXT) is None


def test_rounds_result():
    assert round_result("14.759994") == "14.76"
    assert round_result("7466") == "7466"


def test_calculator_runs_and_computed_figure_passes_critic(vectordb):
    final, _ = _run(
        "What is the difference in revenue?",
        ["58,048 - 50,582", "The difference is $7,466 million."],
    )
    assert final["tool_calls_made"] == ["calculator"]
    assert final["tool_results"] == ["calculator: 58,048 - 50,582 = 7466"]
    assert final["grounded"] and not final["abstained"]


def test_invented_numbers_are_not_calculated(vectordb):
    final, _ = _run(
        "What is the difference in revenue?",
        ["900 - 100", "Revenue was $58,048 million."],
    )
    assert final["tool_calls_made"] == []


def test_cross_check_runs_on_retry(vectordb):
    vectordb.similarity_search.side_effect = [
        [_doc(CONTEXT)], [_doc("Operating income was $9,100 million.")],
    ]
    final, generate = _run(
        "What was operating income?",
        ["It was $1 million.", "Operating income was $9,100 million."],
    )
    assert final["tool_calls_made"] == ["cross_check"]
    assert "9,100" in generate.call_args_list[1].args[0]
    assert final["grounded"] and not final["abstained"]


def test_rejected_claim_does_not_count_as_evidence(vectordb):
    final, _ = _run("What was revenue?", ["It was $1 million.", "It was $1 million."])
    assert final["abstained"]


def test_public_role_cannot_cross_check(vectordb):
    final, _ = _run(
        "What was revenue?", ["It was $1 million.", "It was $1 million."], role="public",
    )
    assert final["tool_calls_made"] == []
    assert vectordb.similarity_search.call_count == 1
