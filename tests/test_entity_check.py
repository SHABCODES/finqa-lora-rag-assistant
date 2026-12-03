"""Company check and the trailing-period fix."""

from unittest.mock import MagicMock, patch

from agents import resources
from agents.entity_check import unknown_name
from agents.graph import compile_graph, make_initial_state
from agents.scoring import groundedness_score

DOCS = ["AbbVie declared dividends of $10,647 million. A relief valve was replaced."]


def test_flags_company_absent_from_index():
    assert unknown_name("What dividend did Valve Corporation declare in 2023?", DOCS) == "Valve"


def test_allows_indexed_company_and_unnamed_questions():
    assert unknown_name("What dividends did AbbVie declare?", DOCS) is None
    assert unknown_name("What was the net income in 2023?", DOCS) is None


def test_unknown_company_is_refused_without_generating():
    doc = MagicMock()
    doc.page_content = DOCS[0]
    doc.metadata = {}
    db = MagicMock()
    db.similarity_search.return_value = [doc]
    db.get.return_value = {"documents": DOCS}
    resources.register("vectordb", db)
    try:
        with patch("agents.nodes.analyst._generate") as generate:
            final = compile_graph().invoke(
                make_initial_state("What dividend did Valve Corporation declare?"),
            )
        assert final["abstained"]
        generate.assert_not_called()
    finally:
        resources.clear()


def test_sentence_ending_period_is_not_part_of_a_number():
    assert groundedness_score("The year was 2025.", "Effective in fiscal 2025, the rule applies.")
    assert not groundedness_score("It was 2025.", "Effective in fiscal 2024.")
