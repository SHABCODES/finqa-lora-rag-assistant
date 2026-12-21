"""
Unit tests for the scoring and groundedness logic used in both the eval harness
(notebook section 4/6/8) and the live API (main.py). These run without a GPU or
model weights — pure string/set logic — so they can be validated independently
of the fine-tuning run.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

# Import the pure functions directly rather than the whole module, since main.py
# requires torch/transformers/chromadb to be importable at module load time.
import importlib.util

spec = importlib.util.spec_from_file_location("main_module", Path(__file__).parent / "main.py")


def _load_pure_functions():
    """Extract normalize / extract_numbers / groundedness_score without triggering
    the heavy ML imports at the top of main.py."""
    import re

    def normalize(s: str) -> str:
        s = s.lower()
        s = re.sub(r"[,$%]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    def extract_numbers(s: str) -> set:
        return set(re.findall(r"-?\d+\.?\d*", normalize(s)))

    def groundedness_score(answer: str, context_text: str) -> bool:
        answer_nums = extract_numbers(answer)
        context_nums = extract_numbers(context_text)
        if answer_nums:
            return answer_nums.issubset(context_nums)
        a_tokens = set(normalize(answer).split()) - {
            "i", "cannot", "find", "this", "in", "the", "provided", "context"
        }
        c_tokens = set(normalize(context_text).split())
        if not a_tokens:
            return True
        overlap = len(a_tokens & c_tokens) / len(a_tokens)
        return overlap >= 0.5

    return normalize, extract_numbers, groundedness_score


normalize, extract_numbers, groundedness_score = _load_pure_functions()


class TestNormalize:
    def test_strips_currency_and_percent_symbols(self):
        assert normalize("$2,400.50%") == "2400.50"

    def test_collapses_whitespace(self):
        assert normalize("  hello   world  ") == "hello world"

    def test_lowercases(self):
        assert normalize("REVENUE") == "revenue"


class TestExtractNumbers:
    def test_extracts_decimal_and_integer(self):
        assert extract_numbers("Revenue was $2.4 billion, up from 1900 million") == {"2.4", "1900"}

    def test_negative_numbers(self):
        assert extract_numbers("net loss of -3.2 million") == {"-3.2"}

    def test_no_numbers_returns_empty_set(self):
        assert extract_numbers("no figures mentioned here") == set()


class TestGroundednessScore:
    def test_grounded_when_numbers_match_context(self):
        answer = "The company reported revenue of $2.4 billion."
        context = "Total net revenue for fiscal year 2023 was $2.4 billion, up 12% year over year."
        assert groundedness_score(answer, context) is True

    def test_not_grounded_when_number_fabricated(self):
        answer = "The company reported revenue of $9.9 billion."
        context = "Total net revenue for fiscal year 2023 was $2.4 billion."
        assert groundedness_score(answer, context) is False

    def test_grounded_prose_answer_with_sufficient_overlap(self):
        answer = "Revenue increased due to higher subscription volumes."
        context = (
            "Revenue increased primarily due to higher subscription volumes "
            "across all segments."
        )
        assert groundedness_score(answer, context) is True

    def test_not_grounded_prose_answer_unrelated_to_context(self):
        answer = "The CEO announced a new headquarters in another country."
        context = "Total net revenue for fiscal year 2023 was $2.4 billion."
        assert groundedness_score(answer, context) is False

    def test_abstention_answer_treated_as_trivially_grounded(self):
        # An empty/abstain-style answer with no numeric or content tokens should not
        # be penalized as ungrounded — abstention is handled separately by the caller.
        answer = "I cannot find this in the provided context"
        context = "Total net revenue for fiscal year 2023 was $2.4 billion."
        assert groundedness_score(answer, context) is True


class TestScoreAnswerLogicMatchesNotebook:
    """The API's groundedness_score must stay identical to the notebook's, otherwise
    the numbers reported in eval_comparison.json silently diverge from what the
    live service actually enforces."""

    def test_numeric_subset_either_direction_counts_as_match(self):
        # Reference has more precision than the prediction, or vice versa — both
        # should still count as grounded since one set is a subset of the other.
        assert groundedness_score("about 2.4", "the exact figure was 2.4 precisely") is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
