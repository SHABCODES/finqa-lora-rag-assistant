"""
Pure scoring and groundedness functions — no ML dependencies.

Extracted from api/main.py so that both the Critic node and the API layer
share a single source of truth, and tests can import these without triggering
torch/transformers/chromadb imports.

Differs from the notebook scorer in one way: a sentence-ending period is no
longer kept as part of a number ("2025." now matches "2025").
"""

from __future__ import annotations

import re


def normalize(s: str) -> str:
    """Lowercase, strip currency/percent symbols, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"[,$%]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_numbers(s: str) -> set[str]:
    """Pull all decimal / integer tokens from a normalized string."""
    return set(re.findall(r"-?\d+(?:\.\d+)?", normalize(s)))


def groundedness_score(
    answer: str,
    context_text: str,
    threshold: float = 0.5,
) -> bool:
    """Rule-based groundedness check.

    If the answer contains numbers, every number must appear in the context.
    Otherwise, at least *threshold* fraction of non-stopword tokens must
    overlap with the context.

    Parameters
    ----------
    answer : str
        The model's generated answer.
    context_text : str
        The concatenated retrieved context.
    threshold : float
        Minimum token-overlap ratio for prose answers (default 0.5).
        The ``auditor`` role uses a stricter 0.7.
    """
    answer_nums = extract_numbers(answer)
    context_nums = extract_numbers(context_text)

    if answer_nums:
        return answer_nums.issubset(context_nums)

    # Prose path — token overlap
    stopwords = {
        "i", "cannot", "find", "this", "in", "the", "provided", "context",
    }
    a_tokens = set(normalize(answer).split()) - stopwords
    c_tokens = set(normalize(context_text).split())

    if not a_tokens:
        return True  # abstention-style answer — trivially grounded

    overlap = len(a_tokens & c_tokens) / len(a_tokens)
    return overlap >= threshold
