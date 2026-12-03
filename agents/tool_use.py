"""
Helpers for the Analyst's tool calls. Pure Python, no ML dependencies.

The model proposes an arithmetic expression. It is only run if every number in
it also appears in the retrieved text, so the model cannot compute with figures
it made up. This does not check that the model picked the right figures.
"""

from __future__ import annotations

import re

ARITHMETIC_PATTERN = re.compile(
    r"\b(difference|calculate|compute|combined|sum of|ratio of|by how much"
    r"|how much (more|less|did .+? (change|increase|decrease|grow|fall|rise))"
    r"|percent(age)? (change|increase|decrease)"
    r"|(what|how large) (is|was|were) the (change|increase|decrease))\b",
    re.IGNORECASE,
)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EXPRESSION = re.compile(r"[\d(][\d,.()\s+\-*/]*")
_SCALES = ("thousand", "million", "billion", "trillion")


def planning_prompt(question: str, context_text: str) -> str:
    return (
        "Write one arithmetic expression that answers the question, using only "
        "numbers copied from the excerpts. Reply with the expression only, for "
        "example 500 - 300. If no calculation is possible, reply NONE."
        f"\n\nContext:\n{context_text}\n\nQuestion: {question}"
    )


def _values(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _NUMBER.findall(text)]


def _looks_like_year(token: str) -> bool:
    return token.isdigit() and len(token) == 4 and 1990 <= int(token) <= 2035


def extract_expression(model_output: str, context_text: str) -> str | None:
    """Return a safe-to-run expression from the model output, or None."""
    lines = model_output.strip().splitlines()
    if not lines:
        return None
    line = lines[0].split("=")[0].lower()

    # Mixing "million" and "billion" figures would give a wrong result.
    if sum(scale in line for scale in _SCALES) > 1:
        return None
    for noise in (*_SCALES, "$", "%"):
        line = line.replace(noise, "")
    line = line.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")

    candidates = [c.strip().rstrip(".,") for c in _EXPRESSION.findall(line)]
    candidates = [c for c in candidates if re.search(r"\d\)*\s*[+\-*/]", c)]
    if not candidates:
        return None
    expression = max(candidates, key=len)

    tokens = [t.rstrip(",") for t in _NUMBER.findall(expression)]
    if any(_looks_like_year(t) for t in tokens):
        return None
    values = [float(t.replace(",", "")) for t in tokens]
    in_context = set(_values(context_text))
    operands = {v for v in values if v != 100}
    if len(operands) < 2 or not operands <= in_context:
        return None
    return expression


def round_result(result: str) -> str:
    """Round to two decimals so the model can quote the result exactly."""
    value = float(result)
    if value == int(value):
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")
