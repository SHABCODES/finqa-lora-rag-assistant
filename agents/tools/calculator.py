"""
Financial calculator tool — safe arithmetic evaluation.

Gives the Analyst agent the ability to compute deltas, percentages, and
ratios instead of hallucinating arithmetic.  Uses sympy for safe symbolic
math evaluation (no exec/eval).
"""

from __future__ import annotations

import logging
import re

from sympy import sympify, SympifyError
from langchain_core.tools import tool

logger = logging.getLogger("finqa.tools.calculator")


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a mathematical expression and return the numeric result.

    Use this tool when you need to compute a financial calculation such as
    a difference, percentage change, ratio, or sum.  Pass a plain arithmetic
    expression like '2400.5 - 1900' or '(revenue - cost) / revenue * 100'
    where revenue and cost are replaced with their numeric values.

    Args:
        expression: A mathematical expression string to evaluate.

    Returns:
        The computed result as a string, or an error message if evaluation fails.
    """
    # Strip currency symbols and commas so "$2,400.50 - $1,900" works
    cleaned = re.sub(r"[$,]", "", expression.strip())

    if not cleaned:
        return "Error: empty expression"

    # Block anything that looks like code injection
    if any(kw in cleaned.lower() for kw in ("import", "exec", "eval", "__", "open", "os.")):
        logger.warning("Blocked suspicious expression: %s", expression)
        return "Error: expression contains disallowed keywords"

    try:
        result = sympify(cleaned)
        # Force numeric evaluation for expressions with floats
        evaluated = float(result.evalf())
        # Format cleanly: drop trailing zeros but keep precision
        if evaluated == int(evaluated):
            return str(int(evaluated))
        return f"{evaluated:.6f}".rstrip("0").rstrip(".")
    except (SympifyError, TypeError, ValueError) as exc:
        logger.error("Calculator failed on '%s': %s", expression, exc)
        return f"Error: could not evaluate '{expression}' — {exc}"
    except Exception as exc:
        logger.error("Unexpected calculator error on '%s': %s", expression, exc)
        return f"Error: unexpected failure — {exc}"
