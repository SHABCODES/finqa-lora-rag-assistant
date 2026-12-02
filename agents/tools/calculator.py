"""
Financial calculator tool — safe arithmetic evaluation.

Computes deltas, percentages and ratios.  The expression is parsed into a
Python AST and only numbers, + - * / % ** and parentheses are evaluated, so
no names, calls or attribute access can run.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
from collections.abc import Callable

from langchain_core.tools import tool

logger = logging.getLogger("finqa.tools.calculator")

_MAX_LENGTH = 200
_MAX_EXPONENT = 100

_BINARY: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.AST) -> float:
    """Recursively evaluate an allow-listed arithmetic node."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)  # type: ignore[arg-type]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BINARY[type(node.op)](left, right)
    raise ValueError("only numbers and arithmetic operators are allowed")


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a mathematical expression and return the numeric result.

    Use this tool when you need to compute a financial calculation such as
    a difference, percentage change, ratio, or sum.  Pass a plain arithmetic
    expression like '2400.5 - 1900' or '(500 - 300) / 500 * 100'.

    Args:
        expression: A mathematical expression string to evaluate.

    Returns:
        The computed result as a string, or an error message if evaluation fails.
    """
    # Strip currency symbols and commas so "$2,400.50 - $1,900" works
    cleaned = re.sub(r"[$,]", "", expression.strip())

    if not cleaned:
        return "Error: empty expression"
    if len(cleaned) > _MAX_LENGTH:
        return "Error: expression too long"

    try:
        result = _evaluate(ast.parse(cleaned, mode="eval").body)
        if isinstance(result, complex) or not math.isfinite(result):
            return "Error: result is not a finite real number"
    except (SyntaxError, ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        logger.warning("Calculator rejected expression: %s", exc)
        return f"Error: could not evaluate expression — {exc}"

    # Format cleanly: drop trailing zeros but keep precision
    if result == int(result):
        return str(int(result))
    return f"{result:.6f}".rstrip("0").rstrip(".")
