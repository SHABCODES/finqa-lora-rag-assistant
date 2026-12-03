"""
Cross-check retrieval tool — second-pass evidence verification.

Gives the Analyst agent the ability to self-verify a claim before the Critic
even sees the answer: run a targeted retrieval using the claim as the query,
and report whether supporting evidence was found.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from agents import resources

logger = logging.getLogger("finqa.tools.cross_check")


def find_evidence(claim: str, k: int = 2) -> list[str]:
    """Return the excerpts closest to a claim. Raises if retrieval is unavailable."""
    vectordb = resources.require("vectordb")
    return [doc.page_content for doc in vectordb.similarity_search(claim, k=k)]


@tool
def cross_check_tool(claim: str) -> str:
    """Search the document store for evidence supporting or contradicting a claim.

    Use this tool when you want to verify a specific fact (e.g. a revenue
    figure, a date, a named entity) before including it in your answer.

    Args:
        claim: A factual statement to cross-check against the filing excerpts.

    Returns:
        A summary of supporting evidence found, or a note that no evidence
        was found.
    """
    vectordb = resources.get("vectordb")
    if vectordb is None:
        return "Error: vector store not available — cannot cross-check."

    try:
        results = vectordb.similarity_search(claim, k=2)
    except Exception as exc:
        logger.error("Cross-check retrieval failed: %s", exc)
        return f"Error: retrieval failed — {exc}"

    if not results:
        return f"No supporting evidence found for: '{claim}'"

    evidence_lines = []
    for i, doc in enumerate(results, 1):
        snippet = doc.page_content[:300].strip()
        evidence_lines.append(f"[{i}] {snippet}")

    return (
        f"Found {len(results)} relevant excerpt(s) for '{claim}':\n"
        + "\n".join(evidence_lines)
    )
