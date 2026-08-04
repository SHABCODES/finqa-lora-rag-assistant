"""
Financial Q&A template — the primary production template.

Wraps the core LangGraph orchestration with FinQA-specific configuration:
financial system prompts, LoRA model loader, SEC-filing Chroma store,
and domain-specific tools (calculator, cross-check).
"""

from __future__ import annotations

from agents.graph import build_graph, make_initial_state
from agents.state import AgentState


# ── Domain configuration ─────────────────────────────────────────────────────

FINANCIAL_QA_CONFIG = {
    "system_prompt_prefix": "You are a financial analyst assistant.",
    "groundedness_threshold": 0.5,
    "tools": ["calculator", "cross_check"],
    "model_requires_adapter": True,
    "vector_store_collection": "finqa",
}


def build_financial_qa_graph():
    """Build and compile the Financial Q&A graph.

    Uses the standard Retriever → Analyst → Critic graph with no
    modifications — the FinQA domain specificity comes from the config
    injected into the initial state, not from custom nodes.
    """
    return build_graph().compile()


def make_financial_qa_state(
    question: str,
    role: str = "analyst",
    top_k: int = 3,
    groundedness_threshold: float | None = None,
    system_prompt_prefix: str | None = None,
) -> AgentState:
    """Create initial state with FinQA defaults."""
    return make_initial_state(
        question=question,
        role=role,
        top_k=top_k,
        groundedness_threshold=(
            groundedness_threshold
            if groundedness_threshold is not None
            else FINANCIAL_QA_CONFIG["groundedness_threshold"]
        ),
        system_prompt_prefix=(
            system_prompt_prefix
            if system_prompt_prefix is not None
            else FINANCIAL_QA_CONFIG["system_prompt_prefix"]
        ),
    )
