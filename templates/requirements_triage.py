"""
Requirements Triage template — lightweight stub demonstrating reusability.

This template reuses the exact same Retriever → Analyst → Critic graph
pattern as Financial Q&A but parameterized for a different domain:
analyzing software requirements, classifying priority, and checking
feasibility.

This is intentionally a stub — the point is demonstrating that the
orchestration graph is parameterized and reusable (the "agent marketplace"
concept), not building a second production system.
"""

from __future__ import annotations

from agents.graph import build_graph, make_initial_state
from agents.state import AgentState


# ── Domain configuration ─────────────────────────────────────────────────────

REQUIREMENTS_TRIAGE_CONFIG = {
    "system_prompt_prefix": (
        "You are a requirements analysis assistant. Analyze the given "
        "requirement and classify it by priority (P0-Critical, P1-High, "
        "P2-Medium, P3-Low) and feasibility (High, Medium, Low). "
        "Base your analysis ONLY on the provided context documents."
    ),
    "groundedness_threshold": 0.4,  # softer threshold for classification tasks
    "tools": [],  # no specialized tools for this template
    "model_requires_adapter": False,  # uses base model
    "vector_store_collection": "requirements",
}


def build_requirements_triage_graph():
    """Build and compile the Requirements Triage graph.

    Same graph topology as Financial Q&A — the difference is in the
    system prompt, groundedness threshold, and available tools.
    In a full implementation, this template would:
    - Use a requirements-specific vector store
    - Add a classification validation tool
    - Apply domain-specific groundedness criteria
    """
    return build_graph().compile()


def make_requirements_triage_state(
    question: str,
    role: str = "analyst",
    top_k: int = 5,
) -> AgentState:
    """Create initial state with requirements triage defaults."""
    return make_initial_state(
        question=question,
        role=role,
        top_k=top_k,
        groundedness_threshold=REQUIREMENTS_TRIAGE_CONFIG["groundedness_threshold"],
        system_prompt_prefix=REQUIREMENTS_TRIAGE_CONFIG["system_prompt_prefix"],
    )
