"""
LangGraph multi-agent orchestration graph.

Wires together Retriever → Analyst → Critic with conditional edges:
- Critic routes to "accept" (grounded), "retry" (back to Analyst), or "abstain"
- A fallback node handles forced abstention after max retries

The compiled graph is the single entry point for the API and templates.

    ┌──────────┐     ┌──────────┐     ┌──────────┐
    │ Retriever│────▶│ Analyst  │────▶│  Critic  │
    └──────────┘     └──────────┘     └──────────┘
                          ▲                 │
                          │    ┌────────────┤
                          │    │            │
                       retry   │         accept
                          │    ▼            │
                          │  abstain        ▼
                          │    │          (END)
                          │    ▼
                          │  ┌──────────┐
                          └──│ Fallback │──▶ (END)
                             └──────────┘
"""

from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from agents.nodes.analyst import analyst_node
from agents.nodes.critic import critic_node, route_after_critic
from agents.nodes.retriever import retriever_node
from agents.state import (
    ABSTAIN_PHRASE,
    DEFAULT_GROUNDEDNESS_THRESHOLD,
    DEFAULT_TOP_K,
    AgentState,
)

logger = logging.getLogger("finqa.graph")


def fallback_node(state: AgentState) -> dict:
    """Forced abstention after the Critic exhausts retries.

    Overwrites the answer with a clean abstention message so the API
    returns a clear signal rather than the last ungrounded attempt.
    """
    logger.info("Fallback triggered — forcing abstention after %d retries", state.get("retries", 0))
    return {
        "answer": f"I {ABSTAIN_PHRASE}.",
        "abstained": True,
        "grounded": True,  # abstention is trivially grounded
    }


def build_graph() -> StateGraph:
    """Construct the multi-agent StateGraph (uncompiled).

    Returns the graph builder so templates can add/modify nodes before
    compiling, or callers can compile directly via ``build_graph().compile()``.
    """
    graph = StateGraph(AgentState)

    # ── Register nodes ───────────────────────────────────────────────────
    graph.add_node("retriever", retriever_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("critic", critic_node)
    graph.add_node("fallback", fallback_node)

    # ── Wire edges ───────────────────────────────────────────────────────
    graph.set_entry_point("retriever")
    graph.add_edge("retriever", "analyst")
    graph.add_edge("analyst", "critic")

    # Conditional routing after Critic
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "accept": END,
            "retry": "analyst",    # loop back for re-answer
            "abstain": "fallback",  # force abstention
        },
    )
    graph.add_edge("fallback", END)

    return graph


def compile_graph():
    """Build and compile the graph — returns a runnable ``CompiledGraph``."""
    return build_graph().compile()


def make_initial_state(
    question: str,
    role: str = "analyst",
    top_k: int = DEFAULT_TOP_K,
    groundedness_threshold: float = DEFAULT_GROUNDEDNESS_THRESHOLD,
    system_prompt_prefix: str = "You are a financial analyst assistant.",
) -> AgentState:
    """Create the initial state dict to invoke the graph with.

    This is the single place that sets defaults — callers don't need to
    know the full AgentState schema.
    """
    return AgentState(
        question=question,
        role=role,
        top_k=top_k,
        context_chunks=[],
        context_text="",
        retrieval_mode="none",
        flagged_chunks=[],
        answer="",
        citations=[],
        structured_output=False,
        tool_calls_made=[],
        tool_results=[],
        calculation="",
        extra_evidence="",
        grounded=False,
        citation_verification=None,
        rejected_answers=[],
        abstained=False,
        retries=0,
        groundedness_threshold=groundedness_threshold,
        system_prompt_prefix=system_prompt_prefix,
        error=None,
        degraded=False,
        degraded_reason=None,
        node_traces=[],
    )
