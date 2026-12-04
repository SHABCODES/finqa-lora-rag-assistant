"""
Critic agent node — evaluates groundedness and decides orchestration flow.

The Critic is the key orchestration decision-maker: it checks whether the
Analyst's answer is grounded in the retrieved context, and either accepts
the answer, sends it back for retry, or triggers abstention.

This turns the groundedness check from a post-hoc filter (old design) into
an actual graph decision that drives control flow.
"""

from __future__ import annotations

import logging

from agents import verifier
from agents.scoring import groundedness_score
from agents.state import (
    DEFAULT_GROUNDEDNESS_THRESHOLD,
    MAX_RETRIES,
    AgentState,
)
from agents.tracing import traced

logger = logging.getLogger("finqa.nodes.critic")


def critic_node(state: AgentState) -> dict:
    """Evaluate the Analyst's answer for groundedness.

    Reads: answer, context_text, extra_evidence, calculation, abstained, retries,
        groundedness_threshold
    Writes: grounded, retries (incremented if not grounded)
    """
    with traced("critic", state) as trace:
        answer = state.get("answer", "")
        context_text = state.get("context_text", "")
        abstained = state.get("abstained", False)
        retries = state.get("retries", 0)
        threshold = state.get(
            "groundedness_threshold", DEFAULT_GROUNDEDNESS_THRESHOLD,
        )

        # Abstention is trivially grounded — no need to check
        if abstained:
            trace["detail"] = "accepted — model abstained"
            return {
                "grounded": True,
                "retries": retries,
                "node_traces": state.get("node_traces", []),
            }

        # If there's an error from upstream, don't try to evaluate
        if state.get("error"):
            trace["detail"] = "skipped — upstream error"
            return {
                "grounded": False,
                "retries": retries,
                "node_traces": state.get("node_traces", []),
            }

        # Evidence = retrieved text, cross-check excerpts and the calculator result
        calculated = state.get("calculation", "").rpartition("=")[2].strip().lstrip("-")
        signed = state.get("calculation", "").rpartition("=")[2].strip()
        evidence = " ".join(
            [context_text, state.get("extra_evidence", ""), signed, calculated],
        )
        question = state.get("question", "")
        grounded = groundedness_score(
            answer, evidence, threshold=threshold, question=question,
        )
        rejected = list(state.get("rejected_answers", []))

        full_context = f"{context_text}\n\n{state.get('extra_evidence', '')}".strip()
        if grounded and verifier.enabled() and not verifier.is_supported(question, full_context):
            # A retry would not add evidence, so go straight to abstention
            trace["detail"] = "rejected by verifier → abstain"
            return {
                "grounded": False,
                "retries": MAX_RETRIES,
                "rejected_answers": [*rejected, answer],
                "node_traces": state.get("node_traces", []),
            }
        if not grounded:
            rejected.append(answer)

        if grounded:
            trace["detail"] = f"accepted — grounded (threshold={threshold})"
        else:
            retries += 1
            if retries >= MAX_RETRIES:
                trace["detail"] = (
                    f"rejected — not grounded, max retries ({MAX_RETRIES}) reached → abstain"
                )
            else:
                trace["detail"] = (
                    f"rejected — not grounded, retry {retries}/{MAX_RETRIES}"
                )

        return {
            "grounded": grounded,
            "retries": retries,
            "rejected_answers": rejected,
            "node_traces": state.get("node_traces", []),
        }


def route_after_critic(state: AgentState) -> str:
    """Conditional edge function: decide what happens after the Critic.

    Returns one of:
        "accept"  — answer is grounded, proceed to output
        "retry"   — not grounded, send back to Analyst for another attempt
        "abstain" — not grounded and max retries exhausted, force abstention
    """
    if state.get("grounded"):
        return "accept"
    if state.get("retries", 0) >= MAX_RETRIES:
        return "abstain"
    return "retry"
