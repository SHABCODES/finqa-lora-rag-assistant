"""
Critic agent node — deterministic grounding & citation verification.

Supports two verification paths:
  1. **Structured citation mode** (when Analyst emits JSON citations): verifies
     every ``chunk_id`` exists in retrieved chunks, every ``quote`` is a verbatim
     substring, chunk ``company``/``fiscal_year`` matches the question, and every
     answer figure appears inside the verified quotes.
  2. **Legacy text mode** (backwards-compatible fallback for plain-text output):
     checks rule-based numeric/token groundedness AND rejects explicit metadata
     conflicts when retrieved chunks carry ``company``/``fiscal_year`` tags.
"""

from __future__ import annotations

import logging

from agents import verifier
from agents.citations import Citation, check_metadata_alignment, verify_citations
from agents.scoring import groundedness_score
from agents.state import (
    DEFAULT_GROUNDEDNESS_THRESHOLD,
    MAX_RETRIES,
    AgentState,
)
from agents.tracing import traced

logger = logging.getLogger("finqa.nodes.critic")


def critic_node(state: AgentState) -> dict:
    """Evaluate the Analyst's answer for groundedness and citation provenance."""
    with traced("critic", state) as trace:
        answer = state.get("answer", "")
        context_text = state.get("context_text", "")
        abstained = state.get("abstained", False)
        retries = state.get("retries", 0)
        threshold = state.get("groundedness_threshold", DEFAULT_GROUNDEDNESS_THRESHOLD)
        question = state.get("question", "")
        chunks = state.get("context_chunks", [])
        structured = state.get("structured_output", False)
        raw_citations = state.get("citations", [])

        # Abstention is trivially grounded — no need to check
        if abstained:
            trace["detail"] = "accepted — model abstained"
            return {
                "grounded": True,
                "citation_verification": None,
                "retries": retries,
                "node_traces": state.get("node_traces", []),
            }

        # If there's an error from upstream, don't try to evaluate
        if state.get("error"):
            trace["detail"] = "skipped — upstream error"
            return {
                "grounded": False,
                "citation_verification": None,
                "retries": retries,
                "node_traces": state.get("node_traces", []),
            }

        calculation = state.get("calculation", "")
        verification_dict: dict | None = None
        failure_reason = "not grounded"

        if structured or raw_citations:
            parsed_citations = [
                Citation(
                    chunk_id=str(c.get("chunk_id", "")),
                    quote=str(c.get("quote", "")),
                    company=c.get("company"),
                    fiscal_year=c.get("fiscal_year"),
                )
                for c in raw_citations
            ]
            verification = verify_citations(
                question=question,
                answer=answer,
                citations=parsed_citations,
                retrieved_chunks=chunks,
                calculation=calculation,
            )
            grounded = verification.passed
            verification_dict = verification.to_dict()
            if not grounded:
                failure_reason = "; ".join(verification.issues)
        else:
            # Evidence = raw chunk text (excluding chunk_id headers), cross-check
            # excerpts, and the calculator result so hex IDs never leak digits.
            raw_chunk_text = (
                "\n\n---\n\n".join(str(c.get("content", "")) for c in chunks)
                if chunks
                else context_text
            )
            calculated = calculation.rpartition("=")[2].strip().lstrip("-")
            signed = calculation.rpartition("=")[2].strip()
            evidence = " ".join(
                [raw_chunk_text, state.get("extra_evidence", ""), signed, calculated],
            )
            grounded = groundedness_score(
                answer, evidence, threshold=threshold, question=question,
            )

            # Even in legacy plain-text mode, fail closed when every retrieved chunk
            # explicitly belongs to a different company or fiscal year.
            if grounded and chunks:
                keyed_chunks = [
                    c for c in chunks
                    if c.get("company") is not None or c.get("fiscal_year") is not None
                ]
                if keyed_chunks and all(
                    check_metadata_alignment(question, c) for c in keyed_chunks
                ):
                    grounded = False
                    issues = check_metadata_alignment(question, keyed_chunks[0])
                    failure_reason = "; ".join(issues)
                    verification_dict = {
                        "passed": False,
                        "mode": "legacy_text",
                        "issues": issues,
                        "verified_citations": [],
                    }

        rejected = list(state.get("rejected_answers", []))
        full_context = f"{context_text}\n\n{state.get('extra_evidence', '')}".strip()
        if grounded and verifier.enabled() and not verifier.is_supported(question, full_context):
            trace["detail"] = "rejected by verifier → abstain"
            return {
                "grounded": False,
                "citation_verification": verification_dict,
                "retries": MAX_RETRIES,
                "rejected_answers": [*rejected, answer],
                "node_traces": state.get("node_traces", []),
            }

        if not grounded:
            rejected.append(answer)

        if grounded:
            mode = verification_dict["mode"] if verification_dict else "legacy_text"
            trace["detail"] = f"accepted — grounded ({mode}, threshold={threshold})"
        else:
            retries += 1
            if retries >= MAX_RETRIES:
                trace["detail"] = (
                    f"rejected — {failure_reason}, max retries ({MAX_RETRIES}) reached → abstain"
                )
            else:
                trace["detail"] = (
                    f"rejected — {failure_reason}, retry {retries}/{MAX_RETRIES}"
                )

        return {
            "grounded": grounded,
            "citation_verification": verification_dict,
            "retries": retries,
            "rejected_answers": rejected,
            "node_traces": state.get("node_traces", []),
        }


def route_after_critic(state: AgentState) -> str:
    """Conditional edge function: decide what happens after the Critic."""
    if state.get("grounded"):
        return "accept"
    if state.get("retries", 0) >= MAX_RETRIES:
        return "abstain"
    return "retry"
