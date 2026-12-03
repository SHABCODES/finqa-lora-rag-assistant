"""
Analyst agent node — generates an answer using LLM + tool calls.

The Analyst receives retrieved context from the Retriever, constructs a
prompt (with role-specific system prefix), and generates an answer.

Tool calls are limited to what the role allows (config/roles.yaml):
  - calculate: for arithmetic questions, the model proposes an expression and
    the calculator runs it.
  - cross_check: on a retry, the rejected answer is used to fetch more evidence,
    and the model is given a stricter instruction.
"""

from __future__ import annotations

import logging

import torch

from agents import resources
from agents.entity_check import unknown_name
from agents.state import ABSTAIN_PHRASE, AgentState
from agents.tool_use import (
    ARITHMETIC_PATTERN,
    extract_expression,
    planning_prompt,
    round_result,
)
from agents.tools.calculator import calculator_tool
from agents.tools.cross_check import find_evidence
from agents.tracing import traced
from middleware.guardrails import load_roles_config

logger = logging.getLogger("finqa.nodes.analyst")

def _build_prompt(
    question: str,
    context_text: str,
    system_prefix: str,
    is_retry: bool = False,
    calculation: str = "",
) -> str:
    """Construct the full prompt for the LLM."""
    retry_instruction = ""
    if is_retry:
        retry_instruction = (
            "\n\nIMPORTANT: Your previous answer was NOT grounded in the provided "
            "context. This time, use ONLY facts and numbers that appear explicitly "
            "in the excerpts below. If you cannot find the answer, say "
            f'"I {ABSTAIN_PHRASE}."'
        )

    calculator_note = ""
    if calculation:
        calculator_note = (
            f"\n\nCalculator result: {calculation}\n"
            "Use this result if it answers the question."
        )

    return (
        f"{system_prefix} Answer the question using ONLY the provided filing "
        f"excerpts. If the answer is not contained in them, say "
        f'"I {ABSTAIN_PHRASE}."{retry_instruction}'
        f"\n\nContext:\n{context_text}{calculator_note}\n\nQuestion: {question}"
    )


@torch.no_grad()
def _generate(prompt: str, max_new_tokens: int = 120) -> str:
    """Run inference through the loaded model."""
    model = resources.require("model")
    tokenizer = resources.require("tokenizer")

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
    )


def _run_calculator(question: str, context_text: str) -> str:
    """Ask the model for an expression and run it. Returns "" if not usable."""
    try:
        proposal = _generate(planning_prompt(question, context_text), max_new_tokens=40)
        expression = extract_expression(proposal, context_text)
        if expression is None:
            logger.info("No usable expression in model proposal")
            return ""
        result = calculator_tool.invoke(expression)
        if result.startswith("Error:"):
            return ""
        return f"{expression} = {round_result(result)}"
    except Exception as exc:
        logger.warning("Calculator step failed: %s", exc)
        return ""


def _run_cross_check(claim: str, context_text: str) -> str | None:
    """Fetch excerpts for a rejected answer. None means the call did not run."""
    try:
        excerpts = find_evidence(claim)
    except Exception as exc:
        logger.warning("Cross-check failed: %s", exc)
        return None
    return "\n\n---\n\n".join(e for e in excerpts if e not in context_text)


def _indexed_documents() -> list[str]:
    """All indexed text, or [] if the store cannot list it."""
    try:
        documents = resources.require("vectordb").get()["documents"]
    except Exception as exc:
        logger.warning("Company check skipped: %s", exc)
        return []
    return documents if isinstance(documents, list) else []


def analyst_node(state: AgentState) -> dict:
    """Generate an answer, calling tools when they apply.

    Reads: question, role, context_text, answer, retries, system_prompt_prefix,
        degraded, calculation, extra_evidence
    Writes: answer, tool_calls_made, tool_results, calculation, extra_evidence,
        abstained
    """
    with traced("analyst", state) as trace:
        # If retriever failed, skip generation
        if state.get("degraded") and not state.get("context_text"):
            trace["detail"] = "skipped — no context available (degraded mode)"
            return {
                "answer": f"I {ABSTAIN_PHRASE}.",
                "abstained": True,
                "tool_calls_made": [],
                "node_traces": state.get("node_traces", []),
            }

        question = state.get("question", "")

        # Refuse before generating if the question names something not indexed
        missing = unknown_name(question, _indexed_documents())
        if missing:
            trace["detail"] = f"abstained: '{missing}' is not in the index"
            return {
                "answer": f"I {ABSTAIN_PHRASE}.",
                "abstained": True,
                "tool_calls_made": [],
                "node_traces": state.get("node_traces", []),
            }

        context_text = state.get("context_text", "")
        retries = state.get("retries", 0)
        system_prefix = state.get(
            "system_prompt_prefix",
            "You are a financial analyst assistant.",
        )

        tool_calls: list[str] = list(state.get("tool_calls_made", []))
        tool_results: list[str] = list(state.get("tool_results", []))
        calculation = state.get("calculation", "")
        extra_evidence = state.get("extra_evidence", "")
        role_config = load_roles_config().get(state.get("role", "analyst"), {})
        allowed = role_config.get("allowed_tools", [])
        is_retry = retries > 0

        # Calculator: once, on the first attempt at an arithmetic question
        if not is_retry and "calculate" in allowed and ARITHMETIC_PATTERN.search(question):
            calculation = _run_calculator(question, context_text)
            if calculation:
                tool_calls.append("calculator")
                trace["tool_calls"].append("calculator")
                tool_results.append(f"calculator: {calculation}")

        # Cross-check: on a retry, look for evidence on the rejected answer
        if is_retry and "cross_check" in allowed:
            found = _run_cross_check(state.get("answer", ""), context_text)
            if found is not None:
                extra_evidence = found
                tool_calls.append("cross_check")
                trace["tool_calls"].append("cross_check")
                count = len(found.split("\n\n---\n\n")) if found else 0
                tool_results.append(f"cross_check: {count} new excerpt(s)")

        # ── Build prompt and generate
        full_context = "\n\n---\n\n".join(c for c in (context_text, extra_evidence) if c)
        prompt = _build_prompt(question, full_context, system_prefix, is_retry, calculation)
        tool_state = {
            "tool_calls_made": tool_calls,
            "tool_results": tool_results,
            "calculation": calculation,
            "extra_evidence": extra_evidence,
        }

        try:
            answer_text = _generate(prompt)
        except Exception as exc:
            logger.error("Generation failed: %s", exc)
            trace["detail"] = f"generation error: {exc}"
            return {
                "answer": f"I {ABSTAIN_PHRASE}.",
                "abstained": True,
                **tool_state,
                "error": f"Generation failed: {exc}",
                "node_traces": state.get("node_traces", []),
            }

        abstained = ABSTAIN_PHRASE in answer_text.lower()
        trace["detail"] = (
            f"{'abstained' if abstained else 'answered'}"
            f"{' (retry)' if is_retry else ''}"
        )

        return {
            "answer": answer_text,
            "abstained": abstained,
            **tool_state,
            "node_traces": state.get("node_traces", []),
        }
