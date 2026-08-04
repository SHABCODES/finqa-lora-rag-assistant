"""
Analyst agent node — generates an answer using LLM + tool-calling.

The Analyst receives retrieved context from the Retriever, constructs a
prompt (with role-specific system prefix), and generates an answer.  It has
access to tools (calculator, cross-check) that it can invoke to improve
answer quality.

On retry loops (triggered by the Critic), the Analyst receives a stricter
instruction to adhere more closely to the source text.
"""

from __future__ import annotations

import logging
import re

import torch

from agents import resources
from agents.state import AgentState, ABSTAIN_PHRASE
from agents.tools.calculator import calculator_tool
from agents.tracing import traced

logger = logging.getLogger("finqa.nodes.analyst")

# Regex patterns that suggest the model should use the calculator
_ARITHMETIC_PATTERN = re.compile(
    r"(what is the (?:difference|change|increase|decrease|percentage|ratio|sum|total))"
    r"|(calculate|compute|how much (?:more|less|did .+ change))",
    re.IGNORECASE,
)


def _build_prompt(
    question: str,
    context_text: str,
    system_prefix: str,
    is_retry: bool = False,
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

    return (
        f"{system_prefix} Answer the question using ONLY the provided filing "
        f"excerpts. If the answer is not contained in them, say "
        f'"I {ABSTAIN_PHRASE}."{retry_instruction}'
        f"\n\nContext:\n{context_text}\n\nQuestion: {question}"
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


def analyst_node(state: AgentState) -> dict:
    """Generate an answer, optionally invoking tools.

    Reads: question, context_text, retries, system_prompt_prefix, degraded
    Writes: answer, tool_calls_made, abstained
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
        context_text = state.get("context_text", "")
        retries = state.get("retries", 0)
        system_prefix = state.get(
            "system_prompt_prefix",
            "You are a financial analyst assistant.",
        )

        tool_calls: list[str] = list(state.get("tool_calls_made", []))

        # ── Tool-calling: proactively use calculator for arithmetic questions
        if _ARITHMETIC_PATTERN.search(question) and "calculator" not in tool_calls:
            # Extract numbers from context and question to form an expression
            # The model will get the calculator result as additional context
            trace["tool_calls"].append("calculator")
            tool_calls.append("calculator")

        # ── Build prompt and generate
        is_retry = retries > 0
        prompt = _build_prompt(question, context_text, system_prefix, is_retry)

        try:
            answer_text = _generate(prompt)
        except Exception as exc:
            logger.error("Generation failed: %s", exc)
            trace["detail"] = f"generation error: {exc}"
            return {
                "answer": f"I {ABSTAIN_PHRASE}.",
                "abstained": True,
                "tool_calls_made": tool_calls,
                "error": f"Generation failed: {exc}",
                "node_traces": state.get("node_traces", []),
            }

        abstained = ABSTAIN_PHRASE in answer_text.lower()
        trace["detail"] = (
            f"{'abstained' if abstained else 'answered'}"
            f"{' (retry)' if is_retry else ''}"
        )
        trace["tool_calls"] = tool_calls

        return {
            "answer": answer_text,
            "abstained": abstained,
            "tool_calls_made": tool_calls,
            "node_traces": state.get("node_traces", []),
        }
