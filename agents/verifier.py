"""
Optional second check, off unless FINQA_VERIFY=1.

Word and number matching cannot tell whether the excerpts answer the question.
This asks the model for a YES or NO.  The judge is the same small model, so
measure its effect before relying on it.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("finqa.verifier")


def enabled() -> bool:
    return os.environ.get("FINQA_VERIFY") == "1"


def verification_prompt(question: str, context_text: str) -> str:
    return (
        "Read the excerpts and the question. Do the excerpts directly state the "
        "information asked for, about the same company and the same item? "
        "Reply with one word, YES or NO."
        f"\n\nExcerpts:\n{context_text}\n\nQuestion: {question}"
    )


def is_supported(question: str, context_text: str) -> bool:
    """False only on a clear NO. Errors keep the answer and are logged."""
    from agents.nodes.analyst import _generate

    try:
        reply = _generate(verification_prompt(question, context_text), max_new_tokens=3)
    except Exception as exc:
        logger.warning("Verifier failed: %s", exc)
        return True
    return not reply.strip().upper().startswith("NO")
