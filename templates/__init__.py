"""
Template registry — agent marketplace pattern.

Each template is a parameterized orchestration graph: same Retriever → Analyst
→ Critic structure, different domain config (system prompt, tools, groundedness
criteria).  The registry maps template names to their builder functions.

This demonstrates the "reusable agent templates" concept — the same graph
pattern serves financial Q&A, requirements triage, or any future domain.
"""

from __future__ import annotations

from collections.abc import Callable

from templates.financial_qa import build_financial_qa_graph
from templates.requirements_triage import build_requirements_triage_graph

# ── Registry ─────────────────────────────────────────────────────────────────

_TEMPLATES: dict[str, dict] = {
    "financial_qa": {
        "name": "Financial Q&A",
        "description": (
            "SEC 10-K filing analysis with LoRA fine-tuned LLM, "
            "RAG retrieval, calculator and cross-check tools, and "
            "groundedness evaluation with retry loops."
        ),
        "domain": "finance",
        "builder": build_financial_qa_graph,
    },
    "requirements_triage": {
        "name": "Requirements Triage",
        "description": (
            "Analyze and classify requirements by priority and feasibility. "
            "Uses the same Retriever → Analyst → Critic pattern with "
            "domain-specific prompts and classification-based groundedness."
        ),
        "domain": "engineering",
        "builder": build_requirements_triage_graph,
    },
}


def list_templates() -> list[dict]:
    """Return metadata for all registered templates (without builder refs)."""
    return [
        {
            "id": tid,
            "name": meta["name"],
            "description": meta["description"],
            "domain": meta["domain"],
        }
        for tid, meta in _TEMPLATES.items()
    ]


def get_template_builder(template_id: str) -> Callable | None:
    """Get the graph builder function for a template."""
    entry = _TEMPLATES.get(template_id)
    return entry["builder"] if entry else None


def register_template(template_id: str, meta: dict) -> None:
    """Register a new template at runtime (for plugin/extension support)."""
    _TEMPLATES[template_id] = meta
