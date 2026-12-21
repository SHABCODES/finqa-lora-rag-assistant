"""
Shared state definition for the multi-agent graph.

AgentState is the TypedDict that flows through every node — each node reads
what it needs and writes its outputs back.  Separated from graph.py so that
nodes and tests can import it without pulling in the full LangGraph dependency.
"""

from __future__ import annotations

from typing import TypedDict

# ── Constants ────────────────────────────────────────────────────────────────

MAX_RETRIES: int = 2
ABSTAIN_PHRASE: str = "cannot find this in the provided context"
DEFAULT_TOP_K: int = 3
DEFAULT_GROUNDEDNESS_THRESHOLD: float = 0.5


# ── Trace record emitted by every node for observability ─────────────────────

class NodeTrace(TypedDict, total=False):
    """One trace entry written per node execution."""
    node: str
    status: str          # "success" | "error" | "skipped"
    duration_ms: float
    detail: str          # human-readable note (e.g. "retrying — not grounded")
    tool_calls: list[str]


# ── Graph state ──────────────────────────────────────────────────────────────

class AgentState(TypedDict, total=False):
    """Full state carried through the LangGraph orchestration.

    Every field is optional (total=False) because different nodes write
    different subsets — the graph builder sets sensible defaults at entry.
    """

    # ── Input (set once at graph entry) ──────────────────────────────────
    question: str
    role: str
    top_k: int

    # ── Retrieval (written by Retriever node) ────────────────────────────
    context_chunks: list[dict]   # [{chunk_id, content, company, fiscal_year, ...}]
    context_text: str            # chunks joined for prompt construction
    retrieval_mode: str          # "hybrid_rrf" | "dense_only" | "bm25_only" | "none"
    flagged_chunks: list[dict]   # chunks quarantined for indirect prompt injection

    # ── Generation (written by Analyst node) ─────────────────────────────
    answer: str
    citations: list[dict]        # [{chunk_id, quote, company, fiscal_year}]
    structured_output: bool      # True when Analyst returned JSON citation format
    tool_calls_made: list[str]   # names of tools the Analyst invoked
    tool_results: list[str]      # readable record of what each tool returned
    calculation: str             # "expression = result" from the calculator
    extra_evidence: str          # excerpts added by cross_check on a retry

    # ── Evaluation (written by Critic node) ──────────────────────────────
    grounded: bool
    citation_verification: dict | None  # deterministic citation check result
    rejected_answers: list[str]  # answers the Critic turned down
    abstained: bool
    retries: int

    # ── Role-injected config (written by guardrails before graph entry) ──
    groundedness_threshold: float
    system_prompt_prefix: str

    # ── Error handling & degradation ─────────────────────────────────────
    error: str | None
    degraded: bool
    degraded_reason: str | None

    # ── Observability ────────────────────────────────────────────────────
    node_traces: list[dict]      # list[NodeTrace]
