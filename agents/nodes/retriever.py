"""
Retriever agent node — metadata-aware hybrid retrieval + injection screening.

Combines ChromaDB dense vector search with an optional BM25 lexical index via
Reciprocal Rank Fusion (RRF), attaches stable ``chunk_id`` and filing metadata,
and quarantines any retrieved chunk containing indirect prompt-injection cues
before it can reach the Analyst prompt.
"""

from __future__ import annotations

import logging

from agents import resources
from agents.retrieval import BM25Index, HybridRetriever
from agents.state import DEFAULT_TOP_K, AgentState
from agents.tracing import traced
from middleware.guardrails import detect_indirect_injection, sanitize_untrusted_text

logger = logging.getLogger("finqa.nodes.retriever")


def _format_context(chunks: list[dict]) -> str:
    """Render retrieved chunks with explicit ``chunk_id`` tags for citation."""
    blocks = []
    for chunk in chunks:
        header_parts = [f"id={chunk['chunk_id']}"]
        if chunk.get("company"):
            header_parts.append(f"company={chunk['company']}")
        if chunk.get("fiscal_year") is not None:
            header_parts.append(f"year={chunk['fiscal_year']}")
        if chunk.get("filing_section"):
            header_parts.append(f"section={chunk['filing_section']}")
        blocks.append(f"[{', '.join(header_parts)}]\n{chunk['content']}")
    return "\n\n---\n\n".join(blocks)


def retriever_node(state: AgentState) -> dict:
    """Retrieve relevant filing excerpts for the user's question.

    Reads: question, top_k
    Writes: context_chunks, context_text, retrieval_mode, flagged_chunks
        (or error + degraded on failure)
    """
    with traced("retriever", state) as trace:
        question = state.get("question", "")
        top_k = state.get("top_k", DEFAULT_TOP_K)

        vectordb = resources.get("vectordb")
        raw_bm25 = resources.get("bm25_index")
        # Guard against unit tests that patch resources.get with a single mock.
        bm25_index = raw_bm25 if isinstance(raw_bm25, BM25Index) else None

        if vectordb is None and bm25_index is None:
            trace["detail"] = "vectordb not available — degraded mode"
            return {
                "context_chunks": [],
                "context_text": "",
                "retrieval_mode": "none",
                "flagged_chunks": [],
                "degraded": True,
                "degraded_reason": "vector_store_unavailable",
                "node_traces": state.get("node_traces", []),
            }

        retriever = HybridRetriever(vectordb=vectordb, bm25_index=bm25_index)
        try:
            ranked = retriever.retrieve(question, k=top_k, auto_filter=False)
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            trace["detail"] = f"retrieval error: {exc}"
            return {
                "context_chunks": [],
                "context_text": "",
                "retrieval_mode": "none",
                "flagged_chunks": [],
                "error": f"Retrieval failed: {exc}",
                "degraded": True,
                "degraded_reason": "retrieval_error",
                "node_traces": state.get("node_traces", []),
            }

        chunks: list[dict] = []
        flagged: list[dict] = []
        for item in ranked:
            hits = detect_indirect_injection(item.content)
            if hits:
                logger.warning(
                    "Quarantined chunk %s for indirect prompt injection (%d pattern(s))",
                    item.chunk_id,
                    len(hits),
                )
                flagged.append({
                    "chunk_id": item.chunk_id,
                    "reason": "indirect_prompt_injection",
                    "matched_patterns": hits,
                    "preview": item.content[:120],
                })
                continue
            chunk_dict = item.to_dict()
            chunk_dict["content"] = sanitize_untrusted_text(chunk_dict["content"])
            chunks.append(chunk_dict)

        retrieval_mode = ranked[0].retrieval_method if ranked else (
            "hybrid_rrf" if (vectordb is not None and bm25_index is not None) else (
                "bm25_only" if bm25_index is not None else "dense_only"
            )
        )
        context_text = _format_context(chunks) if chunks else ""

        trace["detail"] = (
            f"found {len(chunks)} chunk(s) via {retrieval_mode}"
            + (f", quarantined {len(flagged)}" if flagged else "")
        )

        return {
            "context_chunks": chunks,
            "context_text": context_text,
            "retrieval_mode": retrieval_mode,
            "flagged_chunks": flagged,
            "node_traces": state.get("node_traces", []),
        }
