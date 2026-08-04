"""
Retriever agent node — fetches relevant document chunks from the vector store.

This is the entry point of the graph: takes the question from state, runs
similarity search, and writes the retrieved chunks + joined context text
into state for the Analyst to use.
"""

from __future__ import annotations

import logging

from agents import resources
from agents.state import AgentState, DEFAULT_TOP_K
from agents.tracing import traced

logger = logging.getLogger("finqa.nodes.retriever")


def retriever_node(state: AgentState) -> dict:
    """Retrieve relevant filing excerpts for the user's question.

    Reads: question, top_k
    Writes: context_chunks, context_text (or error + degraded on failure)
    """
    with traced("retriever", state) as trace:
        question = state.get("question", "")
        top_k = state.get("top_k", DEFAULT_TOP_K)

        vectordb = resources.get("vectordb")
        if vectordb is None:
            trace["detail"] = "vectordb not available — degraded mode"
            return {
                "context_chunks": [],
                "context_text": "",
                "degraded": True,
                "degraded_reason": "vector_store_unavailable",
                "node_traces": state.get("node_traces", []),
            }

        try:
            results = vectordb.similarity_search(question, k=top_k)
        except Exception as exc:
            logger.error("Retrieval failed: %s", exc)
            trace["detail"] = f"retrieval error: {exc}"
            return {
                "context_chunks": [],
                "context_text": "",
                "error": f"Retrieval failed: {exc}",
                "degraded": True,
                "degraded_reason": "retrieval_error",
                "node_traces": state.get("node_traces", []),
            }

        chunks = [
            {
                "content": doc.page_content,
                "source_question": doc.metadata.get("source_question"),
            }
            for doc in results
        ]
        context_text = "\n\n---\n\n".join(doc.page_content for doc in results)

        trace["detail"] = f"found {len(chunks)} chunks"

        return {
            "context_chunks": chunks,
            "context_text": context_text,
            "node_traces": state.get("node_traces", []),
        }
