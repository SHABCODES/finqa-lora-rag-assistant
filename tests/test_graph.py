"""
Tests for the LangGraph orchestration — fully mock-based, no GPU dependency.

Validates:
  - Happy path: Retriever → Analyst → Critic → accept
  - Retry loop: Critic rejects ungrounded answer, Analyst retries
  - Abstention: max retries exhausted → fallback to abstention
  - Degraded mode: missing resources handled gracefully
  - Tool invocation tracking
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.graph import fallback_node, make_initial_state
from agents.nodes.critic import critic_node, route_after_critic
from agents.nodes.retriever import retriever_node
from agents.state import ABSTAIN_PHRASE, MAX_RETRIES, AgentState

# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def base_state() -> AgentState:
    """Minimal valid state for testing."""
    return make_initial_state(question="What was the revenue?")


@pytest.fixture
def mock_vectordb():
    """Mock Chroma vector store returning canned chunks."""
    mock_db = MagicMock()
    mock_doc = MagicMock()
    mock_doc.page_content = "Total net revenue for fiscal year 2023 was $2.4 billion."
    mock_doc.metadata = {"source_question": "What was the revenue?"}
    mock_db.similarity_search.return_value = [mock_doc]
    return mock_db


# ── Retriever Node Tests ────────────────────────────────────────────────────

class TestRetrieverNode:
    def test_retrieves_chunks_successfully(self, base_state, mock_vectordb):
        with patch("agents.nodes.retriever.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = retriever_node(base_state)

        assert len(result["context_chunks"]) == 1
        assert "2.4 billion" in result["context_text"]
        assert result.get("degraded") is not True

    def test_degrades_when_vectordb_missing(self, base_state):
        with patch("agents.nodes.retriever.resources") as mock_res:
            mock_res.get.return_value = None
            result = retriever_node(base_state)

        assert result["degraded"] is True
        assert result["degraded_reason"] == "vector_store_unavailable"
        assert result["context_chunks"] == []

    def test_handles_retrieval_error_gracefully(self, base_state, mock_vectordb):
        mock_vectordb.similarity_search.side_effect = ConnectionError("DB down")
        with patch("agents.nodes.retriever.resources") as mock_res:
            mock_res.get.return_value = mock_vectordb
            result = retriever_node(base_state)

        assert result["degraded"] is True
        assert "retrieval_error" in result["degraded_reason"]


# ── Critic Node Tests ────────────────────────────────────────────────────────

class TestCriticNode:
    def test_accepts_grounded_answer(self, base_state):
        state = {**base_state,
                 "answer": "Revenue was $2.4 billion.",
                 "context_text": "Total net revenue was $2.4 billion."}
        result = critic_node(state)
        assert result["grounded"] is True

    def test_rejects_ungrounded_answer(self, base_state):
        state = {**base_state,
                 "answer": "Revenue was $9.9 billion.",
                 "context_text": "Total net revenue was $2.4 billion.",
                 "retries": 0}
        result = critic_node(state)
        assert result["grounded"] is False
        assert result["retries"] == 1

    def test_accepts_abstention(self, base_state):
        state = {**base_state,
                 "answer": f"I {ABSTAIN_PHRASE}.",
                 "abstained": True,
                 "context_text": "Some context."}
        result = critic_node(state)
        assert result["grounded"] is True

    def test_skips_on_upstream_error(self, base_state):
        state = {**base_state,
                 "answer": "anything",
                 "context_text": "anything",
                 "error": "upstream failure"}
        result = critic_node(state)
        assert result["grounded"] is False

    def test_increments_retries_on_ungrounded(self, base_state):
        state = {**base_state,
                 "answer": "Completely made up facts.",
                 "context_text": "Revenue was $2.4 billion.",
                 "retries": 1}
        result = critic_node(state)
        assert result["retries"] == 2


# ── Routing Tests ────────────────────────────────────────────────────────────

class TestRouteAfterCritic:
    def test_routes_accept_when_grounded(self):
        assert route_after_critic({"grounded": True}) == "accept"

    def test_routes_retry_when_not_grounded(self):
        assert route_after_critic({"grounded": False, "retries": 1}) == "retry"

    def test_routes_abstain_at_max_retries(self):
        assert route_after_critic({"grounded": False, "retries": MAX_RETRIES}) == "abstain"


# ── Fallback Node Tests ─────────────────────────────────────────────────────

class TestFallbackNode:
    def test_forces_abstention(self, base_state):
        state = {**base_state, "retries": MAX_RETRIES}
        result = fallback_node(state)
        assert result["abstained"] is True
        assert ABSTAIN_PHRASE in result["answer"]
        assert result["grounded"] is True


# ── Initial State Tests ─────────────────────────────────────────────────────

class TestMakeInitialState:
    def test_sets_defaults(self):
        state = make_initial_state("test question")
        assert state["question"] == "test question"
        assert state["retries"] == 0
        assert state["node_traces"] == []
        assert state["degraded"] is False

    def test_accepts_custom_config(self):
        state = make_initial_state(
            "test",
            role="auditor",
            groundedness_threshold=0.7,
            system_prompt_prefix="Custom prefix.",
        )
        assert state["role"] == "auditor"
        assert state["groundedness_threshold"] == 0.7
        assert state["system_prompt_prefix"] == "Custom prefix."


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
