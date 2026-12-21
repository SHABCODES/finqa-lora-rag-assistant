"""Tests for LLMProvider abstraction, hybrid BM25+RRF retrieval, and citations."""

from __future__ import annotations

import json
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from agents import resources
from agents.citations import Citation, parse_structured_answer, verify_citations
from agents.graph import compile_graph, make_initial_state
from agents.providers import (
    LLMProvider,
    LocalLoRAProvider,
    MockProvider,
    OpenAICompatibleProvider,
    create_provider_from_env,
)
from agents.retrieval import (
    BM25Index,
    HybridRetriever,
    IndexedChunk,
    extract_chunk_metadata,
    reciprocal_rank_fusion,
    save_chunks_jsonl,
)

# ── LLMProvider Tests ───────────────────────────────────────────────────────


class TestProviders:
    def test_mock_provider_protocol_and_sequence(self):
        provider = MockProvider(responses=["first", "second"])
        assert isinstance(provider, LLMProvider)
        assert provider.generate("p1") == "first"
        assert provider.generate("p2") == "second"
        assert "cannot find" in provider.generate("p3").lower()
        assert provider.calls == ["p1", "p2", "p3"]

    def test_create_provider_from_env_modes(self, monkeypatch):
        monkeypatch.delenv("FINQA_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("FINQA_LLM_BASE_URL", raising=False)
        monkeypatch.delenv("FINQA_LLM_MODEL", raising=False)
        assert isinstance(create_provider_from_env(), LocalLoRAProvider)

        monkeypatch.setenv("FINQA_LLM_PROVIDER", "mock")
        assert isinstance(create_provider_from_env(), MockProvider)

        monkeypatch.setenv("FINQA_LLM_PROVIDER", "openai")
        monkeypatch.setenv("FINQA_LLM_BASE_URL", "http://localhost:11434/v1")
        monkeypatch.setenv("FINQA_LLM_MODEL", "llama3.1:8b")
        provider = create_provider_from_env()
        assert isinstance(provider, OpenAICompatibleProvider)
        assert provider.model == "llama3.1:8b"
        assert provider.base_url == "http://localhost:11434/v1"

    def test_create_provider_rejects_unknown(self, monkeypatch):
        monkeypatch.setenv("FINQA_LLM_PROVIDER", "mystery_cloud")
        with pytest.raises(ValueError, match="Unknown FINQA_LLM_PROVIDER"):
            create_provider_from_env()

    def test_graph_runs_with_registered_mock_provider_zero_gpu(self):
        chunk = IndexedChunk(
            chunk_id="chk_abbvie23",
            content="AbbVie declared dividends of $10,647 million in fiscal 2023.",
            metadata={"company": "AbbVie", "fiscal_year": 2023, "filing_section": "cash_flows"},
        )
        bm25 = BM25Index([chunk])
        payload = json.dumps({
            "answer": "AbbVie declared dividends of $10,647 million in 2023.",
            "citations": [{
                "chunk_id": "chk_abbvie23",
                "quote": "AbbVie declared dividends of $10,647 million in fiscal 2023.",
                "company": "AbbVie",
                "fiscal_year": 2023,
            }],
            "abstained": False,
        })
        resources.register("bm25_index", bm25)
        resources.register("llm_provider", MockProvider(responses=[payload]))
        try:
            final = compile_graph().invoke(
                make_initial_state("What dividends did AbbVie declare in 2023?"),
            )
            assert resources.is_loaded() is True
            assert final["grounded"] is True
            assert final["abstained"] is False
            assert final["retrieval_mode"] == "bm25_only"
            assert final["citation_verification"]["passed"] is True
            assert len(final["citations"]) == 1
        finally:
            resources.clear()


# ── Hybrid Retrieval & Metadata Tests ───────────────────────────────────────


class TestHybridRetrieval:
    def test_extract_chunk_metadata(self):
        meta = extract_chunk_metadata(
            "Total net revenue in fiscal 2023 was $58,048 million.",
            source_question="What was AbbVie revenue in 2023?",
            index=0,
        )
        assert meta["chunk_id"].startswith("chk_")
        assert meta["company"] == "AbbVie"
        assert meta["fiscal_year"] == 2023
        assert meta["filing_section"] == "income_statement"

    def test_bm25_jsonl_round_trip_and_filter(self, tmp_path):
        chunks = [
            IndexedChunk(
                chunk_id="chk_a",
                content="AbbVie declared dividends of $10,647 million in 2023.",
                metadata={"chunk_id": "chk_a", "company": "AbbVie", "fiscal_year": 2023},
            ),
            IndexedChunk(
                chunk_id="chk_b",
                content="FedEx operating income reached $5,200 million in 2022.",
                metadata={"chunk_id": "chk_b", "company": "FedEx", "fiscal_year": 2022},
            ),
        ]
        path = tmp_path / "chunks.jsonl"
        save_chunks_jsonl(chunks, path)
        loaded = BM25Index.from_jsonl(path)
        assert loaded.known_companies() == frozenset({"abbvie", "fedex"})
        results = loaded.search("dividends income", k=2, filters={"company": "FedEx"})
        assert [c.chunk_id for c in results] == ["chk_b"]

    def test_rrf_combines_and_breaks_ties_deterministically(self):
        c1 = IndexedChunk("chk_1", "one", {})
        c2 = IndexedChunk("chk_2", "two", {})
        c3 = IndexedChunk("chk_3", "three", {})
        fused = reciprocal_rank_fusion([c1, c2], [c2, c3], k=3)
        assert fused[0].chunk_id == "chk_2"
        assert fused[0].dense_rank == 2
        assert fused[0].bm25_rank == 1
        assert [f.chunk_id for f in fused[1:]] == ["chk_1", "chk_3"]

    def test_hybrid_retriever_uses_both_sources(self):
        c1 = IndexedChunk("chk_dense", "Total revenue was $10 billion.", {"chunk_id": "chk_dense"})
        c2 = IndexedChunk(
            "chk_lex",
            "Ticker ABBV reported $10 billion revenue.",
            {"chunk_id": "chk_lex"},
        )
        doc = MagicMock()
        doc.page_content = c1.content
        doc.metadata = {"chunk_id": "chk_dense"}
        db = MagicMock()
        db.similarity_search.return_value = [doc]

        retriever = HybridRetriever(vectordb=db, bm25_index=BM25Index([c1, c2]))
        ranked = retriever.retrieve("Ticker ABBV revenue", k=2)
        assert {r.chunk_id for r in ranked} == {"chk_dense", "chk_lex"}
        assert all(r.retrieval_method == "hybrid_rrf" for r in ranked)


# ── Citation Verification Tests ─────────────────────────────────────────────


class TestCitations:
    CHUNK: ClassVar[dict[str, Any]] = {
        "chunk_id": "chk_abbv23",
        "content": "AbbVie declared dividends of $10,647 million in fiscal 2023.",
        "company": "AbbVie",
        "fiscal_year": 2023,
    }

    def test_parse_fenced_json_and_plain_fallback(self):
        raw = '```json\n{"answer": "It was $10.", "citations": [], "abstained": false}\n```'
        parsed = parse_structured_answer(raw)
        assert parsed is not None
        assert parsed.answer == "It was $10."
        assert parse_structured_answer("Plain text answer") is None

    def test_accepts_valid_verbatim_citation(self):
        ver = verify_citations(
            question="What dividends did AbbVie declare in 2023?",
            answer="AbbVie declared dividends of $10,647 million in 2023.",
            citations=[Citation("chk_abbv23", "dividends of $10,647 million", "AbbVie", 2023)],
            retrieved_chunks=[self.CHUNK],
        )
        assert ver.passed is True
        assert ver.issues == []

    def test_rejects_forged_chunk_id(self):
        ver = verify_citations(
            question="What dividends did AbbVie declare in 2023?",
            answer="$10,647 million",
            citations=[Citation("chk_fake", "dividends of $10,647 million")],
            retrieved_chunks=[self.CHUNK],
        )
        assert ver.passed is False
        assert "forged" in ver.issues[0]

    def test_rejects_non_verbatim_quote(self):
        ver = verify_citations(
            question="What dividends did AbbVie declare in 2023?",
            answer="$10,647 million",
            citations=[Citation("chk_abbv23", "dividends totaled $10,647 million")],
            retrieved_chunks=[self.CHUNK],
        )
        assert ver.passed is False
        assert "verbatim" in ver.issues[0]

    def test_rejects_number_missing_from_quote(self):
        ver = verify_citations(
            question="What dividends did AbbVie declare in 2023?",
            answer="Dividends were $99,999 million.",
            citations=[Citation("chk_abbv23", "AbbVie declared dividends of $10,647 million")],
            retrieved_chunks=[self.CHUNK],
        )
        assert ver.passed is False
        assert "99999" in ver.issues[0]

    def test_allows_calculator_computed_number(self):
        ver = verify_citations(
            question="How much did dividends increase in 2023?",
            answer="Dividends increased by $500 million (to $10,647 million).",
            citations=[Citation("chk_abbv23", "dividends of $10,647 million")],
            retrieved_chunks=[self.CHUNK],
            calculation="10647 - 10147 = 500",
        )
        assert ver.passed is True
