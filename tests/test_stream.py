"""The streaming endpoint must run the graph once."""

import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from agents import resources
from agents.graph import compile_graph
from api import main


def test_stream_generates_once():
    doc = MagicMock()
    doc.page_content = "Revenue was $5 million."
    doc.metadata = {}
    db = MagicMock()
    db.similarity_search.return_value = [doc]
    resources.register("vectordb", db)
    main._compiled_graph = compile_graph()
    try:
        with patch("agents.nodes.analyst._generate", return_value="$5 million") as generate:
            response = TestClient(main.app).post(
                "/answer/stream",
                json={"question": "What was revenue?"},
                headers={"Authorization": "Bearer analyst-dev-key"},
            )
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
        assert events[-1]["node"] == "__complete__"
        assert events[-1]["answer"] == "$5 million"
        assert generate.call_count == 1
    finally:
        main._compiled_graph = None
        resources.clear()


def test_trace_ui_endpoint_serves_html():
    response = TestClient(main.app).get("/ui")
    assert response.status_code == 200
    assert "/answer/stream" in response.text
    assert "FinQA Live Trace Viewer" in response.text


def test_stream_includes_citations_and_retrieval_mode():
    from agents.providers import MockProvider
    from agents.retrieval import BM25Index, IndexedChunk

    chunk = IndexedChunk(
        chunk_id="chk_abbv23",
        content="AbbVie declared dividends of $10,647 million in fiscal 2023.",
        metadata={"chunk_id": "chk_abbv23", "company": "AbbVie", "fiscal_year": 2023},
    )
    payload = json.dumps({
        "answer": "AbbVie declared dividends of $10,647 million in 2023.",
        "citations": [{
            "chunk_id": "chk_abbv23",
            "quote": "AbbVie declared dividends of $10,647 million in fiscal 2023.",
            "company": "AbbVie",
            "fiscal_year": 2023,
        }],
    })
    resources.register("bm25_index", BM25Index([chunk]))
    resources.register("llm_provider", MockProvider(responses=[payload]))
    main._compiled_graph = compile_graph()
    try:
        response = TestClient(main.app).post(
            "/answer/stream",
            json={"question": "What dividends did AbbVie declare in 2023?"},
            headers={"Authorization": "Bearer analyst-dev-key"},
        )
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
        assert events[-1]["node"] == "__complete__"
        assert events[-1]["retrieval_mode"] == "bm25_only"
        assert events[-1]["citation_verification"]["passed"] is True
        assert events[-1]["citations"][0]["chunk_id"] == "chk_abbv23"
    finally:
        main._compiled_graph = None
        resources.clear()
