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
