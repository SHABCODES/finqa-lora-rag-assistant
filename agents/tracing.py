"""
Structured per-node tracing for observability.

Every graph node wraps its work in ``traced()`` which records timing, status,
and error details into the ``node_traces`` list on AgentState.  This data is
returned in the API response and emitted as structured logs — giving full
visibility into multi-agent execution without requiring an external tracing
backend.

For production use, set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY to
enable LangSmith tracing alongside this local tracing (LangGraph supports
both simultaneously).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator, MutableMapping
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger("finqa.tracing")


@contextmanager
def traced(
    node_name: str,
    state: MutableMapping[str, Any],
) -> Generator[dict[str, Any], None, None]:
    """Context manager that records a NodeTrace entry for a graph node.

    Usage inside a node function::

        def retriever_node(state: AgentState) -> dict:
            with traced("retriever", state) as trace:
                # ... do work ...
                trace["detail"] = f"found {n} chunks"
            return {... updates ...}

    The trace dict is appended to ``state["node_traces"]`` on exit,
    even if the node raises — in that case ``status`` is set to ``"error"``.
    """
    trace: dict[str, Any] = {
        "node": node_name,
        "status": "running",
        "duration_ms": 0.0,
        "detail": "",
        "tool_calls": [],
    }

    start = time.perf_counter()
    try:
        yield trace
        trace["status"] = "success"
    except Exception as exc:
        trace["status"] = "error"
        trace["detail"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        trace["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)

        # Append to the state's trace list
        traces = state.get("node_traces", [])
        traces.append(trace)
        state["node_traces"] = traces

        # Also emit as structured log
        logger.info(
            "node=%s status=%s duration_ms=%.2f detail=%s tools=%s",
            trace["node"],
            trace["status"],
            trace["duration_ms"],
            trace["detail"] or "-",
            trace["tool_calls"] or "-",
        )
