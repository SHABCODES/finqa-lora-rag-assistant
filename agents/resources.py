"""
Global resource registry for ML artifacts loaded at startup.

The FastAPI lifespan handler registers model, tokenizer, and vectordb here;
graph nodes import and access them without coupling to the API layer.  In tests,
callers register mocks instead.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("finqa.resources")

_resources: dict[str, Any] = {}


def register(key: str, value: Any) -> None:
    """Store a resource (model, tokenizer, vectordb) by name."""
    _resources[key] = value
    logger.info("Registered resource: %s", key)


def get(key: str) -> Any:
    """Retrieve a registered resource.  Returns None if not found."""
    return _resources.get(key)


def require(key: str) -> Any:
    """Retrieve a resource or raise if missing — used by nodes that cannot
    function without a specific artifact."""
    value = _resources.get(key)
    if value is None:
        raise RuntimeError(
            f"Required resource '{key}' not registered. "
            f"Available: {list(_resources.keys())}"
        )
    return value


def is_loaded() -> bool:
    """True when an LLM backend and a retrieval store are both available."""
    has_llm = "model" in _resources or "llm_provider" in _resources
    has_store = "vectordb" in _resources or "bm25_index" in _resources
    return has_llm and has_store


def clear() -> None:
    """Drop all resources — called during shutdown."""
    _resources.clear()
    logger.info("All resources cleared.")
