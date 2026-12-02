"""
Model Context Protocol server for the FinQA tools.

Tools: search_filings, calculate, cross_check.

Every tool call needs a valid API key.  The key maps to a role
(config/api_keys.yaml) and the role decides which tools it may call
(config/roles.yaml, ``allowed_tools``).

    stdio:  FINQA_API_KEY=<key> python -m mcp_server
    HTTP:   python -m mcp_server --transport http   (Authorization: Bearer <key>)
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import HTTPException
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from agents import resources
from agents.tools.calculator import calculator_tool
from agents.tools.cross_check import cross_check_tool
from middleware.auth import _hash_key, load_auth_config
from middleware.guardrails import load_roles_config, validate_request

logger = logging.getLogger("finqa.mcp")

CHROMA_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "chroma_finqa"
MAX_TEXT = 1000


def role_for_key(key: str | None) -> str | None:
    """Return the role for an API key, or None if the key is missing or unknown."""
    if not key:
        return None
    entry = load_auth_config().get("api_keys", {}).get(_hash_key(key))
    return entry.get("role") if entry else None


def _bearer(header: str | None) -> str | None:
    scheme, _, token = (header or "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


def authorize(ctx: Context, tool: str, text: str | None = None) -> str:
    """Authenticate the caller, check tool permission and run text guardrails."""
    request = ctx.request_context.request
    # HTTP callers must send their own key; the environment key is for stdio only.
    if request is not None:
        key = _bearer(request.headers.get("authorization"))
    else:
        key = os.environ.get("FINQA_API_KEY")

    role = role_for_key(key)
    if role is None:
        logger.warning("tool=%s outcome=unauthenticated", tool)
        raise ToolError("Authentication failed: missing or invalid API key.")

    if tool not in load_roles_config().get(role, {}).get("allowed_tools", []):
        logger.warning("tool=%s role=%s outcome=forbidden", tool, role)
        raise ToolError(f"Role '{role}' is not allowed to call '{tool}'.")

    if text is not None:
        try:
            validate_request(text, role)
        except HTTPException as exc:
            logger.warning("tool=%s role=%s outcome=blocked", tool, role)
            raise ToolError(str(exc.detail)) from exc

    logger.info("tool=%s role=%s outcome=allowed", tool, role)
    return role


def _checked(result: str) -> str:
    """Turn the tools' 'Error: ...' strings into MCP tool errors."""
    if result.startswith("Error:"):
        raise ToolError(result)
    return result


def build_server(host: str = "127.0.0.1", port: int = 8001) -> FastMCP:
    server = FastMCP("finqa", host=host, port=port, stateless_http=True)

    @server.tool()
    def search_filings(
        query: Annotated[str, Field(min_length=1, max_length=MAX_TEXT)],
        ctx: Context,
        top_k: Annotated[int, Field(ge=1, le=5)] = 3,
    ) -> list[str]:
        """Search the SEC 10-K filing excerpts and return the closest passages."""
        authorize(ctx, "search_filings", query)
        vectordb = resources.get("vectordb")
        if vectordb is None:
            raise ToolError("Vector store not available.")
        try:
            docs = vectordb.similarity_search(query, k=top_k)
        except Exception as exc:
            logger.error("Search failed: %s", exc)
            raise ToolError("Search failed.") from exc
        return [doc.page_content for doc in docs]

    @server.tool()
    def calculate(
        expression: Annotated[str, Field(min_length=1, max_length=200)],
        ctx: Context,
    ) -> str:
        """Evaluate arithmetic, for example '(2400 - 1900) / 1900 * 100'."""
        authorize(ctx, "calculate")
        return _checked(calculator_tool.invoke(expression))

    @server.tool()
    def cross_check(
        claim: Annotated[str, Field(min_length=1, max_length=MAX_TEXT)],
        ctx: Context,
    ) -> str:
        """Retrieve filing excerpts related to a claim so it can be verified."""
        authorize(ctx, "cross_check", claim)
        return _checked(cross_check_tool.invoke(claim))

    return server


class RequireAPIKey:
    """ASGI middleware: reject HTTP requests without a valid key with 401."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers: dict[bytes, bytes] = dict(scope["headers"])
            header = headers.get(b"authorization", b"").decode("latin-1")
            if role_for_key(_bearer(header)) is None:
                response = JSONResponse(
                    {"detail": "Missing or invalid API key."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def http_app(server: FastMCP) -> Any:
    return RequireAPIKey(server.streamable_http_app())


def load_vectordb() -> None:
    """Load the persisted Chroma store if the notebook artifacts are present."""
    if not CHROMA_PATH.exists():
        logger.warning("Chroma store not found at %s; search tools will fail", CHROMA_PATH)
        return
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    resources.register(
        "vectordb",
        Chroma(persist_directory=str(CHROMA_PATH), embedding_function=embeddings),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FinQA MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)  # logs go to stderr, not the stdio channel
    load_vectordb()
    server = build_server(args.host, args.port)

    if args.transport == "stdio":
        server.run("stdio")
    else:
        import uvicorn

        uvicorn.run(http_app(server), host=args.host, port=args.port)
