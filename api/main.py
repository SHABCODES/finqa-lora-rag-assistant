"""
Financial Q&A Assistant — Multi-Agent API Service.

Serves a pluggable LLM backend (local Qwen2.5-1.5B LoRA, any OpenAI-compatible
endpoint, or deterministic mock) behind a multi-agent LangGraph pipeline
(Retriever → Analyst → Critic) with:
  - Hybrid BM25 + dense vector retrieval with RRF fusion
  - Indirect prompt-injection screening & sandwich prompt isolation
  - Structured claim-level citations verified deterministically by the Critic
  - Tool calls (calculator, cross-check retrieval) & retry loops
  - Role-based access control, SSE streaming, and per-node tracing

Heavy ML libraries (``torch``, ``transformers``, ``peft``, ``langchain_community``)
are imported lazily inside ``lifespan()`` so the API starts quickly in API-only,
CI, or mock mode without requiring a GPU environment.

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from agents import resources
from agents.graph import compile_graph, make_initial_state
from agents.providers import LocalLoRAProvider, create_provider_from_env
from agents.retrieval import BM25Index
from middleware.auth import authenticate
from middleware.guardrails import validate_request
from templates import list_templates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("finqa-api")

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = Path("./artifacts/finqa-lora-adapter-v2")
CHROMA_PATH = Path("./artifacts/chroma_finqa")
CHUNKS_JSONL_PATH = Path("./artifacts/chunks.jsonl")
AGENT_SPEC_PATH = Path(__file__).resolve().parent.parent / "agent_spec.json"
UI_HTML_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"

# Compiled graph — built once at startup
_compiled_graph: Any = None


# ── Startup / Shutdown ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load retrieval indexes, configured LLM provider, and compile the graph."""
    global _compiled_graph

    # ── Load BM25 lexical + metadata sidecar (zero ML deps) ──────────────
    if CHUNKS_JSONL_PATH.exists():
        logger.info("Loading BM25 index from %s...", CHUNKS_JSONL_PATH)
        resources.register("bm25_index", BM25Index.from_jsonl(CHUNKS_JSONL_PATH))
    else:
        logger.info("BM25 sidecar not found at %s — dense-only fallback", CHUNKS_JSONL_PATH)

    # ── Load Chroma vector store (optional if BM25 sidecar present) ──────
    if CHROMA_PATH.exists():
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            from langchain_community.vectorstores import Chroma

            logger.info("Loading Chroma vector store...")
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
            )
            vectordb = Chroma(
                persist_directory=str(CHROMA_PATH),
                embedding_function=embeddings,
            )
            resources.register("vectordb", vectordb)
        except Exception as exc:
            logger.warning("Failed to load Chroma store: %s", exc)
    else:
        logger.warning(
            "Chroma store not found at %s — running without dense vector store",
            CHROMA_PATH,
        )

    # ── Configure LLM provider (local LoRA, OpenAI-compatible, or mock) ──
    provider = create_provider_from_env()
    if isinstance(provider, LocalLoRAProvider):
        if ADAPTER_PATH.exists():
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            logger.info("Loading base model in 4-bit...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            ) if torch.cuda.is_available() else None

            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto" if torch.cuda.is_available() else None,
            )

            logger.info("Attaching LoRA adapter...")
            model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
            model.eval()

            resources.register("model", model)
            resources.register("tokenizer", tokenizer)
            resources.register("llm_provider", provider)
        else:
            logger.warning(
                "LoRA adapter not found at %s — model unavailable (degraded mode)",
                ADAPTER_PATH,
            )
    else:
        logger.info("Using pluggable LLM provider: %s", provider.name)
        resources.register("llm_provider", provider)

    # ── Compile the orchestration graph ──────────────────────────────────
    _compiled_graph = compile_graph()
    logger.info("Agent graph compiled. Startup complete.")

    yield

    resources.clear()
    _compiled_graph = None


# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Financial Q&A Assistant — Multi-Agent",
    description=(
        "Multi-agent LangGraph pipeline: Hybrid Retriever → Analyst → "
        "Citation-Verifying Critic with pluggable LLM providers, "
        "indirect prompt-injection defense, RBAC, and SSE streaming."
    ),
    version="3.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ───────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    template: str = Field(default="financial_qa", description="Agent template to use")


class RetrievedChunk(BaseModel):
    chunk_id: str | None = None
    content: str
    source_question: str | None = None
    company: str | None = None
    fiscal_year: int | None = None
    filing_section: str | None = None
    rrf_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_method: str | None = None


class NodeTraceResponse(BaseModel):
    node: str
    status: str
    duration_ms: float
    detail: str
    tool_calls: list[str] = []


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citations: list[dict[str, Any]] = []
    citation_verification: dict[str, Any] | None = None
    retrieved_chunks: list[RetrievedChunk]
    retrieval_mode: str = "none"
    flagged_chunks: list[dict[str, Any]] = []
    grounded: bool
    abstained: bool
    role: str
    retries: int
    tool_calls_made: list[str]
    tool_results: list[str] = []
    rejected_answers: list[str] = []
    degraded: bool = False
    degraded_reason: str | None = None
    node_traces: list[NodeTraceResponse] = []


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/ui", include_in_schema=False)
def trace_ui():
    """Serve the zero-build single-page SSE live trace viewer."""
    if UI_HTML_PATH.exists():
        return FileResponse(UI_HTML_PATH, media_type="text/html")
    raise HTTPException(status_code=404, detail="Trace UI not found.")


@app.get("/health")
def health():
    """Health check with dependency and provider status."""
    provider = resources.get("llm_provider")
    return {
        "status": "ok",
        "model_loaded": resources.get("model") is not None,
        "llm_provider": provider.name if provider is not None else None,
        "llm_ready": provider is not None or resources.get("model") is not None,
        "vectordb_loaded": resources.get("vectordb") is not None,
        "bm25_loaded": resources.get("bm25_index") is not None,
        "hybrid_retrieval": (
            resources.get("vectordb") is not None and resources.get("bm25_index") is not None
        ),
        "graph_compiled": _compiled_graph is not None,
        "degraded": not resources.is_loaded(),
    }


@app.get("/templates")
def get_templates():
    """List available agent templates."""
    return {"templates": list_templates()}


@app.get("/agent-spec")
def get_agent_spec():
    """Serve the portable agent specification."""
    if AGENT_SPEC_PATH.exists():
        with open(AGENT_SPEC_PATH, encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Agent spec not found.")


@app.post("/answer", response_model=AnswerResponse)
def answer_question(
    req: QuestionRequest,
    role: str = Depends(authenticate),
):
    """Run the multi-agent graph and return the final answer with provenance."""
    if _compiled_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not ready.")

    role_config = validate_request(req.question, role)

    initial_state = make_initial_state(
        question=req.question,
        role=role,
        top_k=req.top_k,
        groundedness_threshold=role_config.get("groundedness_threshold", 0.5),
        system_prompt_prefix=role_config.get(
            "system_prompt_prefix",
            "You are a financial analyst assistant.",
        ),
    )

    try:
        final_state = _compiled_graph.invoke(initial_state)
    except Exception as exc:
        logger.error("Graph execution failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Agent graph execution failed: {exc}",
        ) from exc

    return AnswerResponse(
        question=req.question,
        answer=final_state.get("answer", ""),
        citations=final_state.get("citations", []),
        citation_verification=final_state.get("citation_verification"),
        retrieved_chunks=[
            RetrievedChunk(**chunk)
            for chunk in final_state.get("context_chunks", [])
        ],
        retrieval_mode=final_state.get("retrieval_mode", "none"),
        flagged_chunks=final_state.get("flagged_chunks", []),
        grounded=final_state.get("grounded", False),
        abstained=final_state.get("abstained", False),
        role=role,
        retries=final_state.get("retries", 0),
        tool_calls_made=final_state.get("tool_calls_made", []),
        tool_results=final_state.get("tool_results", []),
        rejected_answers=final_state.get("rejected_answers", []),
        degraded=final_state.get("degraded", False),
        degraded_reason=final_state.get("degraded_reason"),
        node_traces=[
            NodeTraceResponse(**t)
            for t in final_state.get("node_traces", [])
        ],
    )


@app.post("/answer/stream")
async def answer_question_stream(
    req: QuestionRequest,
    role: str = Depends(authenticate),
):
    """Stream node-by-node progress as Server-Sent Events (SSE)."""
    if _compiled_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not ready.")

    role_config = validate_request(req.question, role)

    initial_state = make_initial_state(
        question=req.question,
        role=role,
        top_k=req.top_k,
        groundedness_threshold=role_config.get("groundedness_threshold", 0.5),
        system_prompt_prefix=role_config.get(
            "system_prompt_prefix",
            "You are a financial analyst assistant.",
        ),
    )

    async def event_generator():
        """Yield SSE events as the graph executes node by node."""
        try:
            final_state = initial_state
            for mode, step in _compiled_graph.stream(
                initial_state, stream_mode=["updates", "values"],
            ):
                if mode == "values":
                    final_state = step
                    continue
                for node_name, node_output in step.items():
                    traces = node_output.get("node_traces", [])
                    latest_trace = traces[-1] if traces else {}

                    event_data: dict[str, Any] = {
                        "node": node_name,
                        "status": latest_trace.get("status", "complete"),
                        "duration_ms": latest_trace.get("duration_ms", 0),
                        "detail": latest_trace.get("detail", ""),
                    }

                    if node_name == "retriever":
                        event_data["retrieval_mode"] = node_output.get("retrieval_mode", "none")
                        event_data["flagged_count"] = len(node_output.get("flagged_chunks", []))

                    if node_name == "analyst":
                        event_data["answer_preview"] = node_output.get("answer", "")[:200]
                        event_data["citation_count"] = len(node_output.get("citations", []))

                    if node_name == "critic":
                        event_data["grounded"] = node_output.get("grounded")
                        event_data["retries"] = node_output.get("retries", 0)
                        event_data["citation_verification"] = node_output.get(
                            "citation_verification",
                        )

                    yield f"data: {json.dumps(event_data)}\n\n"

            final_event = {
                "node": "__complete__",
                "status": "done",
                "answer": final_state.get("answer", ""),
                "citations": final_state.get("citations", []),
                "citation_verification": final_state.get("citation_verification"),
                "retrieval_mode": final_state.get("retrieval_mode", "none"),
                "flagged_chunks": final_state.get("flagged_chunks", []),
                "grounded": final_state.get("grounded", False),
                "abstained": final_state.get("abstained", False),
                "retries": final_state.get("retries", 0),
                "tool_calls_made": final_state.get("tool_calls_made", []),
            }
            yield f"data: {json.dumps(final_event)}\n\n"

        except Exception as exc:
            error_event = {
                "node": "__error__",
                "status": "error",
                "detail": str(exc),
            }
            yield f"data: {json.dumps(error_event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
