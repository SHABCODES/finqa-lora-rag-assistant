"""
Financial Q&A Assistant — Multi-Agent API Service

Serves a LoRA-fine-tuned Qwen2.5-1.5B-Instruct model behind a multi-agent
LangGraph pipeline (Retriever → Analyst → Critic) with:
  - Tool calls (calculator, cross-check retrieval)
  - Retry loops for ungrounded answers
  - Role-based access control & prompt guardrails
  - Prompt injection defense
  - Streaming SSE endpoint for real-time node-by-node progress
  - Structured per-node tracing for observability
  - Graceful degradation when artifacts are unavailable

Expects artifacts produced by notebooks/finqa_lora_finetuning.ipynb:
  - ./artifacts/finqa-lora-adapter-v2/   (LoRA weights + tokenizer)
  - ./artifacts/chroma_finqa/            (persisted Chroma vector store)

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from agents import resources
from agents.graph import compile_graph, make_initial_state
from middleware.auth import authenticate
from middleware.guardrails import validate_request
from templates import list_templates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("finqa-api")

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = Path("./artifacts/finqa-lora-adapter-v2")
CHROMA_PATH = Path("./artifacts/chroma_finqa")
AGENT_SPEC_PATH = Path(__file__).resolve().parent.parent / "agent_spec.json"

# Compiled graph — built once at startup
_compiled_graph = None


# ── Startup / Shutdown ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, adapter, vector store, and compile the agent graph."""
    global _compiled_graph

    # ── Load vector store (required) ─────────────────────────────────────
    if CHROMA_PATH.exists():
        logger.info("Loading Chroma vector store...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        vectordb = Chroma(
            persist_directory=str(CHROMA_PATH),
            embedding_function=embeddings,
        )
        resources.register("vectordb", vectordb)
    else:
        logger.warning(
            "Chroma store not found at %s — running in degraded mode",
            CHROMA_PATH,
        )

    # ── Load model + adapter (graceful degradation if missing) ───────────
    if ADAPTER_PATH.exists():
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
    else:
        logger.warning(
            "LoRA adapter not found at %s — model unavailable (degraded mode)",
            ADAPTER_PATH,
        )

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
        "Multi-agent LangGraph pipeline: Retriever → Analyst → Critic "
        "with tool-calling, retry loops, role-based access, and streaming."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ───────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    template: str = Field(default="financial_qa", description="Agent template to use")


class RetrievedChunk(BaseModel):
    content: str
    source_question: str | None = None


class NodeTraceResponse(BaseModel):
    node: str
    status: str
    duration_ms: float
    detail: str
    tool_calls: list[str] = []


class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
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

@app.get("/health")
def health():
    """Health check with dependency status."""
    return {
        "status": "ok",
        "model_loaded": resources.get("model") is not None,
        "vectordb_loaded": resources.get("vectordb") is not None,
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
        with open(AGENT_SPEC_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Agent spec not found.")


@app.post("/answer", response_model=AnswerResponse)
def answer_question(
    req: QuestionRequest,
    role: str = Depends(authenticate),
):
    """Run the multi-agent graph and return the final answer.

    Authentication is handled by the ``authenticate`` dependency which
    extracts the role from the API key.  Guardrails validate the query
    against role-specific rules before the graph runs.
    """
    if _compiled_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not ready.")

    # ── Apply guardrails ─────────────────────────────────────────────────
    role_config = validate_request(req.question, role)

    # ── Build initial state with role-specific config ────────────────────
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

    # ── Run the graph ────────────────────────────────────────────────────
    try:
        final_state = _compiled_graph.invoke(initial_state)
    except Exception as exc:
        logger.error("Graph execution failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Agent graph execution failed: {exc}",
        )

    # ── Build response ───────────────────────────────────────────────────
    return AnswerResponse(
        question=req.question,
        answer=final_state.get("answer", ""),
        retrieved_chunks=[
            RetrievedChunk(**chunk)
            for chunk in final_state.get("context_chunks", [])
        ],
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
    """Stream node-by-node progress as Server-Sent Events (SSE).

    Each event is a JSON object with the node name, status, and any
    intermediate results.  The final event contains the complete answer.
    """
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
            # "updates" yields {node_name: state_update}; "values" yields the
            # full state, so the graph only has to run once.
            final_state = initial_state
            for mode, step in _compiled_graph.stream(
                initial_state, stream_mode=["updates", "values"],
            ):
                if mode == "values":
                    final_state = step
                    continue
                for node_name, node_output in step.items():
                    # Extract the latest trace for this node
                    traces = node_output.get("node_traces", [])
                    latest_trace = traces[-1] if traces else {}

                    event_data = {
                        "node": node_name,
                        "status": latest_trace.get("status", "complete"),
                        "duration_ms": latest_trace.get("duration_ms", 0),
                        "detail": latest_trace.get("detail", ""),
                    }

                    # Include answer preview after analyst node
                    if node_name == "analyst":
                        event_data["answer_preview"] = node_output.get("answer", "")[:200]

                    # Include grounded decision after critic node
                    if node_name == "critic":
                        event_data["grounded"] = node_output.get("grounded")
                        event_data["retries"] = node_output.get("retries", 0)

                    yield f"data: {json.dumps(event_data)}\n\n"

            # Final event with complete state
            final_event = {
                "node": "__complete__",
                "status": "done",
                "answer": final_state.get("answer", ""),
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
