"""
Financial Q&A Assistant — API service

Serves a LoRA-fine-tuned Qwen2.5-1.5B-Instruct model behind a RAG layer
(LangChain + ChromaDB), grounded in SEC 10-K filing excerpts, with a
groundedness check applied to every response before it's returned.

Expects artifacts produced by notebooks/finqa_lora_finetuning.ipynb:
  - ./artifacts/finqa-lora-adapter-v2/   (LoRA weights + tokenizer)
  - ./artifacts/chroma_finqa/         (persisted Chroma vector store)

Run:
    uvicorn api.main:app --reload --port 8000
"""

import re
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("finqa-api")

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_PATH = Path("./artifacts/finqa-lora-adapter-v2")
CHROMA_PATH = Path("./artifacts/chroma_finqa")
ABSTAIN_PHRASE = "cannot find this in the provided context"

ml_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, adapter, and vector store once at startup — not per-request."""
    if not ADAPTER_PATH.exists():
        raise RuntimeError(
            f"Adapter not found at {ADAPTER_PATH}. Download it from the Colab notebook "
            "and place it there before starting the service."
        )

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

    logger.info("Loading Chroma vector store...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=str(CHROMA_PATH), embedding_function=embeddings)

    ml_state["model"] = model
    ml_state["tokenizer"] = tokenizer
    ml_state["vectordb"] = vectordb
    logger.info("Startup complete.")

    yield
    ml_state.clear()


app = FastAPI(
    title="Financial Q&A Assistant",
    description="LoRA fine-tuned LLM + RAG over SEC 10-K excerpts, with groundedness checking.",
    version="1.0.0",
    lifespan=lifespan,
)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class RetrievedChunk(BaseModel):
    content: str
    source_question: str | None = None


class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    grounded: bool
    abstained: bool


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[,$%]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_numbers(s: str) -> set:
    return set(re.findall(r"-?\d+\.?\d*", normalize(s)))


def groundedness_score(answer: str, context_text: str) -> bool:
    """Same rule-based check used in the eval harness — kept identical so the
    number this service reports matches the number in eval_comparison.json,
    rather than silently drifting from what was actually measured."""
    answer_nums = extract_numbers(answer)
    context_nums = extract_numbers(context_text)
    if answer_nums:
        return answer_nums.issubset(context_nums)
    a_tokens = set(normalize(answer).split()) - {
        "i", "cannot", "find", "this", "in", "the", "provided", "context"
    }
    c_tokens = set(normalize(context_text).split())
    if not a_tokens:
        return True
    overlap = len(a_tokens & c_tokens) / len(a_tokens)
    return overlap >= 0.5


@torch.no_grad()
def generate(prompt: str, max_new_tokens: int = 120) -> str:
    model = ml_state["model"]
    tokenizer = ml_state["tokenizer"]
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ml_state}


@app.post("/answer", response_model=AnswerResponse)
def answer_question(req: QuestionRequest):
    if "model" not in ml_state:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    vectordb = ml_state["vectordb"]
    retrieved = vectordb.similarity_search(req.question, k=req.top_k)
    if not retrieved:
        raise HTTPException(status_code=404, detail="No relevant filing excerpts found.")

    context_text = "\n\n---\n\n".join(d.page_content for d in retrieved)
    prompt = (
        "You are a financial analyst assistant. Answer the question using ONLY the "
        "provided filing excerpts. If the answer is not contained in them, say "
        f'"I {ABSTAIN_PHRASE}."\n\nContext:\n{context_text}\n\nQuestion: {req.question}'
    )

    answer_text = generate(prompt)
    abstained = ABSTAIN_PHRASE in answer_text.lower()
    grounded = True if abstained else groundedness_score(answer_text, context_text)

    return AnswerResponse(
        question=req.question,
        answer=answer_text,
        retrieved_chunks=[
            RetrievedChunk(
                content=d.page_content,
                source_question=d.metadata.get("source_question"),
            )
            for d in retrieved
        ],
        grounded=grounded,
        abstained=abstained,
    )
