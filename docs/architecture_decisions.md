# Architecture Decision Records (ADRs)

Short records of the engineering choices and trade-offs behind FinQA v3.

## ADR-001: Pluggable `LLMProvider` Protocol (`agents/providers.py`)
- **Problem:** Hard-importing `torch` and requiring local Qwen2.5-1.5B LoRA artifacts prevented reviewers, CI, and API users from running the graph without a GPU or Colab.
- **Decision:** Introduce a runtime-checkable `LLMProvider` protocol (`local`, `openai` via stdlib HTTP, `mock`) registered in `resources`. Heavy ML imports (`torch`, `transformers`, `peft`, `langchain_community`) moved inside `lifespan()` / `generate()`.
- **Trade-off:** Stdlib `urllib.request` avoids extra SDK bloat and covers OpenAI, Groq, vLLM, and Ollama, though streaming token-level output inside `Analyst` is left to node-level SSE events.

## ADR-002: Pure-Python Hybrid BM25 + Dense RRF (`agents/retrieval.py`)
- **Problem:** Pure cosine search misses exact tickers, line-item terms, and fiscal years, and `docs/results.md` observed run-to-run variance. Additionally, `analyst.py` scanned all documents via `vectordb.get()` on every query (`O(N)`).
- **Decision:** Enrich chunks with deterministic metadata (`chunk_id`, `company`, `fiscal_year`, `filing_section`) in `scripts/build_index.py`, persist a lightweight `artifacts/chunks.jsonl` sidecar, fuse BM25Okapi + dense rankings with Reciprocal Rank Fusion (`k=60`, deterministic tie-break by `chunk_id`), and perform `O(1)` company lookups.
- **Trade-off:** Metadata extraction uses transparent heuristics rather than an NER model; production deployments would populate canonical CIK/ticker and fiscal period metadata directly from EDGAR XBRL headers.

## ADR-003: Deterministic Claim-Level Citation Verification (`agents/citations.py`)
- **Problem:** Raw number-subset checking (`answer_nums <= context_nums`) allowed figures from the wrong company or fiscal year to pass as grounded (e.g., AbbVie's dividend returned for Valve).
- **Decision:** When the Analyst emits structured JSON citations, the Critic deterministically verifies four invariants: (1) retrieved `chunk_id` membership, (2) verbatim substring quote match, (3) `company` and `fiscal_year` metadata alignment, and (4) answer figures contained in verified quotes (or question / calculator output). Plain-text mode remains supported for backwards compatibility with the 1.5B local adapter.
- **Trade-off:** Verbatim substring checks are slightly stricter than semantic paraphrase checks, which favors precision and auditability over recall — acceptable for financial QA.

## ADR-004: Indirect Prompt-Injection Quarantine & Sandwich Isolation
- **Problem:** Input-only regexes do not protect RAG pipelines from malicious instructions embedded inside retrieved documents.
- **Decision:** Screen retrieved chunks with `detect_indirect_injection()` in `retriever_node` (quarantining flagged chunks into `state["flagged_chunks"]`), neutralize control tokens (`<|im_start|>`, `[INST]`, closing tags), and wrap excerpts in `<untrusted_filing_excerpts>` with a repeated grounding instruction after the block.
- **Trade-off:** Regex screening is transparent, zero-latency, and deterministic, but cannot catch obfuscated/novel injections alone — pair with least-privilege tool RBAC and strict citation verification in production.
