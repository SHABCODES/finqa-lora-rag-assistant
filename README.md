# Financial Q&A Assistant — Multi-Agent LangGraph System

A multi-agent financial Q&A system built with **LangGraph**, featuring
a LoRA-fine-tuned LLM, RAG retrieval, an MCP tool server, groundedness evaluation with retry
loops, role-based access control, prompt injection defense, and streaming responses —
deployed behind a FastAPI service with structured observability.

## Architecture

```mermaid
graph TD
    USER["🧑 User Request"] --> AUTH["🔐 Auth + Guardrails"]
    AUTH --> R["🔍 Retriever Agent"]
    R -->|context chunks| A["📊 Analyst Agent"]
    MCP["🔌 MCP Server"] --> T1["🧮 Calculator Tool"]
    MCP --> T2["🔎 Cross-Check Tool"]
    MCP --> T3["📄 Filing Search"]
    A -->|answer| C["✅ Critic Agent"]
    C -->|"grounded ✓"| OUT["📤 Response"]
    C -->|"not grounded, retry < 2"| A
    C -->|"not grounded, retry ≥ 2"| F["🚫 Fallback (Abstain)"]
    F --> OUT

    style AUTH fill:#4a90d9,stroke:#2d5f8a,color:#fff
    style R fill:#6bc5a0,stroke:#3d8b6e,color:#fff
    style A fill:#f5a623,stroke:#c47d1a,color:#fff
    style C fill:#e74c3c,stroke:#a93226,color:#fff
    style F fill:#95a5a6,stroke:#7f8c8d,color:#fff
    style T1 fill:#9b59b6,stroke:#7d3c98,color:#fff
    style T2 fill:#9b59b6,stroke:#7d3c98,color:#fff
```

**Key architectural decision**: The groundedness check is not a post-hoc filter — it's an
**orchestration decision** in the LangGraph. The Critic node can loop the Analyst back for
a re-answer with stricter instructions, or force abstention after exhausting retries. This
is real multi-agent orchestration, not a linear pipeline.

## What it demonstrates

| Capability | Implementation | Where |
|---|---|---|
| **Multi-agent orchestration** | LangGraph StateGraph with conditional edges, retry loops | `agents/graph.py`, `agents/nodes/` |
| **Tools over MCP** | Arithmetic-only calculator and evidence retrieval, called by the Analyst and also exposed over MCP with filing search | `agents/tools/` |
| **Agent templates / marketplace** | Parameterized graph pattern (FinQA + Requirements Triage) | `templates/` |
| **Role-based access control** | Config-driven RBAC with per-role system prompts + groundedness thresholds | `middleware/guardrails.py`, `config/roles.yaml` |
| **Prompt injection defense** | 12-pattern regex detection + sandwich prompt structure | `middleware/guardrails.py` |
| **API authentication** | SHA-256 hashed API keys mapped to roles | `middleware/auth.py`, `config/api_keys.yaml` |
| **Streaming responses** | SSE endpoint with per-node progress events | `api/main.py` `/answer/stream` |
| **Observability / tracing** | Structured per-node traces (timing, status, tool calls) in every response | `agents/tracing.py` |
| **Graceful degradation** | Missing model/vectordb → degraded mode, not crash | `agents/nodes/retriever.py`, `api/main.py` |
| **LoRA fine-tuning** | PEFT/LoRA on Qwen2.5-1.5B-Instruct over SEC 10-K data | `notebooks/finqa_lora_finetuning.ipynb` |
| **RAG** | LangChain + ChromaDB similarity search | `agents/nodes/retriever.py` |
| **Groundedness evaluation** | Rule-based scorer (numeric match + token overlap) | `agents/scoring.py` |
| **Agent Spec interoperability** | Portable JSON spec documenting graph, tools, roles | `agent_spec.json` |
| **CI/CD** | GitHub Actions — tests, linting, type checking, config validation | `.github/workflows/ci.yml` |
| **Packaging** | FastAPI + Docker with volume-mounted artifacts | `Dockerfile` |

## Agent Templates (Marketplace Pattern)

The orchestration graph is parameterized — the same Retriever → Analyst → Critic topology
serves different domains by swapping configuration (system prompt, tools, groundedness
criteria). This demonstrates the "agent marketplace" concept:

| Template | Domain | Status | Tools |
|---|---|---|---|
| `financial_qa` | Finance (SEC 10-K analysis) | Working template | None called by the graph yet |
| `requirements_triage` | Engineering (requirements analysis) | Stub/Demo | — |

Templates are registered in `templates/__init__.py` and listed via `GET /templates`.

## Agent Spec & Interoperability

The `agent_spec.json` file is a portable specification describing the full agent graph:
nodes, conditional edges, tool schemas, role definitions, and API endpoints. This format
is designed to be compatible with emerging standards like
[Google Agent Spec](https://github.com/google/agent-spec) for cross-framework interoperability.

Served at runtime via `GET /agent-spec`.

## Structure

```
finqa-assistant/
├── agents/                          # Multi-agent orchestration core
│   ├── graph.py                     # LangGraph StateGraph + conditional edges
│   ├── state.py                     # AgentState TypedDict + constants
│   ├── scoring.py                   # Groundedness scoring (pure functions)
│   ├── resources.py                 # Global resource registry
│   ├── tracing.py                   # Per-node structured tracing
│   ├── nodes/
│   │   ├── retriever.py             # Retriever agent
│   │   ├── analyst.py               # Analyst agent (calls calculator and cross-check)
│   │   └── critic.py                # Critic agent (orchestration decisions)
│   └── tools/
│       ├── calculator.py            # Safe arithmetic via AST parsing
│       └── cross_check.py           # Evidence cross-checking
├── templates/                       # Agent marketplace pattern
│   ├── __init__.py                  # Template registry
│   ├── financial_qa.py              # FinQA template config
│   └── requirements_triage.py      # Stub template (reusability demo)
├── middleware/                      # Security + access control
│   ├── guardrails.py                # RBAC + prompt injection defense
│   └── auth.py                      # API key authentication
├── config/
│   ├── roles.yaml                   # Role definitions (prompts, thresholds, blocked patterns)
│   └── api_keys.yaml               # API key → role mapping
├── api/
│   ├── main.py                      # FastAPI service (graph integration, streaming, auth)
│   └── test_scoring.py              # Original scoring tests (preserved)
├── tests/
│   ├── test_graph.py                # Graph orchestration tests (mock-based)
│   ├── test_guardrails.py           # RBAC + injection tests
│   ├── test_tools.py                # Calculator + cross-check tests
│   ├── test_mcp_server.py           # MCP client-server tests
│   ├── test_tool_use.py             # Analyst tool-call tests
│   └── test_auth.py                 # Authentication tests
├── scripts/
│   ├── build_index.py               # Builds the Chroma store
│   └── evaluate_pipeline.py         # Full-pipeline evaluation
├── notebooks/
│   └── finqa_lora_finetuning.ipynb  # Data prep → fine-tune → eval → RAG
├── docs/
│   ├── results.md                   # Measured results and limits
│   ├── eval_comparison.json         # Baseline vs fine-tuned accuracy
│   └── groundedness_eval.json       # Hallucination rate evaluation
├── .github/workflows/ci.yml        # CI pipeline (tests, lint, type check)
├── agent_spec.json                  # Portable agent specification
├── requirements.txt
├── Dockerfile
└── README.md
```

## MCP server

`mcp_server/` exposes the tools over the Model Context Protocol.

| Tool | Does | analyst | auditor | public |
|---|---|---|---|---|
| `search_filings` | Returns the closest filing excerpts | yes | yes | yes |
| `calculate` | Arithmetic only | yes | yes | yes |
| `cross_check` | Evidence lookup for a claim | yes | yes | no |

Every call needs an API key. Search queries and claims also pass the prompt injection and
role guardrails.

```bash
# stdio, for a local MCP client
FINQA_API_KEY=analyst-dev-key python -m mcp_server

# streamable HTTP at http://127.0.0.1:8001/mcp (send Authorization: Bearer <key>)
python -m mcp_server --transport http
```

Client configuration for stdio (set `cwd` to this folder if your client supports it):

```json
{"mcpServers": {"finqa": {"command": "python", "args": ["-m", "mcp_server"],
  "cwd": "/path/to/finqa", "env": {"FINQA_API_KEY": "analyst-dev-key"}}}}
```

The search tools need `artifacts/chroma_finqa/` from the notebook. The development keys are
public, so replace them before exposing the server beyond your machine. TLS, rate limiting and
key rotation are not implemented.

## Running

### Prerequisites
1. Run `notebooks/finqa_lora_finetuning.ipynb` in Google Colab (T4 GPU, ~30–45 min)
2. Download `finqa-lora-adapter-v2/` and `chroma_finqa/` → place under `./artifacts/`

### Local
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

### How the Analyst uses tools

- **Calculator:** for arithmetic questions, the model proposes an expression. It runs only if
  every figure in it appears in the retrieved text. This does not check that the model chose
  the right figures.
- **Company check:** before generating, the Analyst refuses a question whose capitalised names
  appear nowhere in the index. It is a heuristic, not entity recognition.
- **Verifier (off by default):** start the API with `FINQA_VERIFY=1` and the model is also asked
  whether the excerpts state what was asked. Compare with `evaluate_pipeline.py --set fresh`.
- **Cross-check:** when the Critic rejects an answer, the Analyst searches for evidence on it
  before retrying. Roles without `cross_check` in `config/roles.yaml` skip this.

### Build the index and evaluate

Put the adapter in `artifacts/finqa-lora-adapter-v2/`, then:

```bash
pip install -r requirements-data.txt
python scripts/build_index.py
uvicorn api.main:app --port 8000          # leave running
python scripts/evaluate_pipeline.py       # in a second terminal
```

The evaluation writes `docs/pipeline_eval_after.json`.

### Docker
```bash
docker build -t finqa-assistant .
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  finqa-assistant
```

### API Examples

```bash
# Synchronous answer (default analyst role, no auth in dev mode)
curl -X POST http://localhost:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the total revenue in 2023?"}'

# With authentication
curl -X POST http://localhost:8000/answer \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer analyst-dev-key" \
  -d '{"question": "What was the total revenue in 2023?"}'

# Streaming (SSE — per-node progress)
curl -N -X POST http://localhost:8000/answer/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How much did revenue change year over year?"}'

# List available templates
curl http://localhost:8000/templates

# Get agent specification
curl http://localhost:8000/agent-spec

# Health check
curl http://localhost:8000/health
```

### Tests (no GPU required)
```bash
# Full suite
python -m pytest -v

# Individual suites
python -m pytest api/test_scoring.py -v      # scoring logic
python -m pytest tests/test_graph.py -v      # graph orchestration
python -m pytest tests/test_guardrails.py -v # RBAC + injection defense
python -m pytest tests/test_tools.py -v      # calculator + cross-check
python -m pytest tests/test_auth.py -v       # authentication
```

## Honest scope notes

- **Base model**: `Qwen/Qwen2.5-1.5B-Instruct`, chosen for feasibility on a free Colab T4 —
  not a claim of production-scale model training.
- **Fine-tuning result**: no clear accuracy gain over the base model across two runs
  (68.3% and 73.3% against 71.7%, 60 questions).
- **Groundedness scoring** uses an auditable rule-based scorer (numeric match + token overlap),
  not an LLM-judge, so the number is reproducible and inspectable.
- **Made-up answers**: in the full-pipeline run, 7 of 15 questions about companies outside the
  index got an invented figure. See `docs/results.md`.
- **Requirements Triage template** is intentionally a stub — it demonstrates the template
  pattern, not a second production system.
- **Agent Spec** is a self-describing JSON export, not a full implementation of the
  Google Agent Spec standard — noted as an interoperability signal.

## Results

See [`docs/results.md`](docs/results.md) for the full-pipeline evaluation and the base vs
LoRA comparison. Raw data is in `docs/*.json`.
