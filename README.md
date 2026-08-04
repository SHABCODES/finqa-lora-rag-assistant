# Financial Q&A Assistant — LoRA Fine-Tuning + RAG + Groundedness Eval

A domain-specific financial Q&A system that fine-tunes an open LLM on real SEC 10-K
data, wraps it in retrieval-augmented generation, and audits its own output for
hallucination before returning an answer — deployed behind a FastAPI service.

## Why this project exists

Built specifically to close a gap: prior work (Intelligent Form Agent, ETL pipeline)
demonstrated RAG, agentic orchestration, and production data engineering, but not
actual model fine-tuning. RAG and fine-tuning are different skills. This project adds
the missing one, using the same engineering standards as the earlier work — real
messy data, an honest before/after metric, and no unverified claims.

## What it demonstrates

| Skill | Where |
|---|---|
| LoRA/PEFT fine-tuning of an open LLM | `notebooks/finqa_lora_finetuning.ipynb`, sections 5–6 |
| Data cleaning on real, messy filing text | section 3 — explicit issue counts (nulls, dupes, length outliers) logged before/after |
| Research & experimentation / before-after validation | section 4 vs 6 — same eval set, same scorer, measured delta |
| RAG framework customization | section 7 — LangChain + ChromaDB, same stack as Intelligent Form Agent |
| Output evaluation for hallucination/groundedness | section 8 — programmatic groundedness check + adversarial abstention test |
| Production deployment | `api/main.py` — FastAPI, Docker, same pattern as prior projects |

## Honest scope notes

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`, chosen for feasibility on a free Colab T4 —
  not a claim of production-scale model training.
- Accuracy scoring uses an auditable rule-based scorer (numeric match + token overlap),
  not an LLM-judge, so the number is reproducible and inspectable, not a black box.
- Groundedness checking is a heuristic (does the answer's content appear in the
  retrieved context), not a trained NLI/entailment model — documented as a known
  simplification, with the actual scoring logic visible in both the notebook and
  `api/main.py` so it can be examined in an interview.
- Run the notebook and fill in `docs/results.md` with your actual measured numbers
  before using this in an application — do not use the placeholder table as-is.

## Structure

```
finqa-assistant/
├── notebooks/
│   └── finqa_lora_finetuning.ipynb   # data prep -> fine-tune -> eval -> RAG -> groundedness (run in Colab, T4 GPU)
├── api/
│   └── main.py                       # FastAPI service: loads adapter + Chroma store, serves /answer
├── requirements.txt
├── Dockerfile
└── README.md
```

## Running

1. Open `notebooks/finqa_lora_finetuning.ipynb` in Google Colab (Runtime → T4 GPU).
2. Run all cells top to bottom (~30–45 min, most of it is the training step in section 5).
3. Download `finqa-lora-adapter-v2/` and `chroma_finqa/` from the notebook's output and
   place them under `./artifacts/` locally.
4. `pip install -r requirements.txt && uvicorn api.main:app --reload`
5. `POST /answer {"question": "..."}` — returns the answer, retrieved source chunks,
   and a `grounded` / `abstained` flag.

## Results

See `eval_comparison.json` and `groundedness_eval.json` (produced by the notebook) for
the actual measured baseline-vs-fine-tuned accuracy and hallucination rate — these are
the numbers to quote, not estimates.
