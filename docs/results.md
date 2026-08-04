# Results — final, confirmed numbers

| Metric | Value |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Fine-tuning method | LoRA (PEFT), r=16, alpha=32, dropout=0.0, 85 steps, lr=1e-4 w/ warmup |
| Training data | 5,848 real SEC 10-K Q&A pairs (virattt/financial-qa-10K) |
| Eval set size | 60 held-out questions |
| Baseline accuracy (pre-fine-tune) | 71.7% |
| Fine-tuned accuracy | 68.3% |
| Delta | -3.3 points |
| Groundedness rate (answerable questions) | 80.0% |
| Abstention rate (unanswerable questions) | 0.0% |
| Hallucination rate (unanswerable questions) | 100% |

## Honest interpretation

- **Fine-tuning did not improve accuracy** at this scale (85 steps, 1.5B model, single LoRA
  pass). This is a legitimate, explainable outcome — the base model was already strong via
  instruction-tuning, and light LoRA exposure on ~85 steps wasn't enough to move a strict
  accuracy metric. Not evidence of a bug; evidence that fine-tuning isn't always the right lever.
- **RAG + groundedness is the strongest result**: 80% of answers on real, answerable questions
  were verifiably grounded in the retrieved source text.
- **The hallucination rate (100%) is the most useful finding in the project.** Under adversarial
  testing (deliberately mismatched retrieval context), the model never once correctly abstained
  — it always generated a plausible-sounding but ungrounded answer instead. This is a real,
  common LLM failure mode and a legitimate finding, not a hidden flaw.

## What I'd do next (production readiness)

This is a working prototype, not a production system. If taking this further:
- Fix the abstention gap — few-shot examples of correct "I don't know" behavior in the prompt,
  or a confidence/groundedness threshold that blocks ungrounded answers before they're returned
- Add integration tests hitting the actual `/answer` endpoint, not just the scoring logic
- Add latency/cost benchmarking — critical for any bank-scale LLM deployment
- Add experiment tracking (e.g., MLflow) instead of a single comparison JSON
- Add monitoring/logging and basic auth/rate-limiting before considering any real deployment

## Interview talking points

- Why the fine-tuning delta is negative and why that's an honest, explainable result
- The specific groundedness-check methodology (numeric/token overlap against retrieved
  context) — auditable, not an LLM-judge black box
- The 100% hallucination finding and what you'd try next to fix it
- The debugging journey: found and fixed a T4-specific bf16 instability, a gradient-checkpointing
  + LoRA-dropout interaction bug, and a PEFT in-place weight-entanglement issue across
  training attempts — real infra debugging, not just running a tutorial

