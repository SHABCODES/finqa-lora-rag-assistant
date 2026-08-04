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

## Multi-agent evaluation (v2.0 additions)

The refactored multi-agent system introduces new evaluation dimensions beyond end-to-end
accuracy:

| Metric | Purpose | How to measure |
|---|---|---|
| **Critic value-add** | Does the retry loop actually improve answers? | Compare end-to-end accuracy with and without the Critic loop |
| **Retriever recall** | Of the known-relevant chunks, how many does the retriever find? | Run eval set, check if gold-standard chunks appear in retrieved results |
| **Tool utilization rate** | How often does the Analyst use calculator/cross-check? | Count `tool_calls_made` across the eval set |
| **Retry rate** | How often does the Critic reject the first answer? | Count responses where `retries > 0` |
| **Abstention improvement** | Does the retry → fallback path fix the 0% abstention rate? | Re-run the adversarial abstention test with the Critic loop |

> **Note**: These metrics require running the eval harness against the full multi-agent
> graph. The numbers above are from the v1.0 single-agent pipeline. Run the notebook
> and update this section with measured multi-agent results before quoting them.

## What I'd do next (production readiness)

This is a working prototype demonstrating multi-agent patterns, not a production system.
If taking this further:

### Model & Accuracy
- Fix the abstention gap — few-shot examples of correct "I don't know" behavior in the prompt,
  or a confidence/groundedness threshold that blocks ungrounded answers before they're returned
- Train longer (more than 85 steps) with a larger model to test whether LoRA can actually
  move the accuracy metric at scale
- Add experiment tracking (e.g., MLflow) instead of a single comparison JSON

### Multi-Agent
- Measure the Critic's actual value-add (retry loop effectiveness)
- Add a Planner agent that decomposes complex multi-part financial questions
- Implement agent-to-agent handoff for cross-domain queries (e.g., financial → legal)
- Add memory/state persistence across sessions

### Infrastructure
- Add integration tests hitting the actual `/answer` endpoint
- Add latency/cost benchmarking — critical for any bank-scale LLM deployment
- Deploy OpenTelemetry for distributed tracing (currently using local structured tracing)
- Add Prometheus metrics (latency histograms, error rates, tool utilization)
- Add rate limiting and request queuing
- Implement confidence scoring alongside groundedness

### Template Marketplace
- Build a template marketplace UI for browsing/configuring templates
- Add template versioning and A/B testing
- Implement Agent Spec compliance testing against the Google Agent Spec standard

## Interview talking points

- Why the fine-tuning delta is negative and why that's an honest, explainable result
- The specific groundedness-check methodology (numeric/token overlap against retrieved
  context) — auditable, not an LLM-judge black box
- The 100% hallucination finding and what you'd try next to fix it
- The debugging journey: found and fixed a T4-specific bf16 instability, a gradient-checkpointing
  + LoRA-dropout interaction bug, and a PEFT in-place weight-entanglement issue across
  training attempts — real infra debugging, not just running a tutorial
- **Multi-agent orchestration**: how the Critic-driven retry loop turns groundedness from a
  filter into an orchestration decision, and why that matters for production reliability
- **Tool-calling design**: why the calculator and cross-check tools exist (prevent hallucinated
  arithmetic, enable self-verification) and how they're integrated via LangChain's tool interface
- **Template pattern**: how the same graph topology serves different domains through config
  parameterization, and why that maps to the "agent marketplace" concept
- **Prompt injection defense**: the 12-pattern detection layer and why it matters for any
  LLM API exposed to untrusted input
