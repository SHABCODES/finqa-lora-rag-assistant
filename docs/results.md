# Results

## Full pipeline, 3 December 2026

Retriever, Analyst and Critic through `POST /answer`, run on a 4-core CPU Codespace
before the company check and period fix below. Raw output: `pipeline_eval_before.json`.

| Answerable questions (30) | Count |
|---|---|
| Marked correct by the script | 15 |
| Same answers, re-scored with the period bug fixed | 18 |
| Hand check against reference answers: correct / partly / wrong | 17 / 3 / 2 |
| Refused although answerable | 8 |

| Unanswerable questions (15, companies not in the index) | Count |
|---|---|
| Made-up figure | 7 |
| Exact refusal | 5 |
| Softer refusal, such as "did not disclose" | 3 |

Median time per question: 16.7 s. Retries on 15 of 45. Cross-check ran 15 times; the
calculator produced no usable result. The hand check is one AI-assisted reading, not an
independent grading.

**Why figures were made up:** the Critic only checks that each number appears in the
retrieved text, not that it belongs to the company asked about. Asked about Valve, the app
returned $10,647 million, which is AbbVie's dividend figure.

**Changes since that run (not yet re-measured):**
- A company check refuses questions whose capitalised names appear nowhere in the index.
  It does not stop mix-ups between two indexed companies, and may refuse some valid questions.
- A sentence-ending period no longer counts as part of a number.

## Base model vs LoRA, and single-agent RAG

| Metric | Run 1 (August) | Run 2 (2 December) |
|---|---|---|
| Base model accuracy (60 questions) | 71.7% | 71.7% |
| LoRA accuracy (60 questions) | 68.3% | 73.3% |
| Groundedness, answerable | 80.0% | 83.3% |
| Abstention, unanswerable | 0.0% | 0.0% |

LoRA showed no clear gain across the two runs: they land on either side of the base model.
Library versions differed between runs. Both used the notebook scorer, which has the
trailing-period bug, so treat the accuracy figures as approximate.

## Training setup

Qwen/Qwen2.5-1.5B-Instruct, LoRA (PEFT) r=16, alpha=32, dropout=0.0, lr=1e-4 with warmup,
5,848 SEC 10-K Q&A pairs (virattt/financial-qa-10K).

## Next steps

- Re-run the pipeline evaluation with the changes above.
- Check that a figure belongs to the company asked about, not only that it appears.
- Find out why 8 answerable questions were refused.
- Handle more phrasings of arithmetic questions.
