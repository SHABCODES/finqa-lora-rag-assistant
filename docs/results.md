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

## Re-run after the fixes, 4 December 2026

Changes: a company check that refuses questions whose capitalised names appear nowhere in
the index, and a fix so a sentence-ending period no longer counts as part of a number.
Raw output: `pipeline_eval_after.json`.

| Answerable questions (same 30) | Before | After |
|---|---|---|
| Marked correct by the script (fixed scorer) | 18 | 21 |
| Answered | 22 | 25 |
| Refused although answerable | 8 | 5 |

Hand check of the 25 answers: 22 correct, 2 partly, 1 wrong (one AI-assisted reading).

Five earlier refusals are now answered. The company check caused two new wrong refusals
(DaVita and General Motors), because the indexed excerpts do not use those names.
The other three refusals had the answer in the retrieved text but were rejected twice.

| Unanswerable questions | Refused |
|---|---|
| Original 15, companies not in the index | 15 of 15 |
| 10 new companies not in the index | 10 of 10 |
| Impossible questions about indexed companies | 3 of 7 |

**Read the first two rows with care.** The company check refuses names missing from the
index, and the script picks these questions by nearly the same rule, so these rows show the
check works as written, not that the model learned to refuse. The last row is the harder
test: 4 of 7 were answered, including "FedEx flew one Mars mission in 2023" and a GM
Financial liquidity figure ($29.9 billion) presented as pharmaceutical patent revenue.

Median time fell from 16.7 s to 9.6 s mostly because company-check refusals skip the model.

## Fresh questions, before and after, 4 December 2026

48 questions not used while designing any fix: 30 answerable holdout questions, 10 about
companies not in the index, and 8 impossible questions about indexed companies.
Raw output: `fresh_before.json`, `fresh_after.json`, `fresh_verify.json`.

"Before" is the published app. "Fixes" stops the Critic counting numbers copied from the
question and checks other words without punctuation. "Verifier" adds `FINQA_VERIFY=1`.

| | Before | Fixes | Fixes + verifier |
|---|---|---|---|
| Answerable, marked correct (of 30) | 23 | 23 | 23 |
| Answerable, answered | 27 | 27 | 26 |
| Companies not in the index, refused (of 10) | 10 | 10 | 10 |
| Impossible, indexed company, refused (of 8) | 1 | 6 | 8 |
| Median seconds per question | 14.3 | 17.2 | 22.5 |

Hand check of the verifier run's 26 answers: 23 correct, 2 partly, 1 wrong. Without the
verifier there were 27 answers: 23 correct, 2 partly, 2 wrong (one AI-assisted reading).
The verifier blocked three answers, all wrong, including "AbbVie earned $10,647 million
from hotel bookings" (the figure is its dividends). It blocked no correct answer here.

**Limits.** The fixes did not raise answerable accuracy. The impossible questions are only
8 and obviously absurd, so this says little about near misses such as a wrong year or a
similar metric. The verifier is the same 1.5B model judging itself, and stays off by default.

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

- Find why retrieval can differ between runs: one run missed the jet fuel passage that the
  next run retrieved. Approximate vector search is the suspect, not yet confirmed.
- Let the Critic accept simple derived figures. It rejected a correct jet fuel answer
  because the model added "30%" as the remainder of 70%.
- Replace the name heuristic with company metadata on each chunk, and filter retrieval by it.
- Check that a figure belongs to the company asked about, not only that it appears.
- Test the verifier on near-miss questions.
