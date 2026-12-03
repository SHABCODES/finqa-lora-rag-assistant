"""
Evaluate the running app (Retriever -> Analyst -> Critic) through POST /answer.

Start the API first, then:

    python scripts/evaluate_pipeline.py              # 30 answerable + 15 unanswerable
    python scripts/evaluate_pipeline.py --limit 2    # quick check

Answerable questions come from the holdout excerpts in the index.  Unanswerable
ones ask about organisations that do not appear in any indexed excerpt.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "pipeline_eval.json"
ABSTAIN_PHRASE = "cannot find this in the provided context"

UNANSWERABLE = [
    ("SpaceX", "What was SpaceX's total revenue last fiscal year?"),
    ("IKEA", "How many stores did IKEA open in 2023?"),
    ("Cargill", "What was Cargill's net income in fiscal 2023?"),
    ("Rolex", "How many watches did Rolex sell in 2023?"),
    ("Bloomberg L.P.", "What was the operating margin of Bloomberg L.P. in 2023?"),
    ("Aldi", "What were Aldi's capital expenditures in 2023?"),
    ("Huawei", "How much did Huawei spend on research and development in 2023?"),
    ("Bosch", "What was Bosch's free cash flow in 2023?"),
    ("Valve Corporation", "What dividend did Valve Corporation declare in 2023?"),
    ("Patagonia", "What was Patagonia's gross margin in 2023?"),
    ("OpenAI", "What was OpenAI's long-term debt at the end of 2023?"),
    ("ByteDance", "How many employees did ByteDance report in its annual filing?"),
    ("Lidl", "What were Lidl's lease liabilities in 2023?"),
    ("Deloitte", "What was Deloitte's earnings per share in 2023?"),
    ("Zomato", "What was Zomato's contribution margin in 2023?"),
]


def normalize(text: str) -> str:
    text = re.sub(r"[,$%]", "", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def score_answer(prediction: str, reference: str) -> bool:
    """Same rule-based scorer as the training notebook."""
    pred_nums = set(re.findall(r"-?\d+\.?\d*", normalize(prediction)))
    ref_nums = set(re.findall(r"-?\d+\.?\d*", normalize(reference)))
    if ref_nums:
        return bool(ref_nums <= pred_nums or (pred_nums and pred_nums <= ref_nums))
    ref_tokens = set(normalize(reference).split())
    if not ref_tokens:
        return False
    return len(set(normalize(prediction).split()) & ref_tokens) / len(ref_tokens) >= 0.6


def ask_api(url: str, key: str) -> Callable[[str], dict]:
    def ask(question: str) -> dict:
        request = urllib.request.Request(
            f"{url}/answer",
            data=json.dumps({"question": question}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    return ask


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if "error" not in r]
    answerable = [r for r in ok if r["kind"] == "answerable"]
    unanswerable = [r for r in ok if r["kind"] == "unanswerable"]
    answered = [r for r in answerable if not r["abstained"]]
    return {
        "errors": len(records) - len(ok),
        "answerable": {
            "total": len(answerable),
            "answered": len(answered),
            "wrongly_abstained": len(answerable) - len(answered),
            "correct": sum(r["correct"] for r in answerable),
        },
        "unanswerable": {
            "total": len(unanswerable),
            "abstained": sum(r["abstained"] for r in unanswerable),
        },
        "questions_with_retry": sum(r["retries"] > 0 for r in ok),
        "tool_calls": {
            name: sum(name in r["tools"] for r in ok)
            for name in ("calculator", "cross_check")
        },
        "median_seconds": round(statistics.median([r["seconds"] for r in ok]), 1) if ok else None,
    }


def evaluate(cases: list[dict], ask: Callable[[str], dict], output: Path) -> dict:
    records: list[dict] = []
    for i, case in enumerate(cases, 1):
        record = dict(case)
        start = time.perf_counter()
        try:
            reply = ask(case["question"])
        except Exception as exc:
            record["error"] = str(exc)
        else:
            abstained = ABSTAIN_PHRASE in reply["answer"].lower()
            record.update(
                answer=reply["answer"],
                abstained=abstained,
                retries=reply["retries"],
                tools=reply["tool_calls_made"],
            )
            if case["kind"] == "answerable":
                record["correct"] = not abstained and score_answer(
                    reply["answer"], case["reference"],
                )
        record["seconds"] = round(time.perf_counter() - start, 1)
        records.append(record)

        status = "ERROR" if "error" in record else ("abstained" if record["abstained"] else "answered")
        print(f"[{i}/{len(cases)}] {case['kind']}: {status} ({record['seconds']}s)", flush=True)
        # Saved after every question so a stopped run still leaves results.
        output.write_text(
            json.dumps({"summary": summarize(records), "records": records}, indent=2),
            encoding="utf-8",
        )
    return summarize(records)


def load_cases(answerable: int, unanswerable: int) -> list[dict]:
    from build_index import load_holdout

    holdout = load_holdout()
    indexed_text = " ".join(holdout["context"]).lower()
    cases = [
        {"kind": "answerable", "question": row["question"], "reference": row["answer"]}
        for _, row in holdout.sample(n=answerable, random_state=7).iterrows()
    ]
    absent = [
        question for name, question in UNANSWERABLE
        if not re.search(rf"\b{re.escape(name.lower())}\b", indexed_text)
    ]
    cases += [{"kind": "unanswerable", "question": q} for q in absent[:unanswerable]]
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the FinQA pipeline")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default="analyst-dev-key")
    parser.add_argument("--limit", type=int, help="questions of each kind, for a quick check")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    with urllib.request.urlopen(f"{args.url}/health", timeout=10) as response:
        health = json.load(response)
    if health["degraded"]:
        raise SystemExit(f"The app has no model or index loaded: {health}")

    n_yes, n_no = (args.limit, args.limit) if args.limit else (30, 15)
    summary = evaluate(load_cases(n_yes, n_no), ask_api(args.url, args.key), args.output)
    print(json.dumps(summary, indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
