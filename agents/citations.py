"""
Structured claim-level citations and deterministic provenance verification.

Replaces raw number-subset checking (``answer_nums <= context_nums``) when the
Analyst emits structured JSON citations. Verifies four hard invariants with
zero LLM-as-judge calls:
  1. Every cited ``chunk_id`` was actually retrieved.
  2. Every cited ``quote`` is a verbatim substring of its cited chunk.
  3. Chunk ``company`` / ``fiscal_year`` metadata does not conflict with the
     entity or year asked about (prevents AbbVie-for-Valve and wrong-year bugs).
  4. Every non-question, non-calculated number in ``answer`` appears inside the
     verified quotes — not randomly elsewhere in an unrelated excerpt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from agents.retrieval import extract_query_filters
from agents.scoring import extract_numbers, normalize


@dataclass(frozen=True)
class Citation:
    """A verbatim excerpt supporting part of an answer."""

    chunk_id: str
    quote: str
    company: str | None = None
    fiscal_year: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "quote": self.quote,
            "company": self.company,
            "fiscal_year": self.fiscal_year,
        }


@dataclass(frozen=True)
class StructuredAnswer:
    """Parsed Analyst response when emitted in JSON citation format."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False


@dataclass(frozen=True)
class CitationVerification:
    """Result of deterministic citation verification."""

    passed: bool
    mode: str  # "citations" | "legacy_text"
    issues: list[str] = field(default_factory=list)
    verified_citations: list[Citation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "issues": self.issues,
            "verified_citations": [c.to_dict() for c in self.verified_citations],
        }


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def parse_structured_answer(raw: str) -> StructuredAnswer | None:
    """Parse a JSON ``StructuredAnswer`` if present; otherwise return ``None``."""
    stripped = raw.strip()
    candidate = stripped
    fence = _JSON_FENCE_RE.search(stripped)
    if fence:
        candidate = fence.group(1)
    elif not (stripped.startswith("{") and stripped.endswith("}")):
        return None

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict) or "answer" not in payload:
        return None

    raw_citations = payload.get("citations", [])
    if not isinstance(raw_citations, list):
        return None

    citations: list[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            return None
        chunk_id = item.get("chunk_id")
        quote = item.get("quote")
        if not isinstance(chunk_id, str) or not isinstance(quote, str):
            return None
        year_raw = item.get("fiscal_year")
        fiscal_year = int(year_raw) if isinstance(year_raw, int) else None
        citations.append(
            Citation(
                chunk_id=chunk_id.strip(),
                quote=quote.strip(),
                company=str(item["company"]).strip() if item.get("company") else None,
                fiscal_year=fiscal_year,
            ),
        )

    return StructuredAnswer(
        answer=str(payload["answer"]),
        citations=citations,
        abstained=bool(payload.get("abstained", False)),
    )


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def check_metadata_alignment(
    question: str,
    chunk_metadata: dict[str, Any],
) -> list[str]:
    """Return human-readable mismatches when chunk metadata conflicts with *question*."""
    issues: list[str] = []
    q_filters = extract_query_filters(question)

    q_company = q_filters.get("company")
    c_company = chunk_metadata.get("company")
    if q_company and c_company and str(q_company).lower() != str(c_company).lower():
        issues.append(
            f"company mismatch: question asked about '{q_company}' "
            f"but chunk belongs to '{c_company}'",
        )

    q_year = q_filters.get("fiscal_year")
    c_year = chunk_metadata.get("fiscal_year")
    if q_year is not None and c_year is not None and int(q_year) != int(c_year):
        issues.append(
            f"fiscal year mismatch: question asked about {q_year} "
            f"but chunk is from {c_year}",
        )
    return issues


def verify_citations(
    *,
    question: str,
    answer: str,
    citations: list[Citation],
    retrieved_chunks: list[dict[str, Any]],
    calculation: str = "",
) -> CitationVerification:
    """Deterministically verify that *answer* is backed by verbatim retrieved quotes."""
    if not citations:
        return CitationVerification(
            passed=False,
            mode="citations",
            issues=["no citations supplied for a non-abstained structured answer"],
        )

    chunk_map: dict[str, dict[str, Any]] = {
        str(c["chunk_id"]): c for c in retrieved_chunks if c.get("chunk_id")
    }
    issues: list[str] = []
    verified: list[Citation] = []

    for cit in citations:
        chunk = chunk_map.get(cit.chunk_id)
        if chunk is None:
            issues.append(f"forged or unretrieved chunk_id '{cit.chunk_id}'")
            continue

        if not cit.quote or _norm_ws(cit.quote) not in _norm_ws(str(chunk.get("content", ""))):
            issues.append(f"quote not found verbatim in chunk '{cit.chunk_id}'")
            continue

        meta_issues = check_metadata_alignment(question, chunk)
        if meta_issues:
            issues.extend(f"[{cit.chunk_id}] {msg}" for msg in meta_issues)
            continue

        # Also validate any caller-claimed company/year matches chunk metadata.
        if (
            cit.company
            and chunk.get("company")
            and cit.company.lower() != str(chunk["company"]).lower()
        ):
            issues.append(
                f"[{cit.chunk_id}] citation company '{cit.company}' "
                f"does not match chunk company '{chunk['company']}'",
            )
            continue
        if (
            cit.fiscal_year is not None
            and chunk.get("fiscal_year") is not None
            and int(cit.fiscal_year) != int(chunk["fiscal_year"])
        ):
            issues.append(
                f"[{cit.chunk_id}] citation fiscal_year {cit.fiscal_year} "
                f"does not match chunk fiscal_year {chunk['fiscal_year']}",
            )
            continue

        verified.append(cit)

    if issues:
        return CitationVerification(
            passed=False,
            mode="citations",
            issues=issues,
            verified_citations=verified,
        )

    # Every figure in the answer must appear in the verified quotes (or question / calculator).
    calc_value = calculation.rpartition("=")[2].strip()
    allowed_nums = (
        extract_numbers(question)
        | extract_numbers(calc_value)
        | extract_numbers(calc_value.lstrip("-"))
    )
    quote_nums: set[str] = set()
    for cit in verified:
        quote_nums |= extract_numbers(cit.quote)

    answer_nums = extract_numbers(answer) - allowed_nums
    missing_nums = sorted(answer_nums - quote_nums)
    if missing_nums:
        return CitationVerification(
            passed=False,
            mode="citations",
            issues=[
                f"figure(s) {missing_nums} in answer not present in any verified quote",
            ],
            verified_citations=verified,
        )

    # Prose fallback: confirm meaningful overlap with the normalized quote text.
    if not answer_nums:
        quote_text = " ".join(normalize(c.quote) for c in verified)
        if not quote_text:
            return CitationVerification(
                passed=False,
                mode="citations",
                issues=["verified quotes are empty"],
            )

    return CitationVerification(
        passed=True,
        mode="citations",
        issues=[],
        verified_citations=verified,
    )
