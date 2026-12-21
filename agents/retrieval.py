"""
Metadata-aware hybrid retrieval: BM25 + dense vector search with RRF fusion.

Addresses two documented failure modes from ``docs/results.md``:
  1. Pure dense search missing exact entities, fiscal years, and line items.
  2. ``O(N)`` full-corpus scans in ``analyst.py`` via ``vectordb.get()``.

Implemented with pure Python stdlib so hybrid retrieval, metadata extraction,
and deterministic tie-breaking run with zero extra ML dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.entity_check import question_names

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'&-][a-z0-9]+)*")
_YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")

_SECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "income_statement",
        re.compile(r"\b(revenue|net income|operating income|gross margin|eps)\b", re.I),
    ),
    (
        "balance_sheet",
        re.compile(
            r"\b(total assets|liabilities|equity|goodwill|cash and cash equivalents)\b",
            re.I,
        ),
    ),
    (
        "cash_flows",
        re.compile(r"\b(cash flow|operating activities|capital expenditure|dividend)\b", re.I),
    ),
    (
        "debt_leases",
        re.compile(r"\b(long-term debt|credit facility|lease liabilit|maturity)\b", re.I),
    ),
    ("risk_factors", re.compile(r"\b(risk factor|litigation|regulatory|uncertaint)\b", re.I)),
    ("segment_info", re.compile(r"\b(segment|geographic|division|business unit)\b", re.I)),
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving tickers and decimals."""
    return _TOKEN_RE.findall(text.lower())


def stable_chunk_id(text: str, source_question: str | None = None, index: int = 0) -> str:
    """Deterministic short identifier for a filing chunk."""
    digest = hashlib.sha256(
        f"{index}|{source_question or ''}|{text}".encode(),
    ).hexdigest()[:10]
    return f"chk_{digest}"


def extract_company(text: str, fallback_text: str = "") -> str | None:
    """Best-effort canonical company extraction from question/excerpt text."""
    for candidate in (text, fallback_text):
        names = question_names(candidate)
        if names:
            return names[0]
    return None


def extract_fiscal_year(text: str) -> int | None:
    """Extract the most prominent fiscal year (2000-2039) if present."""
    match = _YEAR_RE.search(text)
    return int(match.group(1)) if match else None


def extract_section(text: str) -> str:
    """Classify a 10-K excerpt into a coarse filing section label."""
    for section, pattern in _SECTION_PATTERNS:
        if pattern.search(text):
            return section
    return "general"


def extract_chunk_metadata(
    text: str,
    source_question: str | None = None,
    index: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build normalized metadata for indexing into ChromaDB and BM25."""
    extra = extra or {}
    company = extra.get("company") or extract_company(source_question or "", text)
    fiscal_year = extra.get("fiscal_year")
    if fiscal_year is None:
        fiscal_year = extract_fiscal_year(f"{source_question or ''} {text}")
    section = extra.get("filing_section") or extract_section(text)
    chunk_id = extra.get("chunk_id") or stable_chunk_id(text, source_question, index)

    metadata: dict[str, Any] = {
        "chunk_id": str(chunk_id),
        "filing_section": str(section),
    }
    if source_question is not None:
        metadata["source_question"] = source_question
    if company:
        metadata["company"] = str(company)
    if fiscal_year is not None:
        metadata["fiscal_year"] = int(fiscal_year)
    return metadata


def extract_query_filters(question: str) -> dict[str, Any]:
    """Infer structured metadata filters (``company``, ``fiscal_year``) from a question."""
    filters: dict[str, Any] = {}
    company = extract_company(question)
    if company:
        filters["company"] = company
    fiscal_year = extract_fiscal_year(question)
    if fiscal_year is not None:
        filters["fiscal_year"] = fiscal_year
    return filters


def metadata_matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Return True if *metadata* satisfies all key/value constraints in *filters*."""
    for key, expected in filters.items():
        actual = metadata.get(key)
        if actual is None:
            return False
        if isinstance(expected, str):
            if str(actual).lower() != expected.lower():
                return False
        elif actual != expected:
            return False
    return True


@dataclass(frozen=True)
class IndexedChunk:
    """A single filing chunk stored in the lexical/metadata index."""

    chunk_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedChunk:
    """A retrieved chunk annotated with rank fusion and provenance metadata."""

    chunk_id: str
    content: str
    metadata: dict[str, Any]
    rrf_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_method: str = "dense_only"

    def to_dict(self) -> dict[str, Any]:
        """Serialize for ``AgentState['context_chunks']`` and API responses."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "source_question": self.metadata.get("source_question"),
            "company": self.metadata.get("company"),
            "fiscal_year": self.metadata.get("fiscal_year"),
            "filing_section": self.metadata.get("filing_section"),
            "rrf_score": round(self.rrf_score, 6),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "retrieval_method": self.retrieval_method,
        }


class BM25Index:
    """Compact BM25Okapi lexical index with optional metadata filtering."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [tokenize(c.content) for c in self.chunks]
        self._doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )

        df: Counter[str] = Counter()
        for counts in self._doc_freqs:
            for term in counts:
                df[term] += 1
        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self._companies: frozenset[str] = frozenset(
            str(c.metadata["company"]).lower()
            for c in self.chunks
            if c.metadata.get("company")
        )

    @classmethod
    def from_jsonl(cls, path: Path) -> BM25Index:
        """Load indexed chunks from a JSONL sidecar file written by ``build_index.py``."""
        chunks: list[IndexedChunk] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                meta = row.get("metadata") or {}
                cid = str(
                    meta.get("chunk_id")
                    or row.get("chunk_id")
                    or stable_chunk_id(row["content"]),
                )
                meta.setdefault("chunk_id", cid)
                chunks.append(IndexedChunk(chunk_id=cid, content=row["content"], metadata=meta))
        return cls(chunks)

    def known_companies(self) -> frozenset[str]:
        """Return lowercase company names present in the metadata index."""
        return self._companies

    def search(
        self,
        query: str,
        k: int = 3,
        filters: dict[str, Any] | None = None,
    ) -> list[IndexedChunk]:
        """Return top-*k* chunks ranked by BM25Okapi with deterministic tie-breaking."""
        if not self.chunks or k <= 0:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, str, IndexedChunk]] = []
        for idx, chunk in enumerate(self.chunks):
            if filters and not metadata_matches(chunk.metadata, filters):
                continue
            dl = self._doc_lens[idx]
            if dl == 0 or self._avgdl == 0.0:
                continue
            tf_map = self._doc_freqs[idx]
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, chunk.chunk_id, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:k]]


def reciprocal_rank_fusion(
    dense_results: list[IndexedChunk],
    bm25_results: list[IndexedChunk],
    *,
    k: int = 3,
    rrf_k: int = 60,
    retrieval_method: str = "hybrid_rrf",
) -> list[RankedChunk]:
    """Fuse two ranked lists via Reciprocal Rank Fusion (RRF).

    Tie-breaking is deterministic by ``chunk_id``, preventing run-to-run drift
    when two passages share the same fused rank score.
    """
    by_id: dict[str, IndexedChunk] = {}
    scores: dict[str, float] = {}
    dense_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        by_id[chunk.chunk_id] = chunk
        dense_ranks[chunk.chunk_id] = rank
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, chunk in enumerate(bm25_results, start=1):
        by_id[chunk.chunk_id] = chunk
        bm25_ranks[chunk.chunk_id] = rank
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    ordered = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )[:k]

    return [
        RankedChunk(
            chunk_id=cid,
            content=by_id[cid].content,
            metadata=by_id[cid].metadata,
            rrf_score=score,
            dense_rank=dense_ranks.get(cid),
            bm25_rank=bm25_ranks.get(cid),
            retrieval_method=retrieval_method,
        )
        for cid, score in ordered
    ]


def _doc_to_indexed(doc: Any, fallback_index: int) -> IndexedChunk:
    """Convert a LangChain ``Document`` (or mock) into an ``IndexedChunk``."""
    content = str(doc.page_content)
    raw_meta = dict(getattr(doc, "metadata", None) or {})
    meta = extract_chunk_metadata(
        content,
        source_question=raw_meta.get("source_question"),
        index=fallback_index,
        extra=raw_meta,
    )
    return IndexedChunk(chunk_id=meta["chunk_id"], content=content, metadata=meta)


def _dense_search(
    vectordb: Any,
    query: str,
    k: int,
    filters: dict[str, Any] | None = None,
) -> list[IndexedChunk]:
    """Run vector similarity search with metadata filter when supported."""
    docs: list[Any]
    if filters:
        try:
            docs = vectordb.similarity_search(query, k=k, filter=filters)
        except TypeError:
            docs = vectordb.similarity_search(query, k=k)
    else:
        docs = vectordb.similarity_search(query, k=k)

    chunks = [_doc_to_indexed(doc, idx) for idx, doc in enumerate(docs)]
    if filters:
        # Enforce metadata filter post-hoc only if chunks carry matching keys.
        keyed = [c for c in chunks if any(fk in c.metadata for fk in filters)]
        if keyed:
            chunks = [c for c in chunks if metadata_matches(c.metadata, filters)]
    return chunks


class HybridRetriever:
    """Combines a dense vector store with an optional BM25 lexical index via RRF."""

    def __init__(
        self,
        vectordb: Any | None,
        bm25_index: BM25Index | None = None,
        *,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
    ) -> None:
        self.vectordb = vectordb
        self.bm25_index = bm25_index
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def known_companies(self) -> frozenset[str] | None:
        """Return indexed company names if BM25 metadata is available."""
        if self.bm25_index is None:
            return None
        companies = self.bm25_index.known_companies()
        return companies if companies else None

    def retrieve(
        self,
        query: str,
        k: int = 3,
        *,
        filters: dict[str, Any] | None = None,
        auto_filter: bool = False,
    ) -> list[RankedChunk]:
        """Retrieve top-*k* chunks using hybrid BM25+dense RRF when available."""
        active_filters = (
            dict(filters)
            if filters
            else (extract_query_filters(query) if auto_filter else {})
        )
        fetch_k = max(k * self.candidate_multiplier, k)

        dense_results: list[IndexedChunk] = []
        if self.vectordb is not None:
            dense_results = _dense_search(
                self.vectordb, query, fetch_k if self.bm25_index else k, active_filters or None,
            )

        bm25_results: list[IndexedChunk] = []
        if self.bm25_index is not None:
            bm25_results = self.bm25_index.search(query, k=fetch_k, filters=active_filters or None)

        if self.bm25_index is not None and self.vectordb is not None:
            method = "hybrid_rrf"
        elif self.bm25_index is not None:
            method = "bm25_only"
        else:
            method = "dense_only"

        return reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            k=k,
            rrf_k=self.rrf_k,
            retrieval_method=method,
        )


def save_chunks_jsonl(chunks: list[IndexedChunk], path: Path) -> None:
    """Persist indexed chunks and metadata to a JSONL sidecar file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(
                json.dumps(
                    {
                        "chunk_id": chunk.chunk_id,
                        "content": chunk.content,
                        "metadata": chunk.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n",
            )
