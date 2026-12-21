"""
Build artifacts/chroma_finqa and artifacts/chunks.jsonl using the notebook's
cleaning and holdout split.

Each chunk is enriched with deterministic metadata (``chunk_id``, ``company``,
``fiscal_year``, ``filing_section``) so runtime retrieval supports:
  - Hybrid BM25 + dense vector search with Reciprocal Rank Fusion (RRF)
  - O(1) indexed-company lookup instead of O(N) full-corpus scans
  - Company / fiscal-year citation alignment checks in the Critic

    pip install -r requirements-data.txt
    python scripts/build_index.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.retrieval import (  # noqa: E402
    IndexedChunk,
    extract_chunk_metadata,
    save_chunks_jsonl,
)

CHROMA_PATH = ROOT / "artifacts" / "chroma_finqa"
CHUNKS_JSONL_PATH = ROOT / "artifacts" / "chunks.jsonl"


def load_holdout():
    """Return the 5% of cleaned rows that were not used for training."""
    from datasets import load_dataset

    df = load_dataset("virattt/financial-qa-10K")["train"].to_pandas()
    clean = df.dropna(subset=["context", "question", "answer"]).drop_duplicates(
        subset=["question"],
    )
    clean = clean[clean["context"].str.len().between(50, 4000)].reset_index(drop=True)
    clean = clean.sample(frac=1, random_state=42).reset_index(drop=True)
    return clean.iloc[int(len(clean) * 0.95) :]


def main() -> None:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if CHROMA_PATH.exists():
        raise SystemExit(f"{CHROMA_PATH} already exists. Delete it first to rebuild.")

    holdout = load_holdout()
    docs = [
        Document(page_content=row["context"], metadata={"source_question": row["question"]})
        for _, row in holdout.iterrows()
    ]
    raw_chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
    ).split_documents(docs)

    enriched_docs: list[Document] = []
    indexed_chunks: list[IndexedChunk] = []
    for idx, chunk in enumerate(raw_chunks):
        meta = extract_chunk_metadata(
            chunk.page_content,
            source_question=chunk.metadata.get("source_question"),
            index=idx,
            extra=chunk.metadata,
        )
        enriched_docs.append(Document(page_content=chunk.page_content, metadata=meta))
        indexed_chunks.append(
            IndexedChunk(chunk_id=meta["chunk_id"], content=chunk.page_content, metadata=meta),
        )

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Chroma.from_documents(enriched_docs, embeddings, persist_directory=str(CHROMA_PATH))
    save_chunks_jsonl(indexed_chunks, CHUNKS_JSONL_PATH)
    print(
        f"Indexed {len(enriched_docs)} chunks from {len(docs)} filing excerpts "
        f"(sidecar saved to {CHUNKS_JSONL_PATH})",
    )


if __name__ == "__main__":
    main()
