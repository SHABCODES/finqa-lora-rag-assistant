"""
Build artifacts/chroma_finqa using the notebook's cleaning and holdout split.

    pip install -r requirements-data.txt
    python scripts/build_index.py
"""

from __future__ import annotations

from pathlib import Path

CHROMA_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "chroma_finqa"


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
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Chroma.from_documents(chunks, embeddings, persist_directory=str(CHROMA_PATH))
    print(f"Indexed {len(chunks)} chunks from {len(docs)} filing excerpts")


if __name__ == "__main__":
    main()
