
"""
STEP 1 - INGEST: PDF -> text -> chunks -> embeddings -> ChromaDB.
Run: python ingest.py
"""

from pathlib import Path

import chromadb
from pypdf import PdfReader

from rag_utils import disable_broken_hub_kernels

disable_broken_hub_kernels()
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
INDEX_DIR = Path("index")
CHROMA_DIR = INDEX_DIR / "chroma_db"

COLLECTION_NAME = "solar_energy_documents"
EMBED_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def load_pdf(path: Path):
    """Yield page number and text for every PDF page."""
    reader = PdfReader(str(path))

    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if text:
            yield i, text


def split_text(text: str, size: int, overlap: int):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def main():

    pdfs = sorted(DATA_DIR.glob("*.pdf"))

    if not pdfs:
        raise SystemExit("No PDFs found in data/.")

    records = []

    for pdf in pdfs:
        for page_no, text in load_pdf(pdf):

            for chunk in split_text(
                text, CHUNK_SIZE, CHUNK_OVERLAP
            ):

                records.append({
                    "source": pdf.name,
                    "page": page_no,
                    "text": chunk
                })

    if not records:
        raise SystemExit("No readable text found in PDFs.")

    print(f"Loaded {len(pdfs)} PDF(s) -> {len(records)} chunks")

    # Generate embeddings
    model = SentenceTransformer(EMBED_MODEL)

    vectors = model.encode(
        [r["text"] for r in records],
        normalize_embeddings=True,
        show_progress_bar=True
    ).astype("float32")

    # Create ChromaDB storage
    INDEX_DIR.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Delete the old collection before rebuilding
    existing = [
        c.name for c in client.list_collections()
    ]

    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Store documents, metadata and embeddings
    collection.add(
        ids=[str(i) for i in range(len(records))],

        documents=[
            r["text"] for r in records
        ],

        metadatas=[
            {
                "source": r["source"],
                "page": r["page"]
            }
            for r in records
        ],

        embeddings=vectors.tolist()
    )

    print(f"Successfully stored {len(records)} chunks in ChromaDB.")

    print(f"Database location: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
