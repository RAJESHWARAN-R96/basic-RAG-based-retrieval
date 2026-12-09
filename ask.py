
"""
STEP 2 - ASK: question -> retrieve top chunks -> LLM -> answer.

Usage:
  python ask.py "How long do solar panels last?"
  python ask.py
"""

import os
import sys

import chromadb
from dotenv import load_dotenv

from rag_utils import disable_broken_hub_kernels

disable_broken_hub_kernels()
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_DIR = "index/chroma_db"

COLLECTION_NAME = "solar_energy_documents"

EMBED_MODEL = "all-MiniLM-L6-v2"

TOP_K = 4


# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=INDEX_DIR
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

# Load the same embedding model used in ingest.py
embedder = SentenceTransformer(EMBED_MODEL)


def retrieve(question: str, k: int = TOP_K):
    """Find the most similar document chunks."""

    total = collection.count()

    if total == 0:
        return []

    q = embedder.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    results = collection.query(
        query_embeddings=q.tolist(),
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"]
    )

    hits = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        # Cosine similarity = 1 - cosine distance
        score = 1.0 - float(distance)

        hits.append((
            score,
            {
                "source": metadata["source"],
                "page": metadata["page"],
                "text": text
            }
        ))

    return hits


def build_prompt(question: str, hits):

    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}]\n{h['text']}"
        for _, h in hits
    )

    return (
        "Answer the question using ONLY the context below. "
        "Cite sources like [file p.N]. "
        "If the answer is not in the context, say "
        "\"I don't know based on the document.\"\n\n"

        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\nANSWER:"
    )


def answer(question: str):

    hits = retrieve(question)

    if not hits:
        print("No documents found. Run python ingest.py first.")
        return

    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if not groq_key and not openai_key:

        print("\n(No GROQ_API_KEY or OPENAI_API_KEY set - showing retrieved passages only)\n")

        for score, h in hits:

            print(
                f"--- {h['source']} p.{h['page']} "
                f"(similarity {score:.2f})\n"
                f"{h['text']}\n"
            )

        return

    from openai import OpenAI

    if groq_key:
        client = OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
        )
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    else:
        client = OpenAI(api_key=openai_key)
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    resp = client.chat.completions.create(
        model=model_name,

        messages=[
            {
                "role": "user",
                "content": build_prompt(question, hits)
            }
        ],

        temperature=0
    )

    print("\n" + resp.choices[0].message.content)

    sources = sorted({
        f"{h['source']} p.{h['page']}"
        for _, h in hits
    })

    print("\nSources:", ", ".join(sources))


if __name__ == "__main__":

    if len(sys.argv) > 1:

        answer(" ".join(sys.argv[1:]))

    else:

        while True:

            q = input("\nQuestion (or 'quit'): ").strip()

            if q.lower() in {"quit", "exit"}:
                break

            if q:
                answer(q)
