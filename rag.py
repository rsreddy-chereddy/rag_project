"""
Retrieval-Augmented Generation (RAG) pipeline.

Pipeline stages:
  1. Load documents from disk
  2. Chunk documents into paragraphs
  3. Embed + store chunks in a ChromaDB vector collection
  4. Retrieve the top-K most relevant chunks for a question
  5. Build a grounded system prompt from the retrieved context
  6. Generate an answer with a local Ollama model (free, no API key)

Usage:
    python rag.py                       # runs the built-in demo questions
    python rag.py "your question here"  # ask a single question
"""

from __future__ import annotations

import glob
import os
import sys

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
COLLECTION_NAME = "company_docs"
CHAT_MODEL = os.getenv("OLLAMA_MODEL", "gemma4")
MIN_CHUNK_LENGTH = 50

# Ollama serves an OpenAI-compatible API locally; the api_key is required but ignored
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


# ---------------------------------------------------------------------------
# Step 2: Document ingestion
# ---------------------------------------------------------------------------
def load_document(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Loaded {os.path.basename(path)} | characters: {len(text)} | words: {len(text.split())}")
    return text


def load_all_documents(data_dir: str) -> dict[str, str]:
    """Load every .txt file in data_dir, keyed by a human-readable source name."""
    documents = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.txt"))):
        source_name = os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()
        documents[source_name] = load_document(path)
    return documents


# ---------------------------------------------------------------------------
# Step 3: Chunking
# ---------------------------------------------------------------------------
def chunk_documents(text: str, source_name: str) -> list[dict]:
    """Split text on blank lines into paragraph-sized chunks with source metadata."""
    paragraphs = text.strip().split("\n\n")
    chunks = []
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if len(paragraph) < MIN_CHUNK_LENGTH or paragraph.startswith("=="):
            continue
        chunks.append({"text": paragraph, "source": source_name})
    return chunks


# ---------------------------------------------------------------------------
# Step 4: Embedding + vector storage
# ---------------------------------------------------------------------------
def build_collection(all_chunks: list[dict]):
    """Create (or reset) an in-memory ChromaDB collection and index all chunks."""
    chroma_client = chromadb.Client()
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(name=COLLECTION_NAME)

    documents, ids, metadatas = [], [], []
    for i, chunk in enumerate(all_chunks):
        documents.append(chunk["text"])
        ids.append(f"chunk_{i}")
        metadatas.append({"source": chunk["source"]})

    collection.add(documents=documents, ids=ids, metadatas=metadatas)
    print(f"Indexed {len(documents)} chunks into collection '{COLLECTION_NAME}'")
    return collection


# ---------------------------------------------------------------------------
# Step 5: Retrieval
# ---------------------------------------------------------------------------
def retrieve(collection, question: str, n_results: int = 3):
    results = collection.query(query_texts=[question], n_results=n_results)
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    return chunks, sources


# ---------------------------------------------------------------------------
# Step 6 + 7: Prompt construction and answer generation
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based ONLY on the provided context.
If the context does not contain information to answer this question, say "I don't have enough context or information to answer this question."
Do not make up information or assume anything. Strictly answer only from the provided context.

Context:
{context}"""


def ask_rag(collection, question: str, n_results: int = 3) -> tuple[str, list[str]]:
    chunks, sources = retrieve(collection, question, n_results=n_results)
    context = "\n\n".join(chunks)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context)},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content
    return answer, sources


# ---------------------------------------------------------------------------
# Pipeline bootstrap
# ---------------------------------------------------------------------------
def build_pipeline(data_dir: str = DATA_DIR):
    documents = load_all_documents(data_dir)
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    all_chunks = []
    for source_name, text in documents.items():
        all_chunks.extend(chunk_documents(text, source_name))

    return build_collection(all_chunks)


def main():
    collection = build_pipeline()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer, sources = ask_rag(collection, question)
        print(f"\nQ: {question}")
        print(f"A: {answer}")
        print(f"Sources: {sources}")
        return

    demo_questions = [
        "What is the work from home policy?",
        "Tell me the annual leaves",
        "What is the capital of France?",
    ]
    for question in demo_questions:
        answer, sources = ask_rag(collection, question)
        print(f"\nQ: {question}")
        print(f"A: {answer}")
        print(f"Sources: {sources}")


if __name__ == "__main__":
    main()
