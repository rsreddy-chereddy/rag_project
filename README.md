# RAG from Scratch: Company Knowledge Assistant

> A Retrieval-Augmented Generation pipeline built step by step in plain Python: ChromaDB for retrieval and a local Ollama model for answers, with no API key needed.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LLM](https://img.shields.io/badge/LLM-Ollama%20(local)-informational)
![Vector DB](https://img.shields.io/badge/vector%20DB-ChromaDB-orange)

## Overview

Employees waste time searching handbooks for answers. This project answers questions about a fictional company's HR policies, onboarding guide, security policy, engineering standards and product knowledge base, using only those documents. It deliberately avoids frameworks such as LangChain so that every RAG stage is visible: loading, chunking, embedding, retrieval, prompt construction and generation.

The assistant is grounded. If the answer is not in the retrieved context, it says so instead of guessing (for example, "What is the capital of France?" is refused).

## Architecture

```mermaid
flowchart LR
    D["data/*.txt<br/>company documents"] --> L["Load"] --> C["Chunk<br/>by paragraph"] --> E["Embed + store<br/>ChromaDB"]
    Q["Question"] --> R["Retrieve top-3 chunks"]
    E --> R
    R --> P["Grounded system prompt"] --> G["Ollama LLM<br/>OpenAI-compatible API"] --> A["Answer + sources"]
```

## Highlights

- Every RAG stage written out by hand in `rag.py`, mirrored step by step in a Jupyter notebook
- Paragraph-level chunking with source metadata, so each answer lists the documents it used
- Strict grounding prompt with low temperature; out-of-scope questions are refused
- Runs fully locally: Ollama serves the model through its OpenAI-compatible API, so there is no API key or cost
- Swap the model with one environment variable (`OLLAMA_MODEL`)

## Tech stack

| Area | Tools |
|---|---|
| Retrieval | ChromaDB (built-in embedding function) |
| LLM | Ollama (local), via the `openai` Python client |
| Config | python-dotenv |
| Walkthrough | Jupyter notebook |

## Repository layout

| Path | Purpose |
|---|---|
| `rag.py` | The full pipeline as a script: load → chunk → index → retrieve → prompt → generate |
| `rag_pipeline_steps.ipynb` | The same pipeline explained one step per cell |
| `data/` | Six sample documents for a fictional company (NovaTech Solutions / CloudDesk Pro) |
| `.env.example` | Optional model setting |

## Quick start

1. Install [Ollama](https://ollama.com) and pull a model, for example `ollama pull gemma4` (any chat model works).
2. Install the Python dependencies and run the demo:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # optional: set OLLAMA_MODEL
python rag.py                         # runs three demo questions
python rag.py "How many days of annual leave do I get?"
```

The first run downloads ChromaDB's small default embedding model.

## How to extend it

- Add your own `.txt` files to `data/` and they are indexed on the next run
- Replace paragraph chunking with fixed-size chunks plus overlap for long, unstructured documents
- Persist the index with `chromadb.PersistentClient` instead of rebuilding it on each run
- Add re-ranking or hybrid (keyword + vector) search to improve retrieval

## About

A learning project by [@rsreddy-chereddy](https://github.com/rsreddy-chereddy) that builds RAG from first principles before moving to frameworks. All documents in `data/` are synthetic.
