# Corrective RAG (CRAG) with LangGraph

A modular **Corrective Retrieval-Augmented Generation (CRAG)** pipeline built with **LangGraph** that self-grades retrieved documents and automatically falls back to query rewriting and web search when local context is insufficient.

## Architecture

```mermaid
flowchart LR
    Q[User Question] --> R[Retrieve Documents]
    R --> G[Grade Relevance]
    G -->|All Relevant| A[Generate Answer]
    G -->|Any Irrelevant| T[Transform Query]
    T --> W[Web Search Fallback]
    W --> A
```

## Key Features

- **Self-Grading Retrieval (`GradeResult`):** Uses Pydantic-structured relevance grading (`yes`/`no`) per retrieved chunk to filter out noise before generation.
- **Corrective Web-Search Fallback:** Automatically rewrites the query (`transform_query`) and augments context via web search when retrieved documents are off-topic.
- **Dependency-Injected `StateGraph`:** Clean separation between graph orchestration (`src/crag/graph.py`) and LLM/retriever/search providers.
- **Offline Demo Mode (`main.py --demo`):** Runs end-to-end without API keys using a local knowledge base and simulated web search.
- **Automated Routing Evaluation & CI:** `eval_crag.py` and `pytest` verify both local-only and web-fallback paths on every push.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python main.py --demo "What are the types of agent memory?"
python main.py --demo "What is the relationship between Sam Altman and Elon Musk?"
```

## Testing & Evaluation

```bash
pytest -v
python eval_crag.py
```

## Project Structure

- `src/crag/graph.py`: LangGraph `StateGraph` (`retrieve`, `grade_documents`, `transform_query`, `web_search_node`, `generate`).
- `src/crag/schemas.py`: `GradeResult` and `CRAGResponse` Pydantic schemas.
- `src/crag/demo.py`: Offline deterministic demo retriever, grader, and web-search fallback.
- `main.py`: CLI entrypoint outputting structured JSON responses.
- `eval_crag.py`: Routing accuracy and groundedness evaluation harness.
- `tests/test_crag.py`: Automated `pytest` suite.
- `index.ipynb`: Original exploratory notebook using ChromaDB, Mistral/Ollama, and Tavily.
