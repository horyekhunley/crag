# Corrective RAG (CRAG) with LangGraph

A modular **Corrective Retrieval-Augmented Generation (CRAG)** pipeline built with **LangGraph** that self-grades retrieved documents and automatically falls back to query rewriting and web search when local context is insufficient.

## Architecture

```mermaid
flowchart LR
    Q[User Question] --> R[Retrieve Documents]
    R --> G[Grade Relevance]
    G -->|Sufficient local evidence| A[Generate Answer]
    G -->|No relevant local evidence| T[Transform Query]
    T --> W[Web Search Fallback]
    W --> A
```

## Key Features

- **Self-Grading Retrieval (`GradeResult`):** Uses Pydantic-structured relevance grading (`yes`/`no`) per retrieved chunk to filter out noise before generation.
- **Corrective Web-Search Fallback:** Automatically rewrites the query (`transform_query`) and augments context via web search when retrieved documents are off-topic.
- **Dependency-Injected `StateGraph`:** Clean separation between graph orchestration (`src/crag/graph.py`) and LLM/retriever/search providers.
- **Offline Demo Mode (`main.py --demo`):** Runs end-to-end without API keys using a local knowledge base and simulated web search.
- **Automated Routing Evaluation & CI:** `eval_crag.py` checks routing and expected answer terms on three deterministic cases. Term coverage is a lightweight proxy and does not establish factual grounding.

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

## Evaluation limitations

Web search in the demo is simulated. Web documents are graded before generation. The reported grounded response rate checks expected terms and source presence only. For production evaluation, use independently annotated claims and evidence. The graph accepts injected live providers through `build_crag_graph`.

## Live providers

Install `pip install -e ".[full,dev]"`. Set `OPENAI_API_KEY`, `TAVILY_API_KEY` and `CRAG_CHROMA_DIR` to an existing persisted Chroma database. The default collection is `crag`. Set `CRAG_COLLECTION`, `CRAG_EMBEDDING_MODEL` and `CRAG_CHAT_MODEL` to override defaults. The collection must have been indexed with the same embedding model.

Run `python main.py --live "Your question"`. Live mode sends questions and retrieved context to the configured providers and may incur charges. Offline demo mode remains the default.
