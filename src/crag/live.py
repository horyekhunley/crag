"""Optional live providers for a persisted Chroma collection and Tavily search."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.documents import Document

from crag.graph import build_crag_graph


def build_live_crag():
    """Build a graph using OpenAI and Tavily credentials from the environment."""
    from dotenv import load_dotenv
    from langchain_chroma import Chroma
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from tavily import TavilyClient

    load_dotenv(override=False)
    required = ("OPENAI_API_KEY", "TAVILY_API_KEY", "CRAG_CHROMA_DIR")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError(f"Missing configuration: {', '.join(missing)}")
    directory = Path(os.environ["CRAG_CHROMA_DIR"]).expanduser()
    if not directory.is_dir():
        raise ValueError("CRAG_CHROMA_DIR must point to an existing Chroma database.")
    store = Chroma(
        collection_name=os.environ.get("CRAG_COLLECTION", "crag"),
        persist_directory=str(directory),
        embedding_function=OpenAIEmbeddings(model=os.environ.get("CRAG_EMBEDDING_MODEL", "text-embedding-3-small")),
    )
    if not store._collection.count():
        raise ValueError("The configured Chroma collection is empty.")
    model = ChatOpenAI(model=os.environ.get("CRAG_CHAT_MODEL", "gpt-4o-mini"), temperature=0)
    search = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    def web_search(query: str) -> list[Document]:
        results = search.search(query=query, max_results=4).get("results", [])
        return [
            Document(page_content=item["content"], metadata={"source": item["url"]})
            for item in results if item.get("content") and item.get("url")
        ]

    return build_crag_graph(
        retriever=lambda query: store.similarity_search(query, k=4),
        grader_llm=model,
        generator_llm=model,
        rewriter_llm=model,
        web_search_fn=web_search,
    )
