"""CLI entrypoint for Corrective RAG (CRAG)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from crag.demo import build_demo_crag
from crag.schemas import CRAGResponse


def main() -> None:
    parser = argparse.ArgumentParser(description="Corrective RAG (CRAG) CLI")
    parser.add_argument(
        "question",
        nargs="?",
        default="What are the types of agent memory?",
        help="Question to ask the Corrective RAG pipeline",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run the offline deterministic demo (default)")
    mode.add_argument("--live", action="store_true", help="Use configured OpenAI, Chroma and Tavily providers")
    args = parser.parse_args()

    if args.live:
        from crag.live import build_live_crag
        try:
            graph = build_live_crag()
        except (ImportError, ValueError) as exc:
            parser.error(f"Live configuration error: {exc}")
    else:
        graph = build_demo_crag()
    state = graph.invoke({"question": args.question})
    response = CRAGResponse(
        question=args.question,
        answer=state["generation"],
        used_web_search=state["used_web_search"],
        rewritten_query=state.get("rewritten_query"),
        relevant_docs_count=state["relevant_count"],
        total_docs_count=state["total_count"],
        sources=state["sources"],
    )
    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
