"""Offline routing and groundedness evaluation for Corrective RAG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from crag.demo import build_demo_crag


ROUTING_CASES = [
    {
        "question": "What are the types of agent memory?",
        "expected_terms": ["sensory", "short-term", "long-term"],
        "expect_web_search": False,
        "expect_relevant_min": 1,
    },
    {
        "question": "What is chain-of-thought prompting?",
        "expected_terms": ["intermediate"],
        "expect_web_search": False,
        "expect_relevant_min": 1,
    },
    {
        "question": "What is the relationship between Sam Altman and Elon Musk?",
        "expected_terms": ["OpenAI"],
        "expect_web_search": True,
        "expect_relevant_min": 1,
    },
]


def evaluate_crag() -> dict[str, float]:
    """Evaluate CRAG routing behavior, relevance filtering, and non-empty generation."""
    graph = build_demo_crag()
    routing_hits = 0
    grounded_hits = 0

    for case in ROUTING_CASES:
        result = graph.invoke({"question": case["question"]})
        if (
            result["used_web_search"] == case["expect_web_search"]
            and result["relevant_count"] >= case["expect_relevant_min"]
        ):
            routing_hits += 1
        expected_terms = case.get("expected_terms", [])
        if expected_terms and result["sources"] and all(
            term.casefold() in result["generation"].casefold() for term in expected_terms
        ):
            grounded_hits += 1

    total = len(ROUTING_CASES)
    return {
        "routing_accuracy": routing_hits / total,
        "grounded_response_rate": grounded_hits / total,  # Expected-term coverage, a lightweight proxy.
        "cases": float(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Corrective RAG routing and grounding.")
    parser.add_argument("--min-routing", type=float, default=1.0)
    args = parser.parse_args()

    metrics = evaluate_crag()
    print(f"Routing Accuracy:       {metrics['routing_accuracy']:.2f}")
    print(f"Grounded Response Rate: {metrics['grounded_response_rate']:.2f}")
    if metrics["routing_accuracy"] < args.min_routing or metrics["grounded_response_rate"] < 1.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
