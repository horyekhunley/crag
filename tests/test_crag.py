from langchain_core.documents import Document

import eval_crag
from crag.demo import DemoChatModel, build_demo_crag
from crag.graph import build_crag_graph


def test_crag_skips_web_search_when_all_docs_relevant():
    model = DemoChatModel()
    relevant_docs = [
        Document(
            page_content="Agent memory includes sensory memory, short-term memory, and long-term memory.",
            metadata={"source": "local_agent_doc"},
        )
    ]
    web_called = []

    graph = build_crag_graph(
        retriever=lambda _q: relevant_docs,
        grader_llm=model,
        generator_llm=model,
        rewriter_llm=model,
        web_search_fn=lambda q: web_called.append(q) or [],
    )

    result = graph.invoke({"question": "What are the types of agent memory?"})
    assert result["used_web_search"] is False
    assert result["rewritten_query"] is None
    assert result["relevant_count"] == 1
    assert web_called == []
    assert result["sources"] == ["local_agent_doc"]


def test_crag_triggers_query_rewrite_and_web_search_when_irrelevant():
    graph = build_demo_crag()
    result = graph.invoke({"question": "What is the relationship between Sam Altman and Elon Musk?"})
    assert result["used_web_search"] is True
    assert result["rewritten_query"] is not None
    assert result["relevant_count"] == 1
    assert "web_search:tavily_demo" in result["sources"]
    assert "OpenAI" in result["generation"]


def test_eval_crag_metrics():
    metrics = eval_crag.evaluate_crag()
    assert metrics["routing_accuracy"] == 1.0
    assert metrics["grounded_response_rate"] == 1.0


def test_unknown_question_abstains_without_fake_web_sources():
    result = build_demo_crag().invoke({"question": "What is the capital of Australia?"})
    assert result["used_web_search"]
    assert result["sources"] == []
    assert "Insufficient context" in result["generation"]
