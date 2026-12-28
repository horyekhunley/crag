"""LangGraph Corrective RAG (CRAG) workflow with self-grading and web-search fallback."""

from __future__ import annotations

from typing import Any, Callable, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from crag.schemas import GradeResult


class CRAGState(TypedDict):
    """State passed through the Corrective RAG LangGraph."""

    question: str
    rewritten_query: str | None
    documents: list[Document]
    relevant_count: int
    total_count: int
    web_search: str
    used_web_search: bool
    generation: str
    sources: list[str]


def _coerce_grade(raw: Any) -> GradeResult:
    if isinstance(raw, GradeResult):
        return raw
    if isinstance(raw, dict):
        return GradeResult.model_validate(raw)
    text = str(getattr(raw, "content", raw)).strip().lower()
    score = "yes" if text in {"yes", "yes."} else "no"
    return GradeResult(binary_score=score, reason="parsed from text")


def build_crag_graph(
    *,
    retriever: Callable[[str], list[Document]],
    grader_llm: BaseChatModel,
    generator_llm: BaseChatModel,
    rewriter_llm: BaseChatModel,
    web_search_fn: Callable[[str], list[Document]],
):
    """Compile the Corrective RAG StateGraph with dependency-injected components."""
    structured_grader = grader_llm.with_structured_output(GradeResult)

    def retrieve(state: CRAGState) -> dict[str, Any]:
        docs = retriever(state["question"])
        return {
            "documents": docs,
            "total_count": len(docs),
            "rewritten_query": None,
            "used_web_search": False,
        }

    def grade_documents(state: CRAGState) -> dict[str, Any]:
        question = state["question"]
        filtered: list[Document] = []
        web_search = "No"

        for doc in state["documents"]:
            raw_grade = structured_grader.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are a grader assessing whether a retrieved document is relevant "
                            "to a user question. Return binary_score='yes' or 'no'."
                        )
                    ),
                    HumanMessage(
                        content=f"Retrieved document:\n{doc.page_content}\n\nUser question: {question}"
                    ),
                ]
            )
            grade = _coerce_grade(raw_grade)
            if grade.binary_score == "yes":
                filtered.append(doc)

        if not filtered:
            web_search = "Yes"

        return {
            "documents": filtered,
            "relevant_count": len(filtered),
            "web_search": web_search,
        }

    def decide_to_generate(state: CRAGState) -> str:
        return "transform_query" if state["web_search"] == "Yes" else "generate"

    def transform_query(state: CRAGState) -> dict[str, Any]:
        response = rewriter_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Rewrite the user question into a concise, web-search-optimized query "
                        "with no preamble."
                    )
                ),
                HumanMessage(content=f"Original question: {state['question']}"),
            ]
        )
        better_query = str(getattr(response, "content", response)).strip()
        return {"rewritten_query": better_query}

    def web_search(state: CRAGState) -> dict[str, Any]:
        query = state.get("rewritten_query") or state["question"]
        web_docs = web_search_fn(query)
        graded = grade_documents({"question": state["question"], "documents": web_docs})
        combined = list(state["documents"]) + graded["documents"]
        return {
            "documents": combined,
            "used_web_search": True,
            "total_count": state["total_count"] + len(web_docs),
            "relevant_count": len(combined),
        }

    def generate(state: CRAGState) -> dict[str, Any]:
        docs = state["documents"]
        context = "\n\n".join(doc.page_content for doc in docs)
        response = generator_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Answer the question concisely using only the provided context. "
                        "If the context is insufficient, state what is missing."
                    )
                ),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state['question']}"),
            ]
        )
        answer = str(getattr(response, "content", response)).strip()
        sources = [
            str(doc.metadata.get("source", "local_kb"))
            for doc in docs
        ]
        return {"generation": answer, "sources": sources}

    workflow = StateGraph(CRAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search_node", web_search)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"transform_query": "transform_query", "generate": "generate"},
    )
    workflow.add_edge("transform_query", "web_search_node")
    workflow.add_edge("web_search_node", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()
