"""Offline deterministic demo components for Corrective RAG (no API keys required)."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from crag.graph import build_crag_graph


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "are", "for", "with", "that", "this", "what", "how",
    "between", "from", "into", "about", "which", "who", "when", "where",
}

DEMO_KB = [
    Document(
        page_content=(
            "LLM-powered autonomous agents use three types of memory: sensory memory "
            "(raw input embeddings), short-term memory (in-context learning within the "
            "prompt window), and long-term memory (external vector stores for retrieval)."
        ),
        metadata={"source": "https://lilianweng.github.io/posts/2023-06-23-agent/"},
    ),
    Document(
        page_content=(
            "Chain-of-thought (CoT) prompting encourages models to generate intermediate "
            "reasoning steps before producing a final answer on complex tasks."
        ),
        metadata={"source": "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/"},
    ),
    Document(
        page_content=(
            "Adversarial attacks on LLMs include prompt injection, jailbreaking, and "
            "gradient-based suffix attacks designed to bypass safety guardrails."
        ),
        metadata={"source": "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"},
    ),
]

DEMO_WEB_RESULTS = {
    "altman": Document(
        page_content=(
            "Sam Altman and Elon Musk co-founded OpenAI in 2015 as a non-profit AI research "
            "lab; Musk later stepped down from the board in 2018 and has since criticized "
            "its transition toward a capped-profit structure."
        ),
        metadata={"source": "web_search:tavily_demo"},
    ),
}


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.casefold()) if len(t) > 2 and t not in _STOPWORDS}


def demo_retriever(question: str, k: int = 2) -> list[Document]:
    """Retrieve top-k documents from DEMO_KB by lexical overlap."""
    q_terms = _tokens(question)
    scored = sorted(
        DEMO_KB,
        key=lambda doc: len(q_terms & _tokens(doc.page_content)),
        reverse=True,
    )
    return scored[:k]


def demo_web_search(query: str) -> list[Document]:
    """Simulate Tavily web search for out-of-domain queries."""
    q_lower = query.casefold()
    for key, doc in DEMO_WEB_RESULTS.items():
        if key in q_lower or "musk" in q_lower:
            return [doc]
    return [
        Document(
            page_content=f"Web search summary for: {query}.",
            metadata={"source": "web_search:tavily_demo"},
        )
    ]


class DemoChatModel(BaseChatModel):
    """Deterministic chat model that grades relevance, rewrites queries, and answers from context."""

    @property
    def _llm_type(self) -> str:
        return "demo-crag-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = str(messages[0].content).lower()
        human = str(messages[-1].content)

        if "rewrite the user question" in system:
            original = human.split("Original question:", 1)[-1].strip()
            cleaned = re.sub(r"[?!.]+$", "", original)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=cleaned))])

        # Generation step
        if "Context:" in human and "Question:" in human:
            context = human.split("Context:", 1)[1].split("Question:", 1)[0].strip()
            first_sentence = context.split(".")[0].strip()
            answer = f"Based on the retrieved sources: {first_sentence}." if first_sentence else "Insufficient context."
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="no"))])

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def _grade(messages: list[BaseMessage]) -> dict[str, str]:
            human = str(messages[-1].content)
            doc_part = human.split("Retrieved document:", 1)[1].split("User question:", 1)[0]
            q_part = human.split("User question:", 1)[1]
            overlap = _tokens(doc_part) & _tokens(q_part)
            if len(overlap) >= 2:
                return {"binary_score": "yes", "reason": f"Matched terms: {sorted(overlap)[:3]}"}
            return {"binary_score": "no", "reason": "Insufficient lexical overlap with question."}

        return RunnableLambda(_grade)


def build_demo_crag():
    """Build an offline Corrective RAG graph for demos and evaluations."""
    model = DemoChatModel()
    return build_crag_graph(
        retriever=demo_retriever,
        grader_llm=model,
        generator_llm=model,
        rewriter_llm=model,
        web_search_fn=demo_web_search,
    )
