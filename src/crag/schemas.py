"""Pydantic schemas for Corrective RAG grading and structured responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GradeResult(BaseModel):
    """Binary relevance grade for a retrieved document."""

    binary_score: Literal["yes", "no"] = Field(
        description="Whether the document is relevant to the user question ('yes' or 'no')."
    )
    reason: str = Field(default="", description="Short justification for the relevance grade.")


class CRAGResponse(BaseModel):
    """Structured output returned by a Corrective RAG run."""

    question: str
    answer: str
    used_web_search: bool
    rewritten_query: str | None = None
    relevant_docs_count: int
    total_docs_count: int
    sources: list[str]
