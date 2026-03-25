"""Pydantic models for API request/response schemas."""
from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Passage(BaseModel):
    """A single passage with metadata."""
    doc_id: str = Field(..., description="Unique document identifier")
    text: str = Field(..., description="Passage text content")
    title: str = Field(default="", description="Optional passage title")
    score: float = Field(default=0.0, description="Relevance score")


class RerankRequest(BaseModel):
    """Request schema for /rerank endpoint."""
    question: str = Field(..., description="Query text to rerank against")
    passages: List[Passage] = Field(..., description="Retrieved passages to rerank")
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of top results to return"
    )


class RerankResponse(BaseModel):
    """Response schema for /rerank endpoint."""
    reranked_passages: List[Passage] = Field(..., description="Passages sorted by relevance score")
    latency_ms: float = Field(..., description="Reranking latency in milliseconds")


class DecomposeRequest(BaseModel):
    """Request schema for /decompose endpoint."""
    query: str = Field(..., description="User question to decompose into sub-queries")


class DecomposeResponse(BaseModel):
    """Response schema for /decompose endpoint."""
    sub_queries: List[str] = Field(..., description="Sub-queries for retrieval (or original query if decomposer disabled)")
    latency_ms: float = Field(..., description="Decomposition latency in milliseconds")


class ReasonRequest(BaseModel):
    """Request schema for /reason endpoint (same passage shape as /rerank)."""
    question: str = Field(..., description="Question to answer from the passages")
    passages: List[Passage] = Field(..., description="Context passages for the reasoner")


class ReasonResponse(BaseModel):
    """Response schema for /reason endpoint."""
    answer: str = Field(..., description="Extracted short answer")
    reasoner_prompt_tokens: int = Field(
        ...,
        description="Approximate prompt token count (system + user messages)",
    )
    latency_ms: float = Field(..., description="Reasoning latency in milliseconds")
