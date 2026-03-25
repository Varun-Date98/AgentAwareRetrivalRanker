"""Dependency injection for FastAPI endpoints."""
from __future__ import annotations

from src.query_decomposer import QueryDecomposer
from src.reasoner import LLMReasoner
from src.reranker import NeuralReranker

_reranker_instance: NeuralReranker | None = None
_decomposer_instance: QueryDecomposer | None = None
_reasoner_instance: LLMReasoner | None = None


def get_reranker() -> NeuralReranker:
    """Return singleton NeuralReranker instance."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = NeuralReranker()
    return _reranker_instance


def get_decomposer() -> QueryDecomposer:
    """Return singleton QueryDecomposer instance."""
    global _decomposer_instance
    if _decomposer_instance is None:
        _decomposer_instance = QueryDecomposer()
    return _decomposer_instance


def get_reasoner() -> LLMReasoner:
    """Return singleton LLMReasoner instance."""
    global _reasoner_instance
    if _reasoner_instance is None:
        _reasoner_instance = LLMReasoner()
    return _reasoner_instance
