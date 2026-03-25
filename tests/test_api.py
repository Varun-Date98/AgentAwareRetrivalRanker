"""Tests for FastAPI endpoints.

LLM routes (/decompose, /reason) use dependency overrides — no OPENAI_API_KEY.
/rerank uses the local neural reranker only.
"""
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_decomposer, get_reasoner
from api.main import app

pytestmark = pytest.mark.no_openai

client = TestClient(app)


def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_redirects_to_docs():
    """GET / should redirect to Swagger UI."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers.get("location") == "/docs"


def test_decompose_endpoint_mocked():
    """Test /decompose with stubbed decomposer (no OpenAI)."""
    stub = MagicMock()
    stub.decompose.return_value = ["sub q1", "sub q2"]

    app.dependency_overrides[get_decomposer] = lambda: stub
    try:
        response = client.post("/decompose", json={"query": "full question?"})
        assert response.status_code == 200
        data = response.json()
        assert data["sub_queries"] == ["sub q1", "sub q2"]
        assert data["latency_ms"] >= 0
        stub.decompose.assert_called_once_with("full question?")
    finally:
        app.dependency_overrides.pop(get_decomposer, None)


def test_reason_endpoint_mocked():
    """Test /reason with stubbed reasoner (no OpenAI)."""
    stub = MagicMock()
    stub.reason.return_value = ("Paris", 150)

    app.dependency_overrides[get_reasoner] = lambda: stub
    try:
        response = client.post(
            "/reason",
            json={
                "question": "Capital of France?",
                "passages": [
                    {"doc_id": "1", "text": "Paris is the capital.", "title": "France"},
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Paris"
        assert data["reasoner_prompt_tokens"] == 150
        assert data["latency_ms"] >= 0
    finally:
        app.dependency_overrides.pop(get_reasoner, None)


def test_rerank_endpoint():
    """Test the /rerank endpoint with sample passages."""
    response = client.post(
        "/rerank",
        json={
            "question": "test query",
            "passages": [
                {"doc_id": "1", "text": "relevant passage", "title": "Title"},
                {"doc_id": "2", "text": "less relevant", "title": ""},
            ],
            "top_k": 2,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["reranked_passages"]) <= 2
    assert data["latency_ms"] > 0
    assert all(
        "doc_id" in p and "text" in p and "title" in p and "score" in p
        for p in data["reranked_passages"]
    )


def test_rerank_top_k_filtering():
    """Test that top_k correctly limits the number of results."""
    passages = [
        {"doc_id": str(i), "text": f"passage {i}", "title": ""}
        for i in range(10)
    ]
    response = client.post(
        "/rerank",
        json={
            "question": "test",
            "passages": passages,
            "top_k": 3,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["reranked_passages"]) == 3


def test_rerank_validation():
    """Test request validation for invalid top_k."""
    response = client.post(
        "/rerank",
        json={
            "question": "test",
            "passages": [{"doc_id": "1", "text": "test"}],
            "top_k": 0,  # Invalid, should be >= 1
        },
    )
    assert response.status_code == 422  # Unprocessable Entity


def test_rerank_with_titles():
    """Test reranking with passages that have titles."""
    response = client.post(
        "/rerank",
        json={
            "question": "What is the capital of France?",
            "passages": [
                {
                    "doc_id": "1",
                    "text": "Paris is the capital of France.",
                    "title": "France",
                },
                {
                    "doc_id": "2",
                    "text": "Berlin is the capital of Germany.",
                    "title": "Germany",
                },
            ],
            "top_k": 5,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["reranked_passages"]) == 2
    # First result should be about Paris (more relevant)
    assert "Paris" in data["reranked_passages"][0]["text"]
