"""FastAPI application for Agent-Aware Reranker API."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from api.dependencies import get_decomposer, get_reranker, get_reasoner
from api.models import (
    DecomposeRequest,
    DecomposeResponse,
    Passage,
    ReasonRequest,
    ReasonResponse,
    RerankRequest,
    RerankResponse,
)
from src.query_decomposer import QueryDecomposer
from src.reranker import NeuralReranker
from src.reasoner import LLMReasoner
from src.utils import ScoredPassage


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown."""
    # Startup: warm up the reranker
    reranker = get_reranker()
    print(f"Reranker loaded on {reranker.device}")
    yield
    # Shutdown: cleanup if needed (currently none)


app = FastAPI(
    title="Agent-Aware Reranker API",
    version="1.0.0",
    description="Neural reranker endpoint for agent-optimized search",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Redirect browser root to Swagger UI."""
    return RedirectResponse(url="/docs")


@app.post("/decompose", response_model=DecomposeResponse)
async def decompose_query(
    request: DecomposeRequest,
    decomposer: QueryDecomposer = Depends(get_decomposer),
):
    """Decompose a multi-hop question into sub-queries (OpenAI when enabled in config)."""
    start = time.perf_counter()
    sub_queries = await asyncio.to_thread(decomposer.decompose, request.query)
    latency_ms = (time.perf_counter() - start) * 1000
    return DecomposeResponse(sub_queries=sub_queries, latency_ms=latency_ms)


@app.post("/reason", response_model=ReasonResponse)
async def reason_over_passages(
    request: ReasonRequest,
    reasoner: LLMReasoner = Depends(get_reasoner),
):
    """Generate an answer from context passages using the configured reasoner LLM."""
    start = time.perf_counter()
    passages = [
        ScoredPassage(
            doc_id=p.doc_id,
            text=p.text,
            title=p.title,
            score=p.score,
        )
        for p in request.passages
    ]
    answer, prompt_tokens = await asyncio.to_thread(
        reasoner.reason, request.question, passages
    )
    latency_ms = (time.perf_counter() - start) * 1000
    return ReasonResponse(
        answer=answer,
        reasoner_prompt_tokens=prompt_tokens,
        latency_ms=latency_ms,
    )


@app.post("/rerank", response_model=RerankResponse)
async def rerank_passages(
    request: RerankRequest,
    reranker: NeuralReranker = Depends(get_reranker),
):
    """Rerank passages for a given question using the trained neural reranker."""
    start = time.perf_counter()

    # Convert Pydantic models to ScoredPassage
    passages = [
        ScoredPassage(
            doc_id=p.doc_id,
            text=p.text,
            title=p.title,
            score=p.score,
        )
        for p in request.passages
    ]

    # Rerank
    reranked = reranker.rerank(request.question, passages, top_k=request.top_k)

    # Convert back to Pydantic
    result_passages = [
        Passage(
            doc_id=p.doc_id,
            text=p.text,
            title=p.title,
            score=p.score,
        )
        for p in reranked
    ]

    latency_ms = (time.perf_counter() - start) * 1000

    return RerankResponse(
        reranked_passages=result_passages,
        latency_ms=latency_ms,
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}
