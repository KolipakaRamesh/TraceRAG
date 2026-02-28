"""Query route: POST /api/query"""
import time
from fastapi import APIRouter, HTTPException
from models.query import QueryRequest, QueryResponse
from retrieval.retriever import retrieve, sanitize_query
from services.llm_service import build_prompt, generate_answer, generate_general_answer
from formatters.response_formatter import format_response
from logging_config.logger import get_logger, log_query_event
from datetime import datetime

router = APIRouter()
logger = get_logger(__name__)


@router.post("/query", response_model=QueryResponse, summary="Query the RAG system")
async def query_rag(request: QueryRequest):
    """
    Semantic search + LLM answer generation.

    1. Sanitizes query (injection detection)
    2. Embeds query via nomic-embed-text
    3. Retrieves top-k chunks from FAISS with similarity threshold
    4. If no relevant context: returns structured error (LLM NOT called)
    5. Builds safe prompt → Phi via Ollama → streams response
    6. Returns JSON with retrieved_context + llm_generated_answer + confidence
    """
    start = time.perf_counter()

    try:
        clean_query = sanitize_query(request.query)
    except ValueError as e:
        raise HTTPException(400, str(e))

    logger.info("query_received", query=clean_query[:100])

    # Retrieval
    t_retrieve = time.perf_counter()
    contexts = retrieve(
        clean_query,
        k=request.top_k,
        min_similarity=request.min_similarity,
    )
    retrieval_latency = (time.perf_counter() - t_retrieve) * 1000

    # No document context → fall back to general knowledge
    if not contexts:
        logger.info("no_relevant_context_using_fallback", query=clean_query[:100])
        t_llm = time.perf_counter()
        general_answer = generate_general_answer(clean_query)
        llm_latency = (time.perf_counter() - t_llm) * 1000
        total_ms = (time.perf_counter() - start) * 1000
        response = format_response(
            query=clean_query,
            contexts=[],
            llm_answer=general_answer,
            latency_ms=total_ms,
            error_code="GENERAL_KNOWLEDGE",
        )
        log_query_event({
            "timestamp": datetime.now().isoformat(),
            "query": clean_query,
            "retrieval_count": 0,
            "llm_latency_ms": round(llm_latency, 2),
            "total_latency_ms": round(total_ms, 2),
            "error_code": "GENERAL_KNOWLEDGE",
        })
        return response

    # Build prompt — only retrieved texts, never raw metadata
    context_texts = [f"[{c.source}, page {c.page}]\n{c.text}" for c in contexts]
    prompt = build_prompt(context_texts, clean_query)

    # LLM inference
    t_llm = time.perf_counter()
    llm_answer = generate_answer(prompt)
    llm_latency = (time.perf_counter() - t_llm) * 1000

    total_ms = (time.perf_counter() - start) * 1000

    response = format_response(
        query=clean_query,
        contexts=contexts,
        llm_answer=llm_answer,
        latency_ms=total_ms,
    )

    log_query_event({
        "timestamp": datetime.now().isoformat(),
        "query": clean_query,
        "retrieval_count": len(contexts),
        "top_similarity": contexts[0].similarity_score if contexts else 0,
        "confidence": response.confidence,
        "retrieval_latency_ms": round(retrieval_latency, 2),
        "llm_latency_ms": round(llm_latency, 2),
        "total_latency_ms": round(total_ms, 2),
    })

    logger.info(
        "query_complete",
        retrieval_count=len(contexts),
        confidence=response.confidence,
        total_latency_ms=round(total_ms, 2),
    )

    return response
