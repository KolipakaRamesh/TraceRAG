"""
Response formatter: assembles the final structured JSON response.
Determines confidence tier from top similarity score.
"""
from typing import List
from models.query import QueryResponse
from models.retrieval import RetrievedContext


def _confidence(contexts: List[RetrievedContext]) -> str:
    if not contexts:
        return "None"
    top_score = contexts[0].similarity_score
    if top_score >= 0.85:
        return "High"
    elif top_score >= 0.70:
        return "Medium"
    else:
        return "Low"


def format_response(
    query: str,
    contexts: List[RetrievedContext],
    llm_answer: str,
    latency_ms: float,
    error_code: str | None = None,
) -> QueryResponse:
    return QueryResponse(
        query=query,
        retrieved_context=contexts,
        llm_generated_answer=llm_answer,
        confidence=_confidence(contexts),
        retrieval_count=len(contexts),
        latency_ms=round(latency_ms, 2),
        error_code=error_code,
    )
