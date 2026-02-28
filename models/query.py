from pydantic import BaseModel, Field
from typing import List, Optional
from models.retrieval import RetrievedContext


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    min_similarity: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    query: str
    retrieved_context: List[RetrievedContext]
    llm_generated_answer: str
    confidence: str  # "High" | "Medium" | "Low" | "None"
    retrieval_count: int
    latency_ms: float
    error_code: Optional[str] = None


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    latency_ms: float
    message: str
