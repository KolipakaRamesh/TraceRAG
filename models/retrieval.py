from pydantic import BaseModel, Field
from typing import Optional


class RetrievedContext(BaseModel):
    source: str
    page: int
    chunk_id: str
    similarity_score: float
    text: str
