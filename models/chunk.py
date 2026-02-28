from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
import uuid


class ChunkMetadata(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: str
    page: int = 0
    char_start: int = 0
    char_end: int = 0
    timestamp_ingested: str = Field(
        default_factory=lambda: datetime.now().isoformat()
    )
    doc_hash: Optional[str] = None


class Chunk(BaseModel):
    text: str
    metadata: ChunkMetadata
