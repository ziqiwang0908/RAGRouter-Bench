from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChunkingStrategy(str, Enum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    HIERARCHICAL = "hierarchical"


class ChunkingConfig(BaseModel):
    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = Field(default=512, ge=64, le=8192)
    chunk_overlap: int = Field(default=64, ge=0, le=1024)
    parent_chunk_size: int = Field(default=1536, ge=256, le=16384)
    similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    separators: List[str] = Field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


class DocumentRecord(BaseModel):
    doc_id: str
    title: Optional[str] = None
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    token_estimate: int
    parent_chunk_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)