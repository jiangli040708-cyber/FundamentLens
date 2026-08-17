"""Core data types shared by every stage."""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Document:
    """One raw source document (e.g. one 10-K filing)."""
    text: str
    meta: Dict = field(default_factory=dict)  # e.g. {"ticker": "AAPL", "year": "2024"}


@dataclass
class Chunk:
    """One slice of text, ready to embed and retrieve."""
    text: str
    doc_id: str
    chunk_index: int
    meta: Dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Stable identity for dedup / merging."""
        return f"{self.doc_id}:{self.chunk_index}"


@dataclass
class SearchResult:
    """A retrieved chunk plus its score (higher = more relevant)."""
    chunk: Chunk
    score: float
