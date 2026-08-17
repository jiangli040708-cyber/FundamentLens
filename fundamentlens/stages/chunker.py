from typing import List

from .base import Chunker
from ..models import Chunk, Document


class FixedSizeChunker(Chunker):
    """Split by characters with overlap. Simple and dependency-free."""
    def __init__(self, chunk_size: int = 1200, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> List[Chunk]:
        text = doc.text
        chunks: List[Chunk] = []
        step = max(1, self.chunk_size - self.overlap)
        start = 0
        idx = 0
        while start < len(text):
            piece = text[start:start + self.chunk_size].strip()
            if piece:
                chunks.append(Chunk(
                    text=piece,
                    doc_id=doc.meta.get("id", "doc"),
                    chunk_index=idx,
                    meta=dict(doc.meta),
                ))
                idx += 1
            if start + self.chunk_size >= len(text):
                break
            start += step
        return chunks
