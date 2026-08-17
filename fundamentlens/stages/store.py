from typing import List

import numpy as np

from .base import VectorStore
from ..models import Chunk, SearchResult


class FaissStore(VectorStore):
    """Flat L2 index (brute force) — plenty for tens of thousands of chunks.

    W4: swap this for a pgvector-backed store (same interface) for a real
    persistent DB. That swap is exactly what the pluggable design is for.
    """
    def __init__(self):
        self.index = None
        self.chunks: List[Chunk] = []

    def _ensure(self, dim: int):
        if self.index is None:
            import faiss
            self.index = faiss.IndexFlatL2(dim)

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        self._ensure(vectors.shape[1])
        self.index.add(vectors.astype("float32"))
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int) -> List[SearchResult]:
        if self.index is None or not self.chunks:
            return []
        q = query_vector.astype("float32").reshape(1, -1)
        distances, indices = self.index.search(q, min(top_k, len(self.chunks)))
        results = []
        for d, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(chunk=self.chunks[int(idx)], score=float(-d)))
        return results
    
    def save(self, path: str) -> None:
        """把内存里的索引 + chunks 写到磁盘（两个文件）。"""
        import faiss
        import pickle
        faiss.write_index(self.index, path + ".index")   # 存数字索引
        with open(path + ".chunks", "wb") as f:          # 存文本块
            pickle.dump(self.chunks, f)

    def load(self, path: str) -> None:
        """从磁盘读回索引 + chunks。"""
        import faiss
        import pickle
        self.index = faiss.read_index(path + ".index")   # 读数字索引
        with open(path + ".chunks", "rb") as f:          # 读文本块
            self.chunks = pickle.load(f)
