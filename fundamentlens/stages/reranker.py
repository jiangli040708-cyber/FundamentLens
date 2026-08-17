from typing import List

from .base import Reranker
from ..models import SearchResult


class PassthroughReranker(Reranker):
    """No-op. W3: swap for a cross-encoder reranker to lift precision."""
    def rerank(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        return results
