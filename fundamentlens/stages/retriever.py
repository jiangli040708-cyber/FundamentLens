from typing import List

from .base import Retriever
from ..models import SearchResult


class DenseRetriever(Retriever):
    """Semantic search: embed the query, nearest-neighbours in the store.

    W3: extend this (or add a HybridRetriever) to blend BM25 lexical matches.
    """
    def attach(self, embedder, store, chunks=None):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int) -> List[SearchResult]:
        qv = self.embedder.embed([query])[0]
        return self.store.search(qv, top_k)


class HybridRetriever(Retriever):
    """Blend BM25 (lexical) + dense (semantic) into one ranked list."""
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.embedder = None
        self.store = None
        self._bm25 = None
        self._chunks = []
        self._idx = {}   # chunk.key -> 下标，O(1) 查下标（避免每次 list.index 全表扫）

    def attach(self, embedder, store, chunks=None):
        self.embedder = embedder
        self.store = store
        if chunks is None:
            chunks = store.chunks   # 老板没递，就自己去仓库架子上取
        if chunks:
            from rank_bm25 import BM25Okapi
            self._chunks = chunks
            self._idx = {c.key: i for i, c in enumerate(chunks)}   # 预建下标表
            self._bm25 = BM25Okapi([c.text.lower().split() for c in chunks])

    def retrieve(self, query: str, top_k: int) -> List[SearchResult]:
        alpha = self.alpha  # 向量检索权重，可做成类成员变量

        # 1.问向量
        qv = self.embedder.embed([query])[0]

        # 2.向量路候选，多拿候选 top_k*4
        dense_candidates = self.store.search(qv, top_k * 4)
        if not dense_candidates:
            return []

        # 3.字面路BM25打分
        query_tokens = query.lower().split()
        bm25_scores_all = self._bm25.get_scores(query_tokens)

        # 取出候选对应的向量原始分、对应bm25原始分
        vec_raw_scores = []
        bm25_raw_scores = []
        candidate_chunks = []
        for res in dense_candidates:
            chunk = res.chunk
            candidate_chunks.append(chunk)
            vec_raw_scores.append(res.score)
            idx = self._idx[chunk.key]   # O(1)：用预建的下标表，替代 list.index 全表扫
            bm25_raw_scores.append(bm25_scores_all[idx])

        # 4.归一化函数，做除零保护，缩放到0~1
        def normalize(scores: list[float]) -> list[float]:
            min_s = min(scores)
            max_s = max(scores)
            if abs(max_s - min_s) < 1e-9:
                return [0.5 for _ in scores]
            return [(s - min_s) / (max_s - min_s) for s in scores]

        vec_norm = normalize(vec_raw_scores)
        bm25_norm = normalize(bm25_raw_scores)

        # 5.合并加权分数
        hybrid_items = []
        for i, chunk in enumerate(candidate_chunks):
            final_score = alpha * vec_norm[i] + (1 - alpha) * bm25_norm[i]
            hybrid_items.append((chunk, final_score))

        # 6.按final降序，取top_k，组装SearchResult返回
        hybrid_items.sort(key=lambda x: x[1], reverse=True)
        take = hybrid_items[:top_k]
        return [SearchResult(chunk=c, score=s) for c, s in take]
