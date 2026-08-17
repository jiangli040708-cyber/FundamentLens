import os
import hashlib
from typing import List

import numpy as np

from .base import Embedder


class HashEmbedder(Embedder):
    """Deterministic dummy embedder — runs with NO API key and NO model download.

    It hashes each word into a bucket so the pipeline can run end to end as a
    smoke test. NOT semantically meaningful; swap for OpenAIEmbedder when you
    have an API key. This is the "two implementations, one interface" idea.
    """
    def __init__(self, dim: int = 384):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype="float32")
        for i, t in enumerate(texts):
            for word in t.lower().split():
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                out[i, h % self._dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return (out / norms).astype("float32")


class OpenAIEmbedder(Embedder):
    """Real embeddings via the OpenAI API (set OPENAI_API_KEY env var)."""
    def __init__(self, model: str = "text-embedding-3-small",
             base_url: str | None = None,
             api_key_env: str = "OPENAI_API_KEY",
             dim: int = 1536):
        self.model = model
        self.base_url = base_url                # 地址：哪栋楼
        self.api_key = os.environ[api_key_env]  # 钥匙：按「格子名字」去环境里取
        self._dim = dim                          # 维度：不再写死 1536

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: List[str]) -> np.ndarray:
        from openai import OpenAI
        import time
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        batch_size = 100
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = client.embeddings.create(model=self.model, input=batch)
            all_vecs.extend(d.embedding for d in resp.data)
            time.sleep(1)                      # 每批之间歇 1 秒（限速）
        return np.array(all_vecs, dtype="float32")