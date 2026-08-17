import os
from typing import List

from .base import Generator
from ..models import Chunk


class MockGenerator(Generator):
    """No API key needed: echoes the retrieved context so you can see the chain works."""
    def generate(self, query: str, chunks: List[Chunk]) -> str:
        if not chunks:
            return "（没有检索到相关内容）"
        lines = []
        for i, c in enumerate(chunks, 1):
            ticker = c.meta.get("ticker", c.doc_id)
            lines.append(f"[top-{i} | {ticker}] {c.text[:180]}...")
        return ("这是 Mock 生成器（还没接 LLM）。检索到的片段如下，"
                "接上 OPENAI_API_KEY 后由 LLM 基于它们真正作答：\n\n" + "\n\n".join(lines))


class OpenAIGenerator(Generator):
    """Real answer via OpenAI chat (set OPENAI_API_KEY env var)."""
    def __init__(self, model: str = "gpt-4o-mini",
             base_url: str | None = None,
             api_key_env: str = "OPENAI_API_KEY",
             system: str = "You are a value-investing research assistant. "
                           "Answer using ONLY the provided context; say so if it is not there."):
        self.model = model
        self.base_url = base_url                # 地址：哪栋楼（DeepSeek 的门）
        self.api_key = os.environ[api_key_env]  # 钥匙：按名字去环境里取
        self.system = system                    # 原来的提示词，保留

    def generate(self, query: str, chunks: List[Chunk]) -> str:
        from openai import OpenAI
        context = "\n\n".join(f"[{c.meta.get('ticker', c.doc_id)}] {c.text}" for c in chunks)
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)  # 拿着「地址+钥匙」去开门
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        )
        return resp.choices[0].message.content
