"""Assemble the stages from config and expose ingest / ask."""
from .config import build_stage


class RAGPipeline:
    def __init__(self, config: dict):
        s = config["stages"]
        self.loader = build_stage(s["loader"])
        self.chunker = build_stage(s["chunker"])
        self.embedder = build_stage(s["embedder"])
        self.store = build_stage(s["store"])
        self.retriever = build_stage(s["retriever"])
        self.reranker = build_stage(s["reranker"])
        self.generator = build_stage(s["generator"])
        self.top_k = int(config.get("top_k", 4))

    def ingest(self, source: str = "") -> int:
        """Load -> chunk -> embed -> store. Returns number of chunks stored."""
        chunks = []
        for doc in self.loader.load(source):
            chunks.extend(self.chunker.chunk(doc))
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        # Retriever needs references to embedder + store (built before it).
        if hasattr(self.retriever, "attach"):
            self.retriever.attach(self.embedder, self.store, chunks)
        return len(chunks)

    def ask(self, query: str) -> str:
        results = self.retriever.retrieve(query, self.top_k)
        results = self.reranker.rerank(query, results)
        chunks = [r.chunk for r in results]
        return self.generator.generate(query, chunks)
