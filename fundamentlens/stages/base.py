"""Abstract contracts for every pipeline stage.

The whole design idea: each stage is a class with one job and a fixed
interface. To swap a stage you write a new class with the same interface
and point the config at it — nothing else changes.
"""
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from ..models import Chunk, Document, SearchResult


class FilingLoader(ABC):
    """Turn a raw source (a ticker, a file path, a directory) into Documents."""
    @abstractmethod
    def load(self, source: str = "") -> List[Document]:
        ...


class Chunker(ABC):
    """Split one Document into Chunks."""
    @abstractmethod
    def chunk(self, doc: Document) -> List[Chunk]:
        ...


class Embedder(ABC):
    """Map a list of texts to dense vectors (rows == texts)."""
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        ...


class VectorStore(ABC):
    """Store vectors and answer dense similarity queries."""
    @abstractmethod
    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        ...

    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int) -> List[SearchResult]:
        ...


class Retriever(ABC):
    """Given a query, return the top_k most relevant chunks."""
    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> List[SearchResult]:
        ...


class Reranker(ABC):
    """Re-order candidate chunks to improve precision."""
    @abstractmethod
    def rerank(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        ...


class Generator(ABC):
    """Produce the final answer from a query and the retrieved chunks."""
    @abstractmethod
    def generate(self, query: str, chunks: List[Chunk]) -> str:
        ...


class Judge(ABC):
    """Grade an answer: given the question, the gold facts, and the student's
    answer, return whether it's correct plus a one-line reason."""
    @abstractmethod
    def judge(self, question: str, gold_facts: List[str], answer: str) -> dict:
        ...
