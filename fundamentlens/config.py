"""Config loading + the stage registry.

The registry is what makes the pipeline pluggable: a YAML file names each
stage by a string, and build_stage() turns that string into a class instance.
Add a stage -> add a class + one line in REGISTRY.
"""
from pathlib import Path

import yaml

from .stages import loader, chunker, embedder, store, retriever, reranker, generator, judge

REGISTRY = {
    "LocalTextLoader": loader.LocalTextLoader,
    "SecEdgarLoader": loader.SecEdgarLoader,
    "FixedSizeChunker": chunker.FixedSizeChunker,
    "HashEmbedder": embedder.HashEmbedder,
    "OpenAIEmbedder": embedder.OpenAIEmbedder,
    "FaissStore": store.FaissStore,
    "DenseRetriever": retriever.DenseRetriever,
    "HybridRetriever": retriever.HybridRetriever,
    "PassthroughReranker": reranker.PassthroughReranker,
    "MockGenerator": generator.MockGenerator,
    "OpenAIGenerator": generator.OpenAIGenerator,
    "NumberMatchJudge": judge.NumberMatchJudge,
    "LLMJudge": judge.LLMJudge,
}


def build_stage(cfg: dict):
    name = cfg["type"]
    if name not in REGISTRY:
        raise KeyError(f"未知 stage 类型: {name}（可选：{sorted(REGISTRY)}）")
    return REGISTRY[name](**cfg.get("params", {}))


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
