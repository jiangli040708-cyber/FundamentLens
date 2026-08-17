"""End-to-end smoke test: ingest the sample data, then ask a question.

No API key, no model download — only numpy + faiss + pyyaml needed.
Run from the project root:  python tests/test_smoke.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fundamentlens.config import load_config
from fundamentlens.pipeline import RAGPipeline


def main():
    pipe = RAGPipeline(load_config("config/pipeline.yaml"))
    n = pipe.ingest()  # loads everything in data/
    print(f"[1] ingested {n} chunks")

    answer = pipe.ask("How does Apple make money?")
    print("[2] answer:\n")
    print(answer)

    assert n > 0, "没有 ingest 到任何 chunk —— 检查 data/ 里是否有样例文本"
    print("\n[OK] smoke test passed")


if __name__ == "__main__":
    main()
