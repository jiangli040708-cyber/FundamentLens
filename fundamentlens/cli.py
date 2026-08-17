import argparse

from dotenv import load_dotenv

from .config import load_config
from .pipeline import RAGPipeline


def main(argv=None):
    load_dotenv()  # 把 .env 里的 KEY=VALUE 抄进「环境变量柜子」
    p = argparse.ArgumentParser(description="FundamentLens RAG pipeline")
    p.add_argument("--config", default="config/pipeline.yaml")
    p.add_argument("command", choices=["ingest", "ask"], help="ingest 建索引 / ask 提问")
    p.add_argument("input", nargs="?", default="", help="ingest 时的源 / ask 时的问题")
    args = p.parse_args(argv)

    pipe = RAGPipeline(load_config(args.config))

    if args.command == "ingest":
        n = pipe.ingest(args.input)
        pipe.store.save("data/index")                    # ← 新增：建完目录，抄进柜子（磁盘）
        print(f"ingested {n} chunks")
    else:
        pipe.store.load("data/index")                    # ← 新增：从柜子翻出目录
        pipe.retriever.attach(pipe.embedder, pipe.store) # ← 新增：把工具挂到检索工人身上
        print(pipe.ask(args.input))
