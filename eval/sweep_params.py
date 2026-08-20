"""参数表脚本：扫 alpha × top_k，算检索命中率（数字在块里）。

只做检索这一层（重排是 Passthrough，不影响结果），不做学生作答/判分——
参数表要回答的是「这组 alpha/top_k 捞得准不准」。

怎么用（在项目根目录下）:
    python eval/sweep_params.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from fundamentlens.config import load_config
from fundamentlens.pipeline import RAGPipeline
from fundamentlens.stages.judge import extract_number


def main() -> None:
    load_dotenv()
    config = load_config("config/pipeline.yaml")
    pipe = RAGPipeline(config)
    pipe.store.load("data/index")
    pipe.retriever.attach(pipe.embedder, pipe.store)

    gt = [json.loads(l) for l in Path("eval/ground_truth.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    queries = [g["question"] for g in gt]
    qnums = {g["question"]: [extract_number(f) for f in g["gold_facts"]] for g in gt}
    total = len(queries)

    # 预嵌入：把每个问题 embed 一次，检索时复用（embed 是瓶颈，一次 4 秒）
    print(f"预嵌入 {total} 个问题...", flush=True)
    orig_embed = pipe.embedder.embed
    vecs = {}
    for i, q in enumerate(queries):
        vecs[q] = orig_embed([q])[0]
        print(f"  {i + 1}/{total}", flush=True)

    def cached_embed(texts):
        # 注意：不能写 vecs.get(t, orig_embed([t])[0]) —— 那会把 default 先算出来，
        # 等于每次都真的 embed 一次。要先判断 key 在不在，再决定要不要 embed。
        out = []
        for t in texts:
            if t in vecs:
                out.append(vecs[t])
            else:
                out.append(orig_embed([t])[0])
        return out

    pipe.embedder.embed = cached_embed

    def hit(top_k: int) -> int:
        h = 0
        for q in queries:
            rs = pipe.retriever.retrieve(q, top_k)
            if any(n in r.chunk.text for r in rs for n in qnums[q]):
                h += 1
        return h

    alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
    top_ks = [4, 8, 16]

    print()
    print("=" * 56)
    print("参数表：alpha × top_k → 检索命中率（数字在块里）")
    print("=" * 56)
    print(f"{'alpha':>6} | " + " | ".join(f"k={k}" for k in top_ks))
    print("-" * 56)

    rows = []
    for a in alphas:
        pipe.retriever.alpha = a
        cells = []
        for tk in top_ks:
            cells.append(hit(tk) / total)
        rows.append(cells)
        print(f"{a:>6} | " + " | ".join(f"{c:>5.1%}" for c in cells), flush=True)

    print("=" * 56)
    print(f"共 {total} 题。")
    print("alpha=0 纯字面(BM25)；alpha=1 纯向量(dense)；0.5 各半。")
    print("k=8 是当前 config 的 top_k。")


if __name__ == "__main__":
    main()
