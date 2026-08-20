"""评估脚本：跑「检索 → 学生作答 → 判分」完整链路，算两个率。

- 检索命中率：答案块有没有被捞回来（数字在块里）——只对「数字题」有意义
- 答案正确率：裁判判「学生答案对不对」（裁判类型由 config 的 judge.type 决定）

两种题型（字段不一样）：
- 数字题（ground_truth.jsonl）：标准答案是 gold_facts（一串数字），用「数字匹配」判检索命中
- 叙述题（ground_truth_narrative.jsonl）：标准答案是 answer（一段话），没有数字，
  检索命中不适用（等以后做「chunk 标签制」再精确判），这里只判答案对不对

怎么用（在项目根目录下）:
    python eval/evaluate.py
"""
import json
import sys
from pathlib import Path

# 让 `import fundamentlens` 能找到项目根目录（脚本在 eval/ 子目录里，得往上跳一层）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

from fundamentlens.config import load_config, build_stage
from fundamentlens.pipeline import RAGPipeline
from fundamentlens.stages.judge import extract_number


def gold_facts_of(gt: dict) -> list[str]:
    """把两种题型的「标准答案」统一成列表，方便喂给裁判。

    - 数字题：gold_facts 本来就是个列表，直接用
    - 叙述题：answer 是一段话，包成单元素列表
    """
    if "gold_facts" in gt:
        return gt["gold_facts"]
    return [gt["answer"]]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # 修 Windows 终端中文乱码
    load_dotenv()
    config = load_config("config/pipeline.yaml")
    pipe = RAGPipeline(config)

    # 复用 cli.py 里 ask 分支的两步：从磁盘读回索引 + 给检索工人挂上工具
    pipe.store.load("data/index")
    pipe.retriever.attach(pipe.embedder, pipe.store)

    judge = build_stage(config["judge"])  # 裁判积木：config 里换 judge.type 就换实现
    top_k = pipe.top_k

    # 两摞卷子都收进来：数字题 20 + 叙述题 16 = 36
    gt_files = [
        Path("eval/ground_truth.jsonl"),
        Path("eval/ground_truth_narrative.jsonl"),
    ]
    entries = []
    for p in gt_files:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))

    hits = 0       # 检索命中（只数字题）
    hit_total = 0  # 数字题数量（检索命中率的分母）
    correct = 0    # 判分正确（36 题全算）
    total = len(entries)

    for gt in entries:
        is_numeric = "gold_facts" in gt  # 只有数字题才判检索命中
        gold = gold_facts_of(gt)

        # 1) 检索 + 重排
        results = pipe.retriever.retrieve(gt["question"], top_k)
        results = pipe.reranker.rerank(gt["question"], results)
        chunks = [r.chunk for r in results]

        # 2) 检索命中：数字题——捞回的块里有没有这个数字
        is_hit = None
        if is_numeric:
            hit_total += 1
            nums = [extract_number(f) for f in gold]
            is_hit = any(n in r.chunk.text for r in results for n in nums)
            hits += is_hit

        # 3) 学生作答 + 4) 裁判判分
        answer = pipe.generator.generate(gt["question"], chunks)
        verdict = judge.judge(gt["question"], gold, answer)
        is_correct = verdict["correct"]
        reason = verdict.get("reason", "")
        correct += is_correct

        # 打印：检索命中（数字题才有 HIT/MISS，叙述题画「-」）+ 判分（全题）
        if is_numeric:
            r_tag = "HIT " if is_hit else "MISS"
        else:
            r_tag = "  - "
        a_tag = "对" if is_correct else "错"
        print(f"[{r_tag}/{a_tag}] {gt['id']}  {gt['source_ticker']:>5}  {gt['question'][:48]}")
        print(f"        答: {answer.strip()[:68]}  [{reason}]")

    rate = hits / hit_total if hit_total else 0.0
    arate = correct / total if total else 0.0
    print(f"\n检索命中率: {hits}/{hit_total} = {rate:.1%}   (只数字题, top_k={top_k})")
    print(f"答案正确率: {correct}/{total} = {arate:.1%}   (36 题, judge={config['judge']['type']})")


if __name__ == "__main__":
    main()
