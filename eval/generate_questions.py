"""老师脚本 v3：批量生成 ground truth —— 随机抽段 -> LLM 判断 -> 存进文件。

流程：
- 遍历 data/ 下所有 .txt（24 家公司）
- 每家公司随机抽几段，让「老师」判断值不值 + 题型(数字/叙事) + 难度 + 问题/答案
- 数字题：抠数字回原文校验（防幻觉）→ 通过就存进 ground_truth.jsonl（喂给 evaluate.py）
- 叙事题：存进 ground_truth_narrative.jsonl（判分走第二轨，暂不评测）
- 再跑一次会在已有基础上继续追加（不覆盖，编号往后顺）

怎么用: python eval/generate_questions.py [每家公司抽几段]
"""
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from openai import OpenAI

from fundamentlens.config import load_config
from fundamentlens.models import Document
from fundamentlens.stages.chunker import FixedSizeChunker

NUMERIC_PATH = Path("eval/ground_truth.jsonl")
NARRATIVE_PATH = Path("eval/ground_truth_narrative.jsonl")

PROMPT_TPL = (
    "You are a value-investing analyst building an exam for a financial RAG system.\n"
    "Below is ONE passage from {ticker}'s 10-K filing.\n\n"
    "Decide whether this passage is worth turning into an exam question.\n"
    "- worth_it=false if it is boilerplate (legal disclaimers, signatures, risk boilerplate, table of contents).\n"
    "- ALSO worth_it=false if no real value-investing analyst would ask about it "
    "(e.g. routine IT licensing terms like CALs, security-incident dates, generic legalese).\n"
    "- If worth_it=true, write ONE question answerable using ONLY this passage, and give the exact answer.\n"
    "- CRITICAL: the question MUST name the company (or a unique subsidiary/product), e.g. 'What was Microsoft's net income...' "
    "NOT 'What was the total lease liabilities...'. The question will search a multi-company corpus, so it must say WHICH company.\n"
    "- type='numeric' if the answer is a specific number (a financial metric, amount, count, or date) — "
    "give the number WITH its unit (e.g. '$133,749 million', not just '$133,749').\n"
    "- type='narrative' if the answer is a concept/explanation (e.g. a business-model change, an accounting policy) — "
    "give the answer as a full sentence stating the fact.\n"
    "- difficulty = how hard it is for a search system to find the chunk that answers this: "
    "easy (a unique number sits in one obvious place), medium, or hard (answer spread across narrative, needs synthesis).\n\n"
    "Passage:\n{passage}\n\n"
    'Return JSON only: {{"worth_it": bool, "type": "numeric|narrative", "difficulty": "easy|medium|hard", "question": "...", "answer": "..."}}'
)


def extract_number(s: str):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    return m.group(0) if m else None


def load_existing(path: Path) -> list:
    """读已有 jsonl（不存在则空列表）。"""
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ticker_of(stem: str) -> str:
    """'msft_10k' -> 'MSFT'。"""
    return stem.split("_")[0].upper()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    config = load_config("config/pipeline.yaml")
    t = config["question_generator"]
    client = OpenAI(base_url=t["base_url"], api_key=os.environ[t["api_key_env"]])

    chunker = FixedSizeChunker(chunk_size=1200, overlap=200)
    per_company = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    files = sorted(Path("data").glob("*.txt"))

    # 读已有，接着往后编号（数字题、叙事题各用各的编号）
    numeric_rows = load_existing(NUMERIC_PATH)
    narrative_rows = load_existing(NARRATIVE_PATH)
    n_num = len(numeric_rows)
    r_num = len(narrative_rows)

    kept_num = kept_nar = 0
    for fp in files:
        ticker = ticker_of(fp.stem)
        text = fp.read_text(encoding="utf-8", errors="replace")
        doc = Document(text=text, meta={"id": fp.stem, "ticker": ticker})
        chunks = chunker.chunk(doc)
        sample = random.sample(chunks, min(per_company, len(chunks)))

        for c in sample:
            prompt = PROMPT_TPL.format(ticker=ticker, passage=c.text)
            resp = client.chat.completions.create(
                model=t["model"],
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            try:
                out = json.loads(resp.choices[0].message.content)
            except json.JSONDecodeError:
                continue
            if not out.get("worth_it"):
                continue

            qtype = out.get("type", "numeric")
            question = out.get("question", "")
            answer = out.get("answer", "")
            difficulty = out.get("difficulty", "?")
            source_file = f"data/{fp.name}"

            if qtype == "numeric":
                num = extract_number(answer)
                if num is None or num not in c.text:
                    continue  # 数字不在原文 = 幻觉，丢弃
                n_num += 1
                numeric_rows.append({
                    "id": f"q{n_num:03d}", "question": question,
                    "gold_facts": [answer], "source_ticker": ticker,
                    "source_file": source_file, "type": "numeric", "difficulty": difficulty,
                })
                kept_num += 1
                print(f"[N] q{n_num:03d} {ticker:>5} {difficulty:>6}  {question[:60]}")
            else:
                r_num += 1
                narrative_rows.append({
                    "id": f"n{r_num:03d}", "question": question, "answer": answer,
                    "source_ticker": ticker, "source_file": source_file,
                    "type": "narrative", "difficulty": difficulty,
                })
                kept_nar += 1
                print(f"[R] n{r_num:03d} {ticker:>5} {difficulty:>6}  {question[:60]}")

    # 一次性写盘（读到的旧行 + 新行一起写回）
    NUMERIC_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in numeric_rows) + "\n",
        encoding="utf-8",
    )
    NARRATIVE_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in narrative_rows) + "\n",
        encoding="utf-8",
    )

    print(f"\n本次新增：数字题 {kept_num} 条，叙事题 {kept_nar} 条")
    print(f"累计：数字题 {len(numeric_rows)} 条 -> {NUMERIC_PATH}")
    print(f"     叙事题 {len(narrative_rows)} 条 -> {NARRATIVE_PATH}")


if __name__ == "__main__":
    main()
