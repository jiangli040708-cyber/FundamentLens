"""裁判（judge）实现：给「问题 + 标准答案 + 学生答案」判分。

两种实现，靠 config 的 judge.type 切换：
- NumberMatchJudge：免费弱版，只查数字串在不在学生答案里（会假命中/假漏）
- LLMJudge：稳版，让大模型读三段文本判对错，给一句理由
"""
import json
import os
import re
from typing import List

from .base import Judge


def extract_number(fact: str) -> str:
    """从得分点里抠出「数字」来搜。例: "$112,010 million" -> "112,010"。"""
    m = re.search(r"\d[\d,]*(?:\.\d+)?", fact)
    return m.group(0) if m else fact


class NumberMatchJudge(Judge):
    """免费弱版：查得分点的数字串有没有出现在学生答案里。快，但会假命中/假漏。"""
    def judge(self, question: str, gold_facts: List[str], answer: str) -> dict:
        nums = [extract_number(f) for f in gold_facts]
        correct = any(n in answer for n in nums)
        reason = f"数字{'出现在' if correct else '没出现在'}学生答案里"
        return {"correct": correct, "reason": reason}


class LLMJudge(Judge):
    """稳版：让 LLM 读「问题 + 标准答案 + 学生答案」，判对错并给一句理由。"""
    def __init__(self, model: str = "deepseek-chat",
                 base_url: str | None = None,
                 api_key_env: str = "DEEPSEEK_API_KEY"):
        self.model = model
        self.base_url = base_url
        self.api_key = os.environ[api_key_env]

    def judge(self, question: str, gold_facts: List[str], answer: str) -> dict:
        from openai import OpenAI
        gold = " | ".join(gold_facts)
        prompt = (
            "You are a strict grader grading a financial RAG system's answer.\n"
            f"Question: {question}\n"
            f"Correct answer (ground truth): {gold}\n"
            f"Student's answer: {answer}\n\n"
            "Is the student's answer correct?\n"
            "- CORRECT if it states the ground-truth fact(s). Accept different number formatting "
            "($71,383 million = $71.4 billion), rounding, or rephrasing, as long as the figure and fact are right.\n"
            "- WRONG if it gives a different figure, answers the wrong thing, or says the information is "
            "unavailable when the ground truth exists.\n\n"
            'Return JSON only: {"correct": true or false, "reason": "one short sentence"}'
        )
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        out = json.loads(resp.choices[0].message.content)
        return {"correct": bool(out["correct"]), "reason": out.get("reason", "")}
