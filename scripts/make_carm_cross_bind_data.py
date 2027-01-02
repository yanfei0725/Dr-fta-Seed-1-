"""CARM-X §5 交叉属性绑定验收数据：两实体 × 两属性 × 两数值交叉排列。

Chunk 1: A 的温度为 17，B 的温度为 29。
Chunk 2: A 的压力为 41，B 的压力为 53。
Chunk 3: 询问 B 的温度 / A 的压力（答案必须来自不同属性与不同实体）。
A/B 严格 token 对齐，仅答案 token 不同，实体数字零泄漏。

用法：python scripts/make_carm_cross_bind_data.py
输出：data/carm_cross_bind.jsonl
"""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(r"K:\SXPL4D")
TK = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
ID_U, ID_A, ID_ANS = TK.token_to_id("<u>"), TK.token_to_id("<a>"), TK.token_to_id("<ans>")

ENT_A, ENT_B = "小张", "小王"
ATTR_T, ATTR_P = "温度", "压力"
V_T1, V_T2, V_P1, V_P2 = "17", "29", "41", "53"


def make_pair(q_entity, q_attr, ans):
    clean = (f"{ENT_A}的{ATTR_T}为{V_T1}。{ENT_B}的{ATTR_T}为{V_T2}。"
             f"{ENT_A}的{ATTR_P}为{V_P1}。{ENT_B}的{ATTR_P}为{V_P2}。"
             f"问：{q_entity}的{q_attr}是多少？")
    body = TK.encode(clean).ids
    a_ans = TK.encode(ans[0]).ids
    b_ans = TK.encode(ans[1]).ids
    assert len(a_ans) == len(b_ans) == 1, "答案须为单 token"
    ia = [ID_U] + body + [ID_A, ID_ANS] + a_ans
    ib = [ID_U] + body + [ID_A, ID_ANS] + b_ans
    assert len(ia) == len(ib), "A/B 长度必须对齐"
    ta = f"<u>{clean}<a><ans>{ans[0]}"
    tb = f"<u>{clean}<a><ans>{ans[1]}"
    return {
        "group": f"cross_{q_entity}_{q_attr}",
        "len": len(ia),
        "ans_pos": len(ia) - 1,
        "a_ids": ia, "b_ids": ib,
        "ans_a": [ia[-1]], "ans_b": [ib[-1]],
        "a_text": ta, "b_text": tb,
    }


pairs = [
    make_pair(ENT_B, ATTR_T, (V_T2, V_T1)),  # 问 B 温度 -> 29 vs 17
    make_pair(ENT_A, ATTR_P, (V_P1, V_P2)),  # 问 A 压力 -> 41 vs 53
    make_pair(ENT_B, ATTR_P, (V_P2, V_P1)),  # 问 B 压力 -> 53 vs 41
    make_pair(ENT_A, ATTR_T, (V_T1, V_T2)),  # 问 A 温度 -> 17 vs 29
]

out = ROOT / "data" / "carm_cross_bind.jsonl"
out.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
print(f"wrote {len(pairs)} cross-binding pairs -> {out}")
for p in pairs:
    print(" ", p["group"], p["len"], p["a_text"])
