"""CARM-X §5 / SXPL-DFR L_cons: conditional invariance & equivariance data.

Equivalent wording => invariant decision (paraphrase pair with same gold answer).
Changed fact       => changed decision (counterfactual pair with different gold answer).

Each record is a 4-row group:
  a0: original wording, fact A, answer A
  a1: paraphrased wording, fact A, answer A   (invariance target)
  b0: original wording, fact B, answer B
  b1: paraphrased wording, fact B, answer B   (invariance target)
All four sequences are token-aligned to the same length via the shared protocol.

Usage: python scripts/make_carm_cons_data.py
Output: data/carm_cons.jsonl
"""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(r"K:\SXPL4D")
TK = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
ID_U, ID_A, ID_ANS = TK.token_to_id("<u>"), TK.token_to_id("<a>"), TK.token_to_id("<ans>")

FACTS = [
    ("小明住在北京。", "小明居住在上海。", "小明住在哪里？", "北京", "上海"),
    ("小红在广州工作。", "小红在深圳工作。", "小红在哪里工作？", "广州", "深圳"),
    ("甲缸温度是17。", "甲缸温度是29。", "甲缸温度是多少？", "17", "29"),
    ("乙罐压力为41。", "乙罐压力为53。", "乙罐压力是多少？", "41", "53"),
    ("小赵住在天津。", "小赵住在重庆。", "小赵住在哪里？", "天津", "重庆"),
]
# Paraphrase templates: keep the same fact/answer, vary only the surface wording.
PARA_Q = [
    "请问：{q}",
    "请回答：{q}",
    "{q}请作答。",
]


def build(fact, question, ans):
    body = TK.encode(fact + question).ids
    a_ids = TK.encode(ans).ids
    assert len(a_ids) == 1, f"answer must be one token: {ans}"
    ids = [ID_U] + body + [ID_A, ID_ANS] + a_ids
    return ids, f"<u>{fact}{question}<a><ans>{ans}"


def main():
    out = []
    for gi, (fa, fb, q, aa, ab) in enumerate(FACTS):
        for pi, pq in enumerate(PARA_Q):
            q_p = pq.format(q=q)
            rows = []
            for fact, ans in ((fa, aa), (fb, ab)):
                for qq in (q, q_p):
                    ids, text = build(fact, qq, ans)
                    rows.append((ids, text, ans))
            L = max(len(r[0]) for r in rows)
            # Pad with <mask>=4 so all 4 rows share identical length and answer slot.
            PAD = 4
            padded = []
            for ids, text, ans in rows:
                pad = L - len(ids)
                padded.append((ids + [PAD] * pad, text, ans, len(ids) - 1))
            out.append({
                "group": f"cons_{gi}_{pi}",
                "len": L,
                "ans_pos": padded[0][3],
                "a_ids": padded[0][0], "a_text": padded[0][1], "ans_a": [TK.token_to_id(padded[0][2])],
                "a1_ids": padded[1][0], "a1_text": padded[1][1], "ans_a1": [TK.token_to_id(padded[1][2])],
                "b_ids": padded[2][0], "b_text": padded[2][1], "ans_b": [TK.token_to_id(padded[2][2])],
                "b1_ids": padded[3][0], "b1_text": padded[3][1], "ans_b1": [TK.token_to_id(padded[3][2])],
                "a1_pos": padded[1][3], "b_pos": padded[2][3], "b1_pos": padded[3][3],
            })
    path = ROOT / "data" / "carm_cons.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} groups ({len(out) * 4} sequences) to {path}")


if __name__ == "__main__":
    main()
