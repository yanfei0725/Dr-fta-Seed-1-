#!/usr/bin/env python3
"""CARM-X C6: 1/2/4/8-chunk long-range + multi-entity binding + multi-attribute retrieval.
严格 token 对齐 A/B 反事实配对，训练/留出实体与数字零重叠。
"""
import json, subprocess
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
BPE = ROOT / "tokenizer" / "sxpl_bpe.txt"
TOKCLI = ROOT / "build" / "sxpl_tok.exe"
OUT = ROOT / "data"
S = 32
BG = "背景资料：姓名、时间与地点字段供核对。编号与登记日期另行归档。本条为辅助说明不含答案。"

TRAIN = {
    "names": ["小明", "小李", "小华"],
    "cities": ["北京", "上海", "广州", "深圳"],
    "nums": [str(i) for i in range(11, 41)],
}
HOLD = {
    "names": ["小张", "小王", "小杰"],
    "cities": ["成都", "南京", "武汉", "重庆"],
    "nums": [str(i) for i in range(61, 99)],
}


def enc(strings):
    tmp_in, tmp_out = OUT / "_c6_in.txt", OUT / "_c6_out.txt"
    uniq = sorted(set(strings))
    tmp_in.write_text("\n".join(uniq) + "\n", encoding="utf-8")
    subprocess.run([str(TOKCLI), "verify", str(BPE), str(tmp_in), str(tmp_out)],
                   check=True, stdout=subprocess.DEVNULL)
    lines = tmp_out.read_text(encoding="utf-8").splitlines()
    res = {s: [int(x) for x in line.split() if x != ""] for s, line in zip(uniq, lines)}
    tmp_in.unlink(missing_ok=True); tmp_out.unlink(missing_ok=True)
    return res


def make_pairs(pool, chunks):
    """chunks: 1/2/4/8 -> pad with BG to reach (chunks-1)*S before the fact/question chunk."""
    n1, c1, v1 = pool["names"][0], pool["cities"][0], pool["nums"][0]
    n2, c2, v2 = pool["names"][1], pool["cities"][1], pool["nums"][1]
    # fact chunk then filler chunks then question chunk (last)
    # Pairs: (A-fact, B-fact) differ only in one fact token; question asks that fact.
    cases = [
        ("entity", f"{n1}住在{c1}。{n2}住在{c2}。", f"问：{n1}住在哪里？", c1, c2),
        ("number", f"仓库里有{v1}个箱子。", f"问：仓库里有几个箱子？", v1, v2),
        ("bind_temp", f"{n1}的温度为{v1}，{n2}的温度为{v2}。", f"问：{n2}的温度是多少？", v2, v1),
        ("bind_press", f"{n1}的压力为{v1}，{n2}的压力为{v2}。", f"问：{n1}的压力是多少？", v1, v2),
    ]
    out = []
    pad = ""
    for _ in range(chunks - 1):
        pad += BG
    for cat, fact, q, ans_a, ans_b in cases:
        ta, tb = f"<u>{pad}{fact}{q}<a><ans>{ans_a}", f"<u>{pad}{fact}{q}<a><ans>{ans_b}"
        if cat.startswith("bind"):
            tb = f"<u>{pad}{fact.replace(v1, '@').replace(v2, v1).replace('@', v2)}{q}<a><ans>{ans_b}"
        out.append((cat, chunks, ta, tb, ans_a, ans_b))
    return out


def build(raw, vocab):
    rows = []
    for cat, chunks, ta, tb, aa, ab in raw:
        ia, ib = vocab[ta], vocab[tb]
        aa_tok, ab_tok = vocab[aa], vocab[ab]
        if not aa_tok or not ab_tok or len(aa_tok) != 1 or len(ab_tok) != 1:
            continue
        L = max(len(ia), len(ib))
        ans_pos = L - 1
        if ans_pos // S + 1 != chunks:
            continue
        rows.append({
            "group": f"{cat}_L{chunks-1}",
            "len": L, "ans_pos": ans_pos,
            "a_ids": ia, "b_ids": ib,
            "ans_a": aa_tok, "ans_b": ab_tok,
            "a_text": ta, "b_text": tb,
        })
    return rows


def main():
    all_str = set()
    raw_tr, raw_ho = [], []
    for chunks in (1, 2, 4, 8):
        raw_tr += make_pairs(TRAIN, chunks)
        raw_ho += make_pairs(HOLD, chunks)
        for _, _, ta, tb, aa, ab in raw_tr + raw_ho:
            all_str.update([ta, tb, aa, ab])
    vocab = enc(all_str)
    tr = build(raw_tr, vocab)
    ho = build(raw_ho, vocab)
    for name, rows in (("train", tr), ("holdout", ho)):
        p = OUT / f"carm_c6_{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows), p)
        by = {}
        for r in rows:
            by[r["group"]] = by.get(r["group"], 0) + 1
        print("  groups:", by)


if __name__ == "__main__":
    main()
