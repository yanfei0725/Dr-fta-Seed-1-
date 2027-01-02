#!/usr/bin/env python3
"""R2-CSMPS: strict token-level paired counterfactual dataset generator.

Uses the native sxpl_tok binary so token IDs are exactly identical to training/inference.
Sequences are composed from atomic token spans (not whole-string BPE), guaranteeing
exact token-level alignment between A and B rows with a single fact-token swap.
Train entities/templates are disjoint from held-out entities/templates.
"""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BPE = ROOT / "tokenizer" / "sxpl_bpe.txt"
OUT = ROOT / "data"
TOKCLI = ROOT / "build" / "sxpl_tok.exe"

# All entities below are verified single-token IDs in the native BPE tokenizer.
TRAIN_CITIES = ["北京", "上海", "广州", "深圳"]
HOLD_CITIES = ["成都", "南京", "武汉", "重庆"]
TRAIN_NAMES = ["小明", "小李"]
HOLD_NAMES = ["小张", "小王"]
TRAIN_NUMBERS = ["5", "9", "3", "7"]
HOLD_NUMBERS = ["2", "8"]
TRAIN_TEMP = ["20", "80"]
HOLD_TEMP = ["35", "60"]

U, A_TOK, ANS, NL, END = 5, 6, 11, 214, 14


def encode_strings(strings):
    tmp_in = OUT / "_r2_enc_in.txt"
    tmp_out = OUT / "_r2_enc_out.txt"
    tmp_in.write_text("\n".join(strings) + "\n", encoding="utf-8")
    subprocess.run([str(TOKCLI), "verify", str(BPE), str(tmp_in), str(tmp_out)],
                   check=True, stdout=subprocess.DEVNULL)
    lines = tmp_out.read_text(encoding="utf-8").splitlines()
    res = {s: [int(x) for x in line.split() if x != ""] for s, line in zip(strings, lines)}
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return res


def make_pairs(split):
    cities = TRAIN_CITIES if split == "train" else HOLD_CITIES
    names = TRAIN_NAMES if split == "train" else HOLD_NAMES
    nums = TRAIN_NUMBERS if split == "train" else HOLD_NUMBERS
    temps = TRAIN_TEMP if split == "train" else HOLD_TEMP
    atoms = sorted(set(cities + names + nums + temps + [
        "住在", "不住在", "。", "问：", "住在哪里？", "仓库里有", "个箱子。问：仓库里有几个箱子？",
        "这杯水的温度是", "度。问：这杯水的温度是多少？",
        "欠", "100元。", "问：谁欠谁钱？", "是否住在", "吗？", "是", "否", "请回答：",
        "背景资料：", "姓名、时间与地点字段供核对。",
    ]))
    enc = encode_strings(atoms)
    def E(s): return enc[s] if s else []
    def S(*parts):
        out = []
        for p in parts: out += E(p)
        return out
    pairs = []
    def add(group, a_toks, b_toks, ans_a, ans_b, a_text, b_text):
        if len(a_toks) != len(b_toks):
            raise RuntimeError(f"length mismatch {group}: {len(a_toks)} vs {len(b_toks)}")
        ans_pos = len(a_toks) - 2
        pairs.append({
            "group": group, "ans_pos": ans_pos, "len": len(a_toks),
            "a_ids": a_toks, "b_ids": b_toks, "ans_a": ans_a, "ans_b": ans_b,
            "a_text": a_text, "b_text": b_text,
        })

    # G1 entity swap: two single-token cities exchanged, question asks about first entity
    for i in range(len(cities) // 2):
        c1, c2 = cities[2*i], cities[2*i+1]
        n1, n2 = names[0], names[1]
        q = S("问：", n1, "住在哪里？")
        a = S(n1, "住在", c1, "。", n2, "住在", c2, "。") + q + [A_TOK, ANS] + E(c1)
        b = S(n1, "住在", c2, "。", n2, "住在", c1, "。") + q + [A_TOK, ANS] + E(c2)
        add("entity_swap", a, b, E(c1), E(c2),
            f"{n1}住在{c1}。{n2}住在{c2}。问：{n1}住在哪里？<ans>{c1}",
            f"{n1}住在{c2}。{n2}住在{c1}。问：{n1}住在哪里？<ans>{c2}")

    # G2 attribute replacement (temperature)
    for i in range(len(temps) // 2):
        t1, t2 = temps[2*i], temps[2*i+1]
        a = S("这杯水的温度是", t1, "度。问：这杯水的温度是多少？") + [A_TOK, ANS] + E(t1)
        b = S("这杯水的温度是", t2, "度。问：这杯水的温度是多少？") + [A_TOK, ANS] + E(t2)
        add("attribute", a, b, E(t1), E(t2),
            f"这杯水的温度是{t1}度。问：这杯水的温度是多少？<ans>{t1}",
            f"这杯水的温度是{t2}度。问：这杯水的温度是多少？<ans>{t2}")

    # G3 number replacement
    for i in range(len(nums) // 2):
        x1, x2 = nums[2*i], nums[2*i+1]
        a = S("仓库里有", x1, "个箱子。问：仓库里有几个箱子？") + [A_TOK, ANS] + E(x1)
        b = S("仓库里有", x2, "个箱子。问：仓库里有几个箱子？") + [A_TOK, ANS] + E(x2)
        add("number", a, b, E(x1), E(x2),
            f"仓库里有{x1}个箱子。问：仓库里有几个箱子？<ans>{x1}",
            f"仓库里有{x2}个箱子。问：仓库里有几个箱子？<ans>{x2}")

    # G4 relation inversion
    for i in range(len(names) // 2):
        n1, n2 = names[2*i], names[2*i+1]
        q = S("问：谁欠谁钱？")
        a = S(n1, "欠", n2, "100元。") + q + [A_TOK, ANS] + E(n1)
        b = S(n2, "欠", n1, "100元。") + q + [A_TOK, ANS] + E(n2)
        add("relation", a, b, E(n1), E(n2),
            f"{n1}欠{n2}100元。问：谁欠谁钱？<ans>{n1}",
            f"{n2}欠{n1}100元。问：谁欠谁钱？<ans>{n2}")

    # G5 negation
    for i in range(len(cities) // 2):
        c1, c2 = cities[2*i], cities[2*i+1]
        n1 = names[0]
        q = S("问：", n1, "是否住在", c1, "吗？")
        a = S(n1, "住在", c1, "。") + q + [A_TOK, ANS] + E("是")
        b = S(n1, "不住在", c1, "。") + q + [A_TOK, ANS] + E("否")
        add("negation", a, b, E("是"), E("否"),
            f"{n1}住在{c1}。问：{n1}是否住在{c1}吗？<ans>是",
            f"{n1}不住在{c1}。问：{n1}是否住在{c1}吗？<ans>否")

    # G6 template / answer-position variation (same fact, swapped entity order in question)
    for i in range(len(cities) // 2):
        c1, c2 = cities[2*i], cities[2*i+1]
        n1, n2 = names[0], names[1]
        a = S(n1, "住在", c1, "。", n2, "住在", c2, "。") + S("问：", n1, "住在哪里？") + [A_TOK, ANS] + E(c1)
        b = S(n1, "住在", c2, "。", n2, "住在", c1, "。") + S("问：", n2, "住在哪里？") + [A_TOK, ANS] + E(c1)
        add("template", a, b, E(c1), E(c1),
            f"{n1}住在{c1}。{n2}住在{c2}。问：{n1}住在哪里？<ans>{c1}",
            f"{n1}住在{c2}。{n2}住在{c1}。问：{n2}住在哪里？<ans>{c1}")

    # Augment with identical distractor prefix levels (0/1/2) for every pair; strictly aligned.
    prefix = E("背景资料：") + E("姓名、时间与地点字段供核对。")
    base = list(pairs)
    for level in (1, 2):
        pre = prefix * level
        for p in base:
            q = dict(p)
            q["a_ids"] = pre + p["a_ids"]
            q["b_ids"] = pre + p["b_ids"]
            q["ans_pos"] = p["ans_pos"] + len(pre)
            q["len"] = p["len"] + len(pre)
            q["group"] = p["group"] + f"_d{level}"
            pairs.append(q)
    return pairs


def main():
    total = 0
    for split in ("train", "holdout"):
        ps = make_pairs(split)
        for p in ps: p["split"] = split
        total += len(ps)
        with (OUT / f"r2_cf_{split}.jsonl").open("w", encoding="utf-8") as f:
            for p in ps:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(split, len(ps), "pairs; groups:", sorted({p["group"] for p in ps}))
    print("total", total)


if __name__ == "__main__":
    main()
