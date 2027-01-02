#!/usr/bin/env python3
"""R7-COND: extended strict token-aligned entity-binding counterfactual dataset.

All entity/number atoms are verified single-token IDs in the native BPE tokenizer.
A/B rows are built from identical atomic spans with only the fact token(s) swapped,
so token lengths and all non-fact positions are strictly identical.
Train and holdout entities/numbers are completely disjoint.
"""
import json, subprocess, itertools, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BPE = ROOT / "tokenizer" / "sxpl_bpe.txt"
OUT = ROOT / "data"
TOKCLI = ROOT / "build" / "sxpl_tok.exe"

TRAIN_CITIES = ["北京", "上海", "广州", "深圳", "青岛", "西安"]
HOLD_CITIES  = ["成都", "南京", "武汉", "重庆", "天津"]
TRAIN_NAMES  = ["小明", "小李", "小华"]
HOLD_NAMES   = ["小张", "小王", "小杰"]
TRAIN_NUMS   = [str(i) for i in range(11, 51)]
HOLD_NUMS    = [str(i) for i in range(61, 99)]
U, A_TOK, ANS, END = 5, 6, 11, 14


def encode_strings(strings):
    """Use the native sxpl_tok binary so token IDs exactly match training/inference."""
    tmp_in = OUT / "_r7_enc_in.txt"
    tmp_out = OUT / "_r7_enc_out.txt"
    uniq = sorted(set(strings))
    tmp_in.write_text("\n".join(uniq) + "\n", encoding="utf-8")
    subprocess.run([str(TOKCLI), "verify", str(BPE), str(tmp_in), str(tmp_out)],
                   check=True, stdout=subprocess.DEVNULL)
    lines = tmp_out.read_text(encoding="utf-8").splitlines()
    res = {s: [int(x) for x in line.split() if x != ""] for s, line in zip(uniq, lines)}
    tmp_in.unlink(missing_ok=True); tmp_out.unlink(missing_ok=True)
    return res


def make_pairs(split, rng):
    cities = TRAIN_CITIES if split == "train" else HOLD_CITIES
    names  = TRAIN_NAMES  if split == "train" else HOLD_NAMES
    nums   = TRAIN_NUMS   if split == "train" else HOLD_NUMS
    atom_strings = set(cities + names + nums + [
        "住在", "不住在", "。", "问：", "住在哪里？", "住在哪个城市？",
        "的居住城市是", "记录：", "→", "，", "请回答", "所在的城市。",
        "是", "的住处，", "的住处。", "仓库里有", "个箱子。问：仓库里有几个箱子？",
        "库存数量为", "件。问：库存数量是多少？", "系统记录：箱子数=", "。问：箱子数是多少？",
        "共有", "个箱子待清点。请写出箱子数量。",
        "欠", "100元。问：谁欠谁钱？", "借给", "100元。问：谁是出借人？",
        "是否住在", "吗？", "否",
        "背景资料：", "姓名、时间与地点字段供核对。", "编号与登记日期另行归档。",
        "本条为辅助说明不含答案。", "以下信息供核对使用。",
    ])
    enc = encode_strings(atom_strings)
    def E(s): return enc[s] if s else []
    def S(*parts):
        out = []
        for p in parts: out += E(p)
        return out
    pairs = []
    def add(group, a_toks, b_toks, ans_a, ans_b, a_text, b_text):
        if len(a_toks) != len(b_toks):
            raise RuntimeError(f"length mismatch {group}: {len(a_toks)} vs {len(b_toks)}")
        if len(a_toks) >= 32:
            raise RuntimeError(f"too long for single chunk {group}: {len(a_toks)}")
        ans_pos = len(a_toks) - 2  # index of <ans>; logits at <ans> predict answer
        pairs.append({
            "group": group, "ans_pos": ans_pos, "len": len(a_toks),
            "a_ids": a_toks, "b_ids": b_toks, "ans_a": ans_a, "ans_b": ans_b,
            "a_text": a_text, "b_text": b_text,
        })

    # G1 entity binding: 4 distinct templates, all city pairs x all name pairs (subsampled for train).
    city_pairs = list(itertools.combinations(cities, 2))
    name_pairs = list(itertools.combinations(names, 2))
    def ent_templates(n1, n2, c1, c2):
        return [
            (S(n1, "住在", c1, "。", n2, "住在", c2, "。", "问：", n1, "住在哪里？"),
             f"{n1}住在{c1}。{n2}住在{c2}。问：{n1}住在哪里？"),
            (S(n1, "的居住城市是", c1, "。", n2, "的居住城市是", c2, "。", "问：", n1, "住在哪个城市？"),
             f"{n1}的居住城市是{c1}。{n2}的居住城市是{c2}。问：{n1}住在哪个城市？"),
            (S("记录：", n1, "→", c1, "，", n2, "→", c2, "。", "请回答", n1, "所在的城市。"),
             f"记录：{n1}→{c1}，{n2}→{c2}。请回答{n1}所在的城市。"),
            (S(c1, "是", n1, "的住处，", c2, "是", n2, "的住处。", "问：", n1, "住在哪里？"),
             f"{c1}是{n1}的住处，{c2}是{n2}的住处。问：{n1}住在哪里？"),
        ]
    for (n1, n2), (c1, c2) in itertools.product(name_pairs, city_pairs):
        for ti, (fact, text) in enumerate(ent_templates(n1, n2, c1, c2)):
            # A/B only swap the two single-token city IDs in the fact; question unchanged.
            a = fact + [A_TOK, ANS] + E(c1)
            b = list(fact)
            for k, tok in enumerate(b):
                if tok == E(c1)[0]: b[k] = E(c2)[0]
                elif tok == E(c2)[0]: b[k] = E(c1)[0]
            b = b + [A_TOK, ANS] + E(c2)
            add(f"entity_t{ti}", a, b, E(c1), E(c2), text + "<ans>" + c1, text + "<ans>" + c2)

    # G2 number binding: 4 templates x sampled number pairs (disjoint train/holdout ranges).
    npairs = [(rng.choice(nums), rng.choice(nums)) for _ in range(18 if split == "train" else 12)]
    npairs = [(x, y) for x, y in npairs if x != y]
    def num_templates(x):
        return [
            (S("仓库里有", x, "个箱子。问：仓库里有几个箱子？"), f"仓库里有{x}个箱子。问：仓库里有几个箱子？"),
            (S("库存数量为", x, "件。问：库存数量是多少？"), f"库存数量为{x}件。问：库存数量是多少？"),
            (S("系统记录：箱子数=", x, "。问：箱子数是多少？"), f"系统记录：箱子数={x}。问：箱子数是多少？"),
            (S("共有", x, "个箱子待清点。请写出箱子数量。"), f"共有{x}个箱子待清点。请写出箱子数量。"),
        ]
    for x, y in npairs:
        for ti, (fact, text) in enumerate(num_templates(x)):
            a = fact + [A_TOK, ANS] + E(x)
            b = list(fact)
            for k, tok in enumerate(b):
                if tok == E(x)[0]: b[k] = E(y)[0]
            b = b + [A_TOK, ANS] + E(y)
            add(f"number_t{ti}", a, b, E(x), E(y), text + "<ans>" + x, text + "<ans>" + y)

    # G3 relation inversion: 2 templates x name pairs.
    for n1, n2 in name_pairs:
        for ti, (verb, q) in enumerate([("欠", "100元。问：谁欠谁钱？"), ("借给", "100元。问：谁是出借人？")]):
            fact_a = S(n1, verb, n2, q)
            fact_b = S(n2, verb, n1, q)
            a = fact_a + [A_TOK, ANS] + E(n1)
            b = fact_b + [A_TOK, ANS] + E(n2)
            add(f"relation_t{ti}", a, b, E(n1), E(n2),
                f"{n1}{verb}{n2}{q}<ans>{n1}", f"{n2}{verb}{n1}{q}<ans>{n2}")

    # G4 negation: capped at ~10% to avoid shortcut dominance.
    for n1, c1 in list(itertools.product(names[:2], cities[:2])):
        q = S("问：", n1, "是否住在", c1, "吗？")
        a = S(n1, "住在", c1, "。") + q + [A_TOK, ANS] + E("是")
        b = S(n1, "不住在", c1, "。") + q + [A_TOK, ANS] + E("否")
        add("negation", a, b, E("是"), E("否"),
            f"{n1}住在{c1}。问：{n1}是否住在{c1}吗？<ans>是",
            f"{n1}不住在{c1}。问：{n1}是否住在{c1}吗？<ans>否")

    # Distractor augmentation (levels 0..3): identical aligned prefix for A/B.
    distractors = [
        E("背景资料：") + E("姓名、时间与地点字段供核对。"),
        E("编号与登记日期另行归档。"),
        E("本条为辅助说明不含答案。"),
        E("以下信息供核对使用。"),
    ]
    base = list(pairs)
    for level in (1, 2, 3):
        pre = []
        for d in range(level): pre += distractors[d % len(distractors)]
        for p in base:
            if p["len"] + len(pre) > 32:
                continue  # keep every pair within a single chunk (S=32)
            q = dict(p)
            q["a_ids"] = pre + p["a_ids"]
            q["b_ids"] = pre + p["b_ids"]
            q["ans_pos"] = p["ans_pos"] + len(pre)
            q["len"] = p["len"] + len(pre)
            q["group"] = p["group"] + f"_d{level}"
            pairs.append(q)
    rng.shuffle(pairs)
    return pairs


def main():
    rng = random.Random(20261214)
    for split in ("train", "holdout"):
        ps = make_pairs(split, rng)
        for p in ps: p["split"] = split
        with (OUT / f"r7_cf_{split}.jsonl").open("w", encoding="utf-8") as f:
            for p in ps: f.write(json.dumps(p, ensure_ascii=False) + "\n")
        from collections import Counter
        groups = Counter(p["group"].split("_d")[0] for p in ps)
        print(split, len(ps), "pairs; avg_len=%.1f" % (sum(p["len"] for p in ps)/len(ps)),
              "max_len=", max(p["len"] for p in ps), "groups=", dict(groups))


if __name__ == "__main__":
    main()
