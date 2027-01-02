#!/usr/bin/env python3
"""R8 Step1: multi-chunk counterfactual pairs matching DRAFTA-200's 2-4 chunk regime.

Facts sit in chunk 0/1; the question and <a><ans> answer sit in the LAST chunk
(44-106 tokens total), so the model must carry facts ACROSS chunk boundaries via
Event Encoder carry + T-BPTT manifold state. A/B pairs are strictly token-aligned
and differ only in the fact entity token(s).
"""
import json, random, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BPE = ROOT / "tokenizer" / "sxpl_bpe.txt"
OUT = ROOT / "data"
TOKCLI = ROOT / "build" / "sxpl_tok.exe"
U, A_TOK, ANS, END = 5, 6, 11, 14

TRAIN_CITIES = ["北京", "上海", "广州", "深圳", "青岛", "西安"]
HOLD_CITIES  = ["成都", "南京", "武汉", "重庆", "天津"]
TRAIN_NAMES  = ["小明", "小李", "小华"]
HOLD_NAMES   = ["小张", "小王", "小杰"]
TRAIN_NUMS   = [str(i) for i in range(11, 51)]
HOLD_NUMS    = [str(i) for i in range(61, 99)]

ATOMS = set(TRAIN_CITIES + HOLD_CITIES + TRAIN_NAMES + HOLD_NAMES + TRAIN_NUMS + HOLD_NUMS + [
    "住在", "不住在", "。", "问：", "住在哪里？", "住在哪个城市？",
    "的居住城市是", "记录：", "→", "，", "请回答", "所在的城市。",
    "是", "的住处，", "的住处。", "仓库里有", "个箱子。",
    "库存数量为", "件。", "系统记录：箱子数=", "。", "共有",
    "问：仓库里有几个箱子？", "问：谁欠谁钱？",
    "个箱子待清点。", "欠", "100元。", "借给", "是否住在", "吗？", "否",
    "背景资料：", "姓名、时间与地点字段供核对。", "编号与登记日期另行归档。",
    "本条为辅助说明不含答案。", "以下信息供核对使用。", "请只输出选项字母A/B/C/D。",
    "A. ", "B. ", "C. ", "D. ", "地图通常用什么表示山脉？", "蓝色线条", "棕色等高线或地形阴影",
    "绿色方框", "红色星号", "在北半球，太阳通常从哪个方向升起？", "东", "西", "南", "北",
])


def encode_strings(strings):
    tmp_in = OUT / "_r8_enc_in.txt"
    tmp_out = OUT / "_r8_enc_out.txt"
    uniq = sorted(set(strings))
    tmp_in.write_text("\n".join(uniq) + "\n", encoding="utf-8")
    subprocess.run([str(TOKCLI), "verify", str(BPE), str(tmp_in), str(tmp_out)],
                   check=True, stdout=subprocess.DEVNULL)
    lines = tmp_out.read_text(encoding="utf-8").splitlines()
    res = {s: [int(x) for x in line.split() if x != ""] for s, line in zip(uniq, lines)}
    tmp_in.unlink(missing_ok=True); tmp_out.unlink(missing_ok=True)
    return res


def make_pairs(split, rng, enc):
    cities = TRAIN_CITIES if split == "train" else HOLD_CITIES
    names  = TRAIN_NAMES  if split == "train" else HOLD_NAMES
    nums   = TRAIN_NUMS   if split == "train" else HOLD_NUMS
    def E(s): return enc[s] if s else []
    def S(*parts):
        out = []
        for p in parts: out += E(p)
        return out

    pairs = []
    def add(group, a_toks, b_toks, ans_a, ans_b, a_text, b_text):
        if len(a_toks) != len(b_toks):
            raise RuntimeError(f"length mismatch {group}: {len(a_toks)} vs {len(b_toks)}")
        if not (36 <= len(a_toks) <= 106):
            raise RuntimeError(f"length outside DRAFTA-200 regime {group}: {len(a_toks)}")
        pairs.append({
            "group": group, "len": len(a_toks), "ans_pos": len(a_toks) - 2,
            "a_ids": a_toks, "b_ids": b_toks, "ans_a": ans_a, "ans_b": ans_b,
            "a_text": a_text, "b_text": b_text,
        })

    # Long aligned filler built from reusable background atoms (identical for A/B).
    bg = S("背景资料：", "姓名、时间与地点字段供核对。", "编号与登记日期另行归档。",
           "本条为辅助说明不含答案。", "以下信息供核对使用。")
    # bg is 38 tokens; use a short 10-token slice so pre+mid+fact+q lands in 44-106 tokens.
    bg_short = bg[:10]
    def filler(level):
        return bg_short * (level + 2)

    city_pairs = list(itertools.combinations(cities, 2)) if False else [(cities[i], cities[(i+1) % len(cities)]) for i in range(len(cities))]
    name_pairs = [(names[i], names[(i+1) % len(names)]) for i in range(len(names))]

    for level in (0, 1, 2, 3):
        pre = filler(level)
        # G1 entity binding: fact in early chunk, question + answer in last chunk
        for (n1, n2), (c1, c2) in zip(name_pairs, city_pairs):
            fact_a = S(n1, "住在", c1, "。", n2, "住在", c2, "。")
            fact_b = list(fact_a)
            a1, a2 = E(c1)[0], E(c2)[0]
            for k, tok in enumerate(fact_b):
                if tok == a1: fact_b[k] = a2
                elif tok == a2: fact_b[k] = a1
            q = S("。", "问：", n1, "住在哪里？")
            # Pad between fact and question so question lands in a later chunk
            mid = bg_short * (0 if level == 0 else 1)
            a = [U] + pre + fact_a + mid + q + [A_TOK, ANS] + E(c1)
            b = [U] + pre + fact_b + mid + q + [A_TOK, ANS] + E(c2)
            add(f"entity_L{level}", a, b, E(c1), E(c2),
                f"<u>{n1}住在{c1}。{n2}住在{c2}。问：{n1}住在哪里？<a><ans>{c1}",
                f"<u>{n1}住在{c2}。{n2}住在{c1}。问：{n1}住在哪里？<a><ans>{c2}")

        # G2 number binding
        npairs = [(nums[i], nums[(i+3) % len(nums)]) for i in range(min(6, len(nums)))]
        for x, y in npairs:
            fact_a = S("仓库里有", x, "个箱子。")
            fact_b = S("仓库里有", y, "个箱子。")
            q = S("问：仓库里有几个箱子？")
            mid = bg_short * (0 if level == 0 else 1)
            a = [U] + pre + fact_a + mid + q + [A_TOK, ANS] + E(x)
            b = [U] + pre + fact_b + mid + q + [A_TOK, ANS] + E(y)
            add(f"number_L{level}", a, b, E(x), E(y),
                f"<u>仓库里有{x}个箱子。问：仓库里有几个箱子？<a><ans>{x}",
                f"<u>仓库里有{y}个箱子。问：仓库里有几个箱子？<a><ans>{y}")

        # G3 relation inversion
        for n1, n2 in name_pairs:
            fact_a = S(n1, "欠", n2, "100元。")
            fact_b = S(n2, "欠", n1, "100元。")
            q = S("问：谁欠谁钱？")
            mid = bg_short * (0 if level == 0 else 1)
            a = [U] + pre + fact_a + mid + q + [A_TOK, ANS] + E(n1)
            b = [U] + pre + fact_b + mid + q + [A_TOK, ANS] + E(n2)
            add(f"relation_L{level}", a, b, E(n1), E(n2),
                f"<u>{n1}欠{n2}100元。问：谁欠谁钱？<a><ans>{n1}",
                f"<u>{n2}欠{n1}100元。问：谁欠谁钱？<a><ans>{n2}")

        # G4 negation (capped)
        if level <= 1:
            n1, c1 = names[0], cities[0]
            a = [U] + pre + S(n1, "住在", c1, "。") + mid + S("问：", n1, "是否住在", c1, "吗？") + [A_TOK, ANS] + E("是")
            b = [U] + pre + S(n1, "不住在", c1, "。") + mid + S("问：", n1, "是否住在", c1, "吗？") + [A_TOK, ANS] + E("否")
            add(f"negation_L{level}", a, b, E("是"), E("否"), "a", "b")

    rng.shuffle(pairs)
    return pairs


def main():
    import itertools
    globals()["itertools"] = itertools
    enc = encode_strings(ATOMS)
    print("atom encode:", len(enc), "atoms; max atom len", max(len(v) for v in enc.values()))
    rng = random.Random(20261214)
    for split in ("train", "holdout"):
        ps = make_pairs(split, rng, enc)
        for p in ps: p["split"] = split
        with (OUT / f"r8_multichunk_{split}.jsonl").open("w", encoding="utf-8") as f:
            for p in ps: f.write(json.dumps(p, ensure_ascii=False) + "\n")
        from collections import Counter
        lens = [p["len"] for p in ps]
        groups = Counter(p["group"].split("_L")[0] for p in ps)
        print(split, len(ps), "pairs; min/avg/max=", min(lens), round(sum(lens)/len(lens),1), max(lens),
              "chunks=", dict(Counter((x+31)//32 for x in lens)), "groups=", dict(groups))


if __name__ == "__main__":
    main()
