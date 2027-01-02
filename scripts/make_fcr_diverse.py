"""FCR-Diverse: high-binding-diversity fact-conditioned decision dataset.

Addresses the Cram Less audit finding: the original FCR train set had only 46
unique (fact, answer) bindings across 1500 groups (96.9% duplication), causing
the model to learn an "input changed -> flip answer" shortcut.

This generator expands:
  - 20 entity families (12 train / 4 val / 4 test), strictly held out by family
  - 8 distinct attributes x 16 single-token numeric values = 128 bindings/family
  - 8 single-token Chinese city names + 7 English names for capital tasks
  - 4 phrasing templates per language, mixed via hash to avoid short cycles
  - answers distributed across chunk 0 / chunk 1 / chunk 2

Output: data/fcrd_{train,val,test}.jsonl + data/fcrd_manifest.json
Compatible with r8_multichunk_eval load_pairs() and fcr_p0_audit.
"""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(r"K:\SXPL4D")
TK = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
ID_U, ID_A, ID_ANS, ID_MASK = (TK.token_to_id(x) for x in ("<u>", "<a>", "<ans>", "<mask>"))
RNG = random.Random(20270103)

# 20 families, strictly split by family (no entity leakage across splits).
FAMILY_SPECS = [
    ("Lor", "洛国", "train"), ("Nor", "诺国", "train"), ("Ven", "文国", "train"),
    ("Sel", "塞国", "train"), ("Tor", "托国", "train"), ("Mir", "弥国", "train"),
    ("Zed", "泽国", "train"), ("Kor", "柯国", "train"), ("Bla", "柏国", "train"),
    ("Rin", "林国", "train"), ("Fen", "芬国", "train"), ("Dus", "杜国", "train"),
    ("Val", "瓦国", "val"),   ("Qin", "钦国", "val"),   ("Hao", "豪国", "val"),
    ("Moe", "墨国", "val"),   ("Tes", "特国", "test"),  ("Yun", "云国", "test"),
    ("Sar", "萨国", "test"),  ("Pex", "佩国", "test"),
]
BY_SPLIT = {s: [f for f in FAMILY_SPECS if f[2] == s] for s in ("train", "val", "test")}

ZH_CITIES = ["甲", "乙", "丙", "丁", "己", "辛", "子", "辰"]
EN_CITIES = ["red", "blue", "green", "cat", "star", "iron", "west"]
NUMS = [str(x) for x in [11, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73]]
ZH_ATTRS = ["温度", "压力", "高度", "速度", "亮度", "密度", "年限", "等级"]
EN_ATTRS = ["temp", "load", "rank", "level", "flux", "mass", "span", "grade"]
ZH_UNKNOWN, EN_UNKNOWN = "未知", "none"

ZH_CAP = [
    ("{e}的首都是{c}。", "问：{e}的首都是哪里？"),
    ("{c}是{e}的首都。", "问：{e}的首都在哪？"),
    ("{e}的首都位于{c}。", "问：{e}的首都是哪一个？"),
    ("{e}指定{c}担任首都。", "问：哪一个是{e}的首都？"),
]
EN_CAP = [
    ("The capital of {e} is {c}.", "Question: What is the capital of {e}?"),
    ("{c} is the capital of {e}.", "Question: Which city is the capital of {e}?"),
    ("{e} has its capital in {c}.", "Question: Name the capital of {e}."),
    ("{c} serves as the capital of {e}.", "Question: Where is the capital of {e}?"),
]
ZH_ATTR = [
    ("{e}的{a}是{v}。", "问：{e}的{a}是多少？"),
    ("{e}的{a}数值为{v}。", "问：{e}的{a}值是什么？"),
    ("关于{e}，其{a}记录为{v}。", "问：{e}的{a}记录是多少？"),
    ("{e}的{a}一项为{v}。", "问：{e}的{a}一项是什么？"),
]
EN_ATTR = [
    ("The {a} of {e} is {v}.", "Question: What is the {a} of {e}?"),
    ("{e} has {a} equal to {v}.", "Question: Report the {a} of {e}."),
    ("Records show {e} has {a} {v}.", "Question: What is the recorded {a} of {e}?"),
    ("For {e}, the {a} reads {v}.", "Question: State the {a} of {e}."),
]
ZH_DIST = ["{e}的人口是500万。", "{e}的官方语言是中文。", "{e}位于大陆西部。",
           "{e}的成立年份是1990。", "{e}有大量港口。", "{e}的气候温和。"]
EN_DIST = ["The population of {e} is 5 million.", "{e} uses Chinese officially.",
           "{e} lies in the west.", "{e} was founded in 1990.", "{e} has many ports.",
           "{e} has a mild climate."]
ZH_FILLER = "背景资料：编号与日期另行归档，本条不含答案。"
EN_FILLER = "Background: IDs and dates are filed separately; this note contains no answer."


def one_tok(w):
    ids = TK.encode(w).ids
    assert len(ids) == 1, f"not single token: {w} -> {ids}"
    return ids[0]


def h(*parts):
    return int(hashlib.md5(("|".join(map(str, parts))).encode()).hexdigest()[:8], 16)


def pad_pair(body_a, body_b, ga, gb, prefix_extra=()):
    ba = TK.encode(body_a).ids
    bb = TK.encode(body_b).ids
    L = max(len(ba), len(bb))
    pa = [ID_U] + list(prefix_extra) + ba + [ID_MASK] * (L - len(ba)) + [ID_A, ID_ANS, ga]
    pb = [ID_U] + list(prefix_extra) + bb + [ID_MASK] * (L - len(bb)) + [ID_A, ID_ANS, gb]
    assert len(pa) == len(pb)
    return pa, pb


def base_rec(cat, group, fam, split, lang, pa, pb, ga, gb, a_text, b_text, fact_a, fact_b):
    return {
        "group": group, "cat": cat, "lang": lang, "split": split, "family": fam,
        "len": len(pa), "ans_pos": len(pa) - 1,
        "a_ids": pa, "b_ids": pb, "ans_a": [ga], "ans_b": [gb],
        "a_text": f"<u>{a_text}<a><ans>", "b_text": f"<u>{b_text}<a><ans>",
        "fact_a": fact_a, "fact_b": fact_b,
    }


def make_pair(idx, fam, split, lang, pad_chunks=0):
    """Generate one diverse pair; category chosen by idx so all six types are balanced."""
    name, zh, _ = fam
    cats = ["fact_change_cf", "entity_relation", "paraphrase_inv",
            "distractor", "multichunk_update", "abstain"]
    cat = cats[idx % len(cats)]
    fl = "en" if lang in ("en", "cross_en2zh") else "zh"
    ql = "en" if lang in ("en", "cross_zh2en") else "zh"
    e = zh if fl == "zh" else name
    eq = zh if ql == "zh" else name
    k = h(name, idx, cat, lang)
    # Optional long filler to push the answer into chunk 1 / chunk 2.
    filler = (ZH_FILLER if fl == "zh" else EN_FILLER)
    pre = TK.encode(filler * (pad_chunks * 12)).ids if pad_chunks else []

    if cat == "entity_relation":
        at = ZH_ATTRS if fl == "zh" else EN_ATTRS
        tp = ZH_ATTR if ql == "zh" else EN_ATTR
        a = at[k % len(at)]
        v1 = NUMS[(k // 8) % len(NUMS)]
        v2 = NUMS[(k // 8 + 1 + (k % 5)) % len(NUMS)]
        ft, qt = tp[k % 4]
        fa, qa = ft.format(e=e, a=a, v=v1), qt.format(e=eq, a=a)
        fb, _ = ft.format(e=e, a=a, v=v2), qt.format(e=eq, a=a)
        ga, gb = one_tok(v1), one_tok(v2)
        pa, pb = pad_pair(fa + qa, fb + qa, ga, gb, pre)
        return base_rec(cat, f"fcrd_attr_{split}_{lang}_{name}_{idx}", name, split, lang,
                        pa, pb, ga, gb, fa + qa, fb + qa, fa, fb)

    if cat == "fact_change_cf":
        cs = ZH_CITIES if fl == "zh" else EN_CITIES
        tp = ZH_CAP if ql == "zh" else EN_CAP
        i1 = k % len(cs)
        c1 = cs[i1]
        c2 = cs[(i1 + 1 + (k % (len(cs) - 1))) % len(cs)]
        ft, qt = tp[k % 4]
        fa, qa = ft.format(e=e, c=c1), qt.format(e=eq)
        fb, _ = ft.format(e=e, c=c2), qt.format(e=eq)
        ga, gb = one_tok(c1), one_tok(c2)
        pa, pb = pad_pair(fa + qa, fb + qa, ga, gb, pre)
        return base_rec(cat, f"fcrd_cf_{split}_{lang}_{name}_{idx}", name, split, lang,
                        pa, pb, ga, gb, fa + qa, fb + qa, fa, fb)

    if cat == "paraphrase_inv":
        cs = ZH_CITIES if fl == "zh" else EN_CITIES
        tp = ZH_CAP if ql == "zh" else EN_CAP
        c = cs[k % len(cs)]
        fa = tp[k % 4][0].format(e=e, c=c)
        fb = tp[(k + 2) % 4][0].format(e=e, c=c)
        qa = tp[(k + 1) % 4][1].format(e=eq)
        g = one_tok(c)
        pa, pb = pad_pair(fa + qa, fb + qa, g, g, pre)
        return base_rec(cat, f"fcrd_para_{split}_{lang}_{name}_{idx}", name, split, lang,
                        pa, pb, g, g, fa + qa, fb + qa, fa, fb)

    if cat == "distractor":
        cs = ZH_CITIES if fl == "zh" else EN_CITIES
        ds = ZH_DIST if fl == "zh" else EN_DIST
        tp = ZH_CAP if ql == "zh" else EN_CAP
        c = cs[k % len(cs)]
        ft, qt = tp[k % 4]
        d1 = ds[k % len(ds)].format(e=e)
        d2 = ds[(k + 3) % len(ds)].format(e=e)
        core = ft.format(e=e, c=c) + qt.format(e=eq)
        ba, bb = d1 + core + d2, d2 + core + d1
        g = one_tok(c)
        pa, pb = pad_pair(ba, bb, g, g, pre)
        return base_rec(cat, f"fcrd_dist_{split}_{lang}_{name}_{idx}", name, split, lang,
                        pa, pb, g, g, ba, bb, core, core)

    if cat == "multichunk_update":
        cs = ZH_CITIES if fl == "zh" else EN_CITIES
        tp = ZH_CAP if ql == "zh" else EN_CAP
        i0 = k % len(cs)
        c0, c1 = cs[i0], cs[(i0 + 1 + (k % (len(cs) - 1))) % len(cs)]
        ft, qt = tp[k % 4]
        q = qt.format(e=eq)
        f0, f1 = ft.format(e=e, c=c0), ft.format(e=e, c=c1)
        ga, gb = one_tok(c1), one_tok(c0)
        S = 32
        c0a = ([ID_U] + TK.encode(ZH_FILLER if fl == "zh" else EN_FILLER).ids + TK.encode(f0).ids)[:S - 2]
        c0a += [ID_MASK] * (S - 2 - len(c0a))
        c1a = (TK.encode(ZH_FILLER if fl == "zh" else EN_FILLER).ids + TK.encode(f1 + q).ids)[: S - 3]
        c0b = ([ID_U] + TK.encode(ZH_FILLER if fl == "zh" else EN_FILLER).ids + TK.encode(f1).ids)[:S - 2]
        c0b += [ID_MASK] * (S - 2 - len(c0b))
        c1b = (TK.encode(ZH_FILLER if fl == "zh" else EN_FILLER).ids + TK.encode(f0 + q).ids)[: S - 3]
        pa = c0a + c1a + [ID_A, ID_ANS, ga]
        pb = c0b + c1b + [ID_A, ID_ANS, gb]
        return base_rec(cat, f"fcrd_mc_{split}_{lang}_{name}_{idx}", name, split, lang,
                        pa, pb, ga, gb,
                        f"{ZH_FILLER}{f0} | {f1}{q}", f"{ZH_FILLER}{f1} | {f0}{q}", f1, f0)

    # abstain
    cs = ZH_CITIES if fl == "zh" else EN_CITIES
    ds = ZH_DIST if fl == "zh" else EN_DIST
    tp = ZH_CAP if ql == "zh" else EN_CAP
    c = cs[k % len(cs)]
    wrong = cs[(k + 1) % len(cs)]
    d = ds[k % len(ds)].format(e=e)
    q = tp[k % 4][1].format(e=eq)
    if fl == "zh":
        body = f"{e}有一座城市叫{c}。{d}"
    else:
        body = f"{e} has a city named {c}. {d}"
    body += q
    g, w = one_tok(ZH_UNKNOWN if ql == "zh" else EN_UNKNOWN), one_tok(wrong)
    pa, pb = pad_pair(body, body, g, w, pre)
    return base_rec(cat, f"fcrd_abs_{split}_{lang}_{name}_{idx}", name, split, lang,
                    pa, pb, g, w, body, body, "insufficient", "insufficient")


def main():
    # 3600 pairs: 2400 train (12 families), 600 val (4), 600 test (4).
    out = {"train": [], "val": [], "test": []}
    for split, n in (("train", 2400), ("val", 600), ("test", 600)):
        fams = BY_SPLIT[split]
        for i in range(n):
            fam = fams[(i // 6) % len(fams)]
            lang = ("zh", "en", "cross_zh2en", "cross_en2zh")[i % 4]
            pad = 0  # controlled: isolate binding diversity from chunk-distance difficulty
            rec = make_pair(i, fam, split, lang, pad)
            if rec["cat"] in ("fact_change_cf", "entity_relation", "multichunk_update"):
                assert rec["ans_a"] != rec["ans_b"]
                assert rec["a_ids"][:-1] != rec["b_ids"][:-1]
            if rec["cat"] in ("paraphrase_inv", "distractor"):
                assert rec["ans_a"] == rec["ans_b"]
            out[split].append(rec)
    manifest = {"seed": 20270103, "total": sum(len(v) for v in out.values()),
                "splits": {s: len(v) for s, v in out.items()},
                "families": {s: [f[0] for f in BY_SPLIT[s]] for s in out},
                "categories": dict(Counter(r["cat"] for v in out.values() for r in v)),
                "files": {}}
    for split, recs in out.items():
        p = ROOT / "data" / f"fcrd_{split}.jsonl"
        with p.open("w", encoding="utf-8") as fo:
            for r in recs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["files"][split] = {"path": str(p), "count": len(recs),
                                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    mp = ROOT / "data" / "fcrd_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Binding diversity summary
    for split, recs in out.items():
        b = set((r["fact_a"], r["ans_a"][0]) for r in recs)
        f = set(r["fact_a"] for r in recs)
        ch = Counter(r["ans_pos"] // 32 for r in recs)
        print(f"{split}: n={len(recs)} unique_facts={len(f)} unique_bindings={len(b)} "
              f"dup={1-len(b)/len(recs):.3f} fam={len(set(r['family'] for r in recs))} chunk={dict(ch)}")
    print("manifest=", mp)


if __name__ == "__main__":
    main()
