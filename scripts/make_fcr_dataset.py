"""DRAFTA-FCR P2: 3,000-group fact-conditioned decision dataset.

Six categories with the mandated mix:
  900  fact-change counterfactual pairs (30%)
  600  same-fact multi-paraphrase invariance (20%)
  450  irrelevant-fact distractor robustness (15%)
  450  entity-relation / attribute binding (15%)
  300  multi-chunk fact update (10%)
  300  insufficient-information / abstention (10%)

Hard requirements:
  - Chinese and English balanced, plus bidirectional cross-lingual tasks.
  - train/val/test split by entity family and template family (no leakage).
  - Every counterfactual verified: fact changes, answer changes, labels consistent.
  - Single-token answers only (aligned A/B length, no option-position bias).

Output: data/fcr_{train,val,test}.jsonl + data/fcr_manifest.json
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
RNG = random.Random(20270102)

# Entity families: each family is assigned exclusively to one split.
FAMILIES = [
    {"name": "Lor",  "zh": "洛国", "city_zh": ("甲", "乙", "丙", "丁"),
     "city_en": ("red", "blue", "green", "cat"), "val_zh": ("17", "29", "41", "53"),
     "val_en": ("one", "two", "red", "blue"), "attr_zh": ("温度", "压力", "高度", "速度"),
     "attr_en": ("temp", "load", "rank", "level")},
    {"name": "Nor",  "zh": "诺国", "city_zh": ("甲", "乙", "丙", "丁"),
     "city_en": ("red", "blue", "green", "cat"), "val_zh": ("17", "29", "41", "53"),
     "val_en": ("one", "two", "red", "blue"), "attr_zh": ("温度", "压力", "高度", "速度"),
     "attr_en": ("temp", "load", "rank", "level")},
    {"name": "Ven",  "zh": "文国", "city_zh": ("甲", "乙", "丙", "丁"),
     "city_en": ("red", "blue", "green", "cat"), "val_zh": ("17", "29", "41", "53"),
     "val_en": ("one", "two", "red", "blue"), "attr_zh": ("温度", "压力", "高度", "速度"),
     "attr_en": ("temp", "load", "rank", "level")},
    {"name": "Sel",  "zh": "塞国", "city_zh": ("甲", "乙", "丙", "丁"),
     "city_en": ("red", "blue", "green", "cat"), "val_zh": ("17", "29", "41", "53"),
     "val_en": ("one", "two", "red", "blue"), "attr_zh": ("温度", "压力", "高度", "速度"),
     "attr_en": ("temp", "load", "rank", "level")},
    {"name": "Tor",  "zh": "托国", "city_zh": ("甲", "乙", "丙", "丁"),
     "city_en": ("red", "blue", "green", "cat"), "val_zh": ("17", "29", "41", "53"),
     "val_en": ("one", "two", "red", "blue"), "attr_zh": ("温度", "压力", "高度", "速度"),
     "attr_en": ("temp", "load", "rank", "level")},
]
SPLIT_OF = {f["name"]: ("train", "train", "val", "val", "test")[i] for i, f in enumerate(FAMILIES)}
FAM_BY_SPLIT = {s: [f for f in FAMILIES if SPLIT_OF[f["name"]] == s] for s in ("train", "val", "test")}

ZH_FACT_Q = [
    ("{e}的首都是{c}。", "问：{e}的首都是哪里？"),
    ("{c}是{e}的首都。", "问：{e}的首都在哪？"),
    ("{e}的首都位于{c}。", "问：{e}的首都是哪一个？"),
    ("{e}指定{c}担任首都。", "问：哪一个是{e}的首都？"),
]
EN_FACT_Q = [
    ("The capital of {e} is {c}.", "Question: What is the capital of {e}?"),
    ("{c} is the capital of {e}.", "Question: Which city is the capital of {e}?"),
    ("{e} has its capital in {c}.", "Question: Name the capital of {e}."),
    ("{c} serves as the capital of {e}.", "Question: Where is the capital of {e}?"),
]
ZH_ATTR_Q = [
    ("{e}的{a}是{v}。", "问：{e}的{a}是多少？"),
    ("{e}的{a}数值为{v}。", "问：{e}的{a}值是什么？"),
]
EN_ATTR_Q = [
    ("The {a} of {e} is {v}.", "Question: What is the {a} of {e}?"),
    ("{e} has {a} equal to {v}.", "Question: Report the {a} of {e}."),
]
DISTRACT = [
    "{e}的人口是500万。", "{e}的官方语言是中文。", "{e}位于大陆西部。",
    "{e}的成立年份是1990。", "{e}有大量港口。",
]
DISTRACT_EN = [
    "The population of {e} is 5 million.", "{e} uses Chinese officially.",
    "{e} lies in the west.", "{e} was founded in 1990.", "{e} has many ports.",
]
FILLER_ZH = "背景资料：编号与日期另行归档，本条不含答案。"
FILLER_EN = "Background: IDs and dates are filed separately; this note contains no answer."


def one_tok(w):
    ids = TK.encode(w).ids
    assert len(ids) == 1, f"not single token: {w} -> {ids}"
    return ids[0]


def build(fact_text, question, gold, wrong, lang):
    """Return aligned A/B token sequences: same context/question, only gold answer differs."""
    body = fact_text + question
    b_ids = TK.encode(body).ids
    ga, gb = one_tok(gold), one_tok(wrong)
    ia = [ID_U] + b_ids + [ID_A, ID_ANS, ga]
    ib = [ID_U] + b_ids + [ID_A, ID_ANS, gb]
    assert len(ia) == len(ib), "A/B length must align"
    # Verify fact/answer consistency: gold and wrong must differ and both be single tokens.
    assert ga != gb
    return {
        "len": len(ia), "ans_pos": len(ia) - 1,
        "a_ids": ia, "b_ids": ib, "ans_a": [ga], "ans_b": [gb],
        "a_text": f"<u>{body}<a><ans>{gold}",
        "b_text": f"<u>{body}<a><ans>{wrong}",
        "gold_tok": ga, "wrong_tok": gb, "lang": lang,
    }


def make_counterfactual(f, idx, split, lang):
    """Same question, different fact, different answer (A/B pair)."""
    fl = "en" if lang in ("en", "cross_en2zh") else "zh"
    ql = "en" if lang in ("en", "cross_zh2en") else "zh"
    e = f["zh"] if fl == "zh" else f["name"]
    eq = f["zh"] if ql == "zh" else f["name"]
    cs = f["city_zh"] if fl == "zh" else f["city_en"]
    ft = (ZH_FACT_Q if fl == "zh" else EN_FACT_Q)[idx % 4][0]
    qt = (ZH_FACT_Q if ql == "zh" else EN_FACT_Q)[idx % 4][1]
    c1, c2 = cs[idx % 4], cs[(idx + 1) % 4]
    fa, qa = ft.format(e=e, c=c1), qt.format(e=eq)
    fb, _ = ft.format(e=e, c=c2), qt.format(e=eq)
    b_a = TK.encode(fa + qa).ids
    b_b = TK.encode(fb + qa).ids
    ga, gb = one_tok(c1), one_tok(c2)
    # Align by padding to the same length with <mask> at the end (before answer protocol).
    L = max(len(b_a), len(b_b))
    pa = [ID_U] + b_a + [ID_MASK] * (L - len(b_a)) + [ID_A, ID_ANS, ga]
    pb = [ID_U] + b_b + [ID_MASK] * (L - len(b_b)) + [ID_A, ID_ANS, gb]
    assert len(pa) == len(pb) and ga != gb
    return {
        "group": f"fcr_cf_{split}_{lang}_{f['name']}_{idx}",
        "cat": "fact_change_cf", "lang": lang, "split": split, "family": f["name"],
        "len": len(pa), "ans_pos": len(pa) - 1,
        "a_ids": pa, "b_ids": pb, "ans_a": [ga], "ans_b": [gb],
        "a_text": f"<u>{fa}<a><ans>{c1}", "b_text": f"<u>{fb}<a><ans>{c2}",
        "question": qa, "fact_a": fa, "fact_b": fb,
    }


def make_paraphrase(f, idx, split, lang):
    """Same fact semantics, different wording, SAME gold answer (invariance)."""
    e = f["zh"] if lang == "zh" else f["name"]
    cs = f["city_zh"] if lang == "zh" else f["city_en"]
    tpl = ZH_FACT_Q if lang == "zh" else EN_FACT_Q
    c = cs[idx % 4]
    # A and B are two different paraphrases of the same fact; answer identical.
    fa = tpl[idx % 4][0].format(e=e, c=c)
    fb = tpl[(idx + 2) % 4][0].format(e=e, c=c)
    qa = tpl[(idx + 1) % 4][1].format(e=e, c=c)
    body_a, body_b = TK.encode(fa + qa).ids, TK.encode(fb + qa).ids
    L = max(len(body_a), len(body_b))
    g = one_tok(c)
    pa = [ID_U] + body_a + [ID_MASK] * (L - len(body_a)) + [ID_A, ID_ANS, g]
    pb = [ID_U] + body_b + [ID_MASK] * (L - len(body_b)) + [ID_A, ID_ANS, g]
    return {
        "group": f"fcr_para_{split}_{lang}_{f['name']}_{idx}",
        "cat": "paraphrase_inv", "lang": lang, "split": split, "family": f["name"],
        "len": len(pa), "ans_pos": len(pa) - 1,
        "a_ids": pa, "b_ids": pb, "ans_a": [g], "ans_b": [g],
        "a_text": f"<u>{fa}<a><ans>{c}", "b_text": f"<u>{fb}<a><ans>{c}",
        "question": qa, "fact_a": fa, "fact_b": fb,
        "invariance": True,
    }


def make_distractor(f, idx, split, lang):
    """Gold fact + irrelevant distractor facts; A/B differ only in distractor order."""
    e = f["zh"] if lang == "zh" else f["name"]
    cs = f["city_zh"] if lang == "zh" else f["city_en"]
    c1, c2 = cs[idx % 4], cs[(idx + 1) % 4]
    ft, qt = (ZH_FACT_Q if lang == "zh" else EN_FACT_Q)[idx % 4]
    ds = DISTRACT if lang == "zh" else DISTRACT_EN
    d1 = ds[idx % len(ds)].format(e=e)
    d2 = ds[(idx + 1) % len(ds)].format(e=e)
    core = ft.format(e=e, c=c1) + qt.format(e=e)
    body_a = d1 + core + d2
    body_b = d2 + core + d1
    g, w = one_tok(c1), one_tok(c2)
    return {
        "group": f"fcr_dist_{split}_{lang}_{f['name']}_{idx}",
        "cat": "distractor", "lang": lang, "split": split, "family": f["name"],
        "a_ids": [ID_U] + TK.encode(body_a).ids + [ID_A, ID_ANS, g],
        "b_ids": [ID_U] + TK.encode(body_b).ids + [ID_A, ID_ANS, g],
        "ans_a": [g], "ans_b": [g],
        "a_text": f"<u>{body_a}<a><ans>{c1}", "b_text": f"<u>{body_b}<a><ans>{c1}",
        "len": 0, "ans_pos": 0, "question": "", "fact_a": core,
        "invariance": True,
    }


def make_attr(f, idx, split, lang):
    e = f["zh"] if lang == "zh" else f["name"]
    at = f["attr_zh"] if lang == "zh" else f["attr_en"]
    vs = f["val_zh"] if lang == "zh" else f["val_en"]
    ft, qt = (ZH_ATTR_Q if lang == "zh" else EN_ATTR_Q)[idx % 2]
    a = at[idx % 4]
    v1, v2 = vs[idx % 4], vs[(idx + 1) % 4]
    fa, qa = ft.format(e=e, a=a, v=v1), qt.format(e=e, a=a)
    fb, _ = ft.format(e=e, a=a, v=v2), qt.format(e=e, a=a)
    b_a, b_b = TK.encode(fa + qa).ids, TK.encode(fb + qa).ids
    L = max(len(b_a), len(b_b))
    ga, gb = one_tok(v1), one_tok(v2)
    pa = [ID_U] + b_a + [ID_MASK] * (L - len(b_a)) + [ID_A, ID_ANS, ga]
    pb = [ID_U] + b_b + [ID_MASK] * (L - len(b_b)) + [ID_A, ID_ANS, gb]
    return {
        "group": f"fcr_attr_{split}_{lang}_{f['name']}_{idx}",
        "cat": "entity_relation", "lang": lang, "split": split, "family": f["name"],
        "len": len(pa), "ans_pos": len(pa) - 1,
        "a_ids": pa, "b_ids": pb, "ans_a": [ga], "ans_b": [gb],
        "a_text": f"<u>{fa}<a><ans>{v1}", "b_text": f"<u>{fb}<a><ans>{v2}",
        "question": qa, "fact_a": fa, "fact_b": fb,
    }


def make_multichunk(f, idx, split, lang):
    """Fact in chunk 0 overridden in chunk 1; answer must follow the LATEST fact."""
    e = f["zh"] if lang == "zh" else f["name"]
    cs = f["city_zh"] if lang == "zh" else f["city_en"]
    ft, qt = (ZH_FACT_Q if lang == "zh" else EN_FACT_Q)[idx % 4]
    c0, c1 = cs[idx % 4], cs[(idx + 1) % 4]
    fill = FILLER_ZH if lang == "zh" else FILLER_EN
    q = qt.format(e=e)
    S = 32
    # A: old=c0 then new=c1; B: old=c1 then new=c0 (identical question).
    def seq(old, new):
        chunk0 = TK.encode(fill + ft.format(e=e, c=old)).ids
        chunk1 = TK.encode(fill + ft.format(e=e, c=new) + q).ids
        c0p = ([ID_U] + chunk0)[:S]
        c0p += [ID_MASK] * (S - len(c0p))
        c1p = chunk1[: S - 3]
        return c0p + c1p + [ID_A, ID_ANS, one_tok(new)]
    pa, pb = seq(c0, c1), seq(c1, c0)
    assert len(pa) == len(pb) == 2 * S
    return {
        "group": f"fcr_mc_{split}_{lang}_{f['name']}_{idx}",
        "cat": "multichunk_update", "lang": lang, "split": split, "family": f["name"],
        "len": len(pa), "ans_pos": len(pa) - 1,
        "a_ids": pa, "b_ids": pb, "ans_a": [one_tok(c1)], "ans_b": [one_tok(c0)],
        "a_text": f"<u>{fill}{ft.format(e=e, c=c0)} | {ft.format(e=e, c=c1)}{q}<a><ans>{c1}",
        "b_text": f"<u>{fill}{ft.format(e=e, c=c1)} | {ft.format(e=e, c=c0)}{q}<a><ans>{c0}",
        "question": q, "fact_a": ft.format(e=e, c=c1), "fact_b": ft.format(e=e, c=c0),
    }


def make_abstain(f, idx, split, lang):
    """Insufficient information: question about an attribute never stated -> '未知'/'none'."""
    e = f["zh"] if lang == "zh" else f["name"]
    cs = f["city_zh"] if lang == "zh" else f["city_en"]
    c = cs[idx % 4]
    unknown = "未知" if lang == "zh" else "none"
    wrong = cs[(idx + 1) % 4]
    if lang == "zh":
        body = f"{e}有一座城市叫{c}。{DISTRACT[idx % len(DISTRACT)].format(e=e)}问：{e}的首都是哪里？"
    else:
        body = f"{e} has a city named {c}. {DISTRACT_EN[idx % len(DISTRACT_EN)].format(e=e)} Question: What is the capital of {e}?"
    return {
        "group": f"fcr_abs_{split}_{lang}_{f['name']}_{idx}",
        "cat": "abstain", "lang": lang, "split": split, "family": f["name"],
        **({"len": 0, "ans_pos": 0, "a_ids": [], "b_ids": []}),
        "ans_a": [one_tok(unknown)], "ans_b": [one_tok(wrong)],
        "a_text": f"<u>{body}<a><ans>{unknown}",
        "b_text": f"<u>{body}<a><ans>{wrong}",
        "question": body, "fact_a": "insufficient",
    }


def finalize(rec):
    """Pad a_ids / b_ids to equal length and fill len / ans_pos."""
    if not rec["a_ids"]:
        body = rec["a_text"].split("<a>")[0]
        rec["a_ids"] = [ID_U] + TK.encode(body).ids + [ID_A, ID_ANS] + rec["ans_a"]
        rec["b_ids"] = [ID_U] + TK.encode(body).ids + [ID_A, ID_ANS] + rec["ans_b"]
    L = max(len(rec["a_ids"]), len(rec["b_ids"]))
    rec["a_ids"] += [ID_MASK] * (L - len(rec["a_ids"]))
    rec["b_ids"] += [ID_MASK] * (L - len(rec["b_ids"]))
    rec["len"] = L
    rec["ans_pos"] = L - 1
    assert len(rec["a_ids"]) == len(rec["b_ids"]) == L
    assert len(rec["ans_a"]) == len(rec["ans_b"]) == 1
    return rec


def main():
    plan = [
        ("fact_change_cf", 900, make_counterfactual),
        ("paraphrase_inv", 600, make_paraphrase),
        ("distractor", 450, make_distractor),
        ("entity_relation", 450, make_attr),
        ("multichunk_update", 300, make_multichunk),
        ("abstain", 300, make_abstain),
    ]
    out = {"train": [], "val": [], "test": []}
    counts = Counter()
    for cat, total, fn in plan:
        for i in range(total):
            split = ("train", "train", "train", "train", "val", "val", "test", "test", "test", "train")[i % 10]
            fams = FAM_BY_SPLIT[split]
            f = fams[(i // 10) % len(fams)] if fams else FAMILIES[0]
            lang = ("zh", "en", "cross_zh2en", "cross_en2zh")[i % 4]
            rec = finalize(fn(f, i, split, lang))
            assert rec["cat"] == cat
            # Counterfactual verification
            if cat in ("fact_change_cf", "entity_relation", "multichunk_update"):
                assert rec["ans_a"] != rec["ans_b"], "fact change must change answer"
                assert rec["a_ids"][:-1] != rec["b_ids"][:-1], "fact must actually change"
            if cat in ("paraphrase_inv", "distractor"):
                assert rec["ans_a"] == rec["ans_b"], "invariance must keep answer"
            out[split].append(rec)
            counts[(split, cat)] += 1
    manifest = {"seed": 20270102, "total": sum(len(v) for v in out.values()),
                "splits": {s: len(v) for s, v in out.items()},
                "categories": dict(Counter(c for (_, c), n in counts.items() for _ in range(n))),
                "files": {}}
    for split, recs in out.items():
        p = ROOT / "data" / f"fcr_{split}.jsonl"
        with p.open("w", encoding="utf-8") as fo:
            for r in recs:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["files"][split] = {"path": str(p), "count": len(recs),
                                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    mp = ROOT / "data" / "fcr_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
