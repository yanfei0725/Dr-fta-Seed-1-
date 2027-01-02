"""Build a cross-format transfer set mixing carm_cons (person/place/question-embedded
facts) with FCR-Diverse replay, so a frozen FCR-Diverse checkpoint can adapt to the
old format without forgetting FCR-Diverse accuracy.

Output: data/fcr_mix_train.jsonl (carm_cons-derived pairs + FCR-Diverse replay)
"""
import json
import random
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
RNG = random.Random(20270104)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip().startswith("{")]


def pair_from(group, cat, x, y, ga, gb, lang="zh", family="cons"):
    a = x["ids"]; b = y["ids"]
    L = max(len(a), len(b))
    a = a + [4] * (L - len(a))
    b = b + [4] * (L - len(b))
    return {
        "group": group, "cat": cat, "lang": lang, "split": "train", "family": family,
        "len": L, "ans_pos": L - 1, "a_ids": a, "b_ids": b, "ans_a": [ga], "ans_b": [gb],
        "a_text": x["text"], "b_text": y["text"],
        "fact_a": x["text"].split("<a>")[0], "fact_b": y["text"].split("<a>")[0],
    }


def main():
    cons = load(ROOT / "data/carm_cons.jsonl")
    div = load(ROOT / "data/fcrd_train.jsonl")
    out = []
    for r in cons:
        rows = {}
        for k in ("a", "a1", "b", "b1"):
            ids = r[k + "_ids"]
            pos = r["ans_pos"] if k == "a" else r[k + "_pos"]
            rows[k] = {"ids": ids, "text": r[k + "_text"], "g": ids[pos]}
        # Counterfactual fact change: a ( Beijing ) vs b ( Shanghai )
        out.append(pair_from("mix_" + r["group"] + "_cf", "fact_change_cf",
                             rows["a"], rows["b"], rows["a"]["g"], rows["b"]["g"]))
        # Same-fact paraphrase invariance: a vs a1, b vs b1
        out.append(pair_from("mix_" + r["group"] + "_pa", "paraphrase_inv",
                             rows["a"], rows["a1"], rows["a"]["g"], rows["a1"]["g"]))
        out.append(pair_from("mix_" + r["group"] + "_pb", "paraphrase_inv",
                             rows["b"], rows["b1"], rows["b"]["g"], rows["b1"]["g"]))
    # Repeat carm_cons-derived pairs 8x and mix with 2x FCR-Diverse replay.
    out = out * 40 + div * 1
    RNG.shuffle(out)
    p = ROOT / "data/fcr_mix_train.jsonl"
    with p.open("w", encoding="utf-8") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} pairs to {p} (cons-derived={45*40}, replay={len(div)})")


if __name__ == "__main__":
    main()
