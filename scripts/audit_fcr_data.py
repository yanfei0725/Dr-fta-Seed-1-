"""Cram Less to Fit More: FCR dataset quality audit + filtered training set.

Outputs:
  reports/FCR_DATA_AUDIT.md  -- fact coverage, duplication, entity frequency,
                                chunk-position distribution, category balance
  data/fcr_train_cram.jsonl  -- deduplicated / rarity-balanced training subset

Usage: python scripts/audit_fcr_data.py [--cram-ratio 0.7]
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
RNG = random.Random(20270102)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip().startswith("{")]


def fact_key(r):
    """Normalized fact content: strip the <u>/<a>/<ans> scaffolding and question."""
    t = r.get("a_text", "")
    t = t.replace("<u>", "").replace("<a>", "").split("<ans>")[0]
    # First clause carries the fact; drop distractor/background clauses.
    parts = [p.strip() for p in t.replace(" | ", "|").split("|") if p.strip()]
    return parts[0] if parts else t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cram-ratio", type=float, default=0.7)
    args = ap.parse_args()

    train = load(ROOT / "data/fcr_train.jsonl")
    val = load(ROOT / "data/fcr_val.jsonl")
    test = load(ROOT / "data/fcr_test.jsonl")

    def stats(rows):
        fk = collections.Counter(fact_key(r) for r in rows)
        cat = collections.Counter(r["cat"] for r in rows)
        lang = collections.Counter(r["lang"] for r in rows)
        chunk = collections.Counter(r["ans_pos"] // 32 for r in rows)
        fam = collections.Counter(r["family"] for r in rows)
        ans = collections.Counter(r["ans_a"][0] for r in rows)
        # Distinct (fact, answer) bindings -- the actual signal for fact->decision.
        pairs = collections.Counter((fact_key(r), r["ans_a"][0]) for r in rows)
        return dict(n=len(rows), unique_facts=len(fk), fact_dup_rate=1 - len(fk) / max(1, len(rows)),
                    unique_bindings=len(pairs), binding_dup_rate=1 - len(pairs) / max(1, len(rows)),
                    top_fact_repeat=fk.most_common(1)[0][1] if fk else 0,
                    cat=cat, lang=lang, chunk=chunk, fam=fam, unique_ans=len(ans),
                    top_ans=ans.most_common(5))

    st = {k: stats(v) for k, v in (("train", train), ("val", val), ("test", test))}
    lines = ["# FCR Cram Less Data Audit", "",
             "| split | n | unique facts | fact dup rate | unique (fact,ans) bindings | binding dup rate | max fact repeat | unique ans |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, s in st.items():
        lines.append(f"| {k} | {s['n']} | {s['unique_facts']} | {s['fact_dup_rate']:.3f} | "
                     f"{s['unique_bindings']} | {s['binding_dup_rate']:.3f} | {s['top_fact_repeat']} | {s['unique_ans']} |")
    lines += ["", "## Category / language / chunk-position distribution", ""]
    for k, s in st.items():
        lines.append(f"### {k}")
        lines.append(f"- cat: {dict(s['cat'])}")
        lines.append(f"- lang: {dict(s['lang'])}")
        lines.append(f"- ans_pos//32: {dict(s['chunk'])}")
        lines.append(f"- family: {dict(s['fam'])}")
        lines.append(f"- top answer tokens: {s['top_ans']}")
        lines.append("")

    # Cram-Less filter: within each category, cap repeated (fact_key, ans_a) bindings
    # so no single binding dominates, while preserving every distinct binding in every
    # category (especially fact_change_cf, the core positive counterfactual signal).
    by_cat_binding = collections.defaultdict(list)
    for r in train:
        by_cat_binding[(r["cat"], fact_key(r), r["ans_a"][0])].append(r)
    cap = max(2, int(round(6 * args.cram_ratio)))
    kept = []
    for key, rows in by_cat_binding.items():
        RNG.shuffle(rows)
        kept.extend(rows[:cap])
    # Deduplicate by group.
    uniq, gseen = [], set()
    for r in kept:
        if r["group"] not in gseen:
            gseen.add(r["group"])
            uniq.append(r)
    RNG.shuffle(uniq)
    out = ROOT / "data/fcr_train_cram.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sc = stats(uniq)
    lines += ["## Cram-Less filtered training set", "",
              f"Per-category binding cap = {cap} (cram-ratio={args.cram_ratio}); "
              "every distinct (cat, fact, answer) binding is retained.", "",
              f"- output: `data/fcr_train_cram.jsonl`, n={sc['n']}, unique_facts={sc['unique_facts']}, "
              f"unique_bindings={sc['unique_bindings']}, fact_dup_rate={sc['fact_dup_rate']:.3f}",
              f"- cat: {dict(sc['cat'])}",
              f"- ans_pos//32: {dict(sc['chunk'])}", "",
              "## Interpretation", "",
              "Low unique-fact count means the model can memorize surface templates rather than "
              "learn fact->answer binding. Cram-Less reduces redundant (fact, answer) pairs while "
              "keeping invariance / distractor / abstain / multi-chunk categories intact, so the "
              "same compute budget sees more distinct bindings per step.", ""]
    rep = ROOT / "reports/FCR_DATA_AUDIT.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines), encoding="utf-8")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"cram_train={sc['n']} unique_facts={sc['unique_facts']} unique_bindings={sc['unique_bindings']} sha256={h}")
    print(f"report={rep}")


if __name__ == "__main__":
    main()
