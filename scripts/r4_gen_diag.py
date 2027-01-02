#!/usr/bin/env python3
"""R4-CSMPS E: read-only generation degeneration / unlikelihood diagnostic."""
import json, math, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def analyze(path):
    d = json.load(open(path, encoding="utf-8"))
    # r0_gen.json stores {"prompts":[...]} as a JSON-encoded string field (double-encoded)
    p = d.get("prompts")
    if isinstance(p, str):
        p = json.loads(p)
    rows = []
    for r in p:
        ids = r["gen_ids"]
        cnt = Counter(ids)
        top_id, top_n = cnt.most_common(1)[0]
        # unlikelihood proxy: top1_p ~ 1 => -log(1 - top1_p) diverges
        p1 = min(max(float(r["top1_p"]), 0.0), 1.0 - 1e-12)
        ul = -math.log(1.0 - p1)
        rows.append({
            "prompt_index": r["prompt_index"], "mode": r["mode"],
            "entropy": float(r["entropy_mean"]), "top1_p": p1,
            "rep4": float(r["rep4"]), "distinct1": float(r["distinct1"]),
            "top_token": top_id, "top_token_freq": top_n,
            "unlikelihood_proxy": ul, "h_norm": float(r["h_norm_mean"]),
        })
    greedy = [r for r in rows if r["mode"] == "greedy"]
    sampled = [r for r in rows if r["mode"] == "sample_t0.8_k40"]
    same = all(g["top_token"] == s["top_token"] and g["rep4"] == s["rep4"]
               for g, s in zip(greedy, sampled))
    out = {
        "source": str(path), "rows": rows,
        "greedy_equals_sample": same,
        "mean_rep4": sum(r["rep4"] for r in rows) / len(rows),
        "mean_distinct1": sum(r["distinct1"] for r in rows) / len(rows),
        "mean_entropy": sum(r["entropy"] for r in rows) / len(rows),
        "mean_unlikelihood_proxy": sum(r["unlikelihood_proxy"] for r in rows) / len(rows),
    }
    return out


if __name__ == "__main__":
    res = [analyze(Path(p)) for p in sys.argv[1:]]
    dst = ROOT / "scratch_lt" / "r4_gen_diag.json"
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res:
        print(Path(r["source"]).name, "rep4=%.4f distinct1=%.4f ent=%.4f greedy==sample=%s top_tokens=%s" %
              (r["mean_rep4"], r["mean_distinct1"], r["mean_entropy"], r["greedy_equals_sample"],
               [x["top_token"] for x in r["rows"] if x["mode"] == "greedy"]))
