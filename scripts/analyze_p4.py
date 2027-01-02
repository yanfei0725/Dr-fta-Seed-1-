"""Aggregate P4-GRADIENT-ATTRIBUTION raw JSONL into p4_gradient_data.json and compact console tables."""
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p4_grad_attr"
CATS = ["fact_entity", "answer_content", "punctuation", "fixed_template", "plain_context"]
CKPTS = {"ORIG": "ORIG", "MCQ": "MCQ", "INSTRUCT": "INSTRUCT"}


def load(name):
    p = OUT / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def l2mean(vs):
    return math.sqrt(sum(v * v for v in vs) / max(1, len(vs)))


def cosine(a, b):
    dot = 0.0; na = 0.0; nb = 0.0
    for x, y in zip(a, b):
        dot += x * y; na += x * x; nb += y * y
    return dot / (math.sqrt(na * nb) + 1e-12)


def vec(path):
    raw = Path(path).read_bytes()
    return list(struct.unpack("<" + "f" * (len(raw) // 4), raw))


result = {"categories": CATS, "checkpoints": {}}

for name in CKPTS:
    rows = load(name)
    fwd = [r for r in rows if r["rec"] == "forward"]
    grd = [r for r in rows if r["rec"] == "grad"]
    # P4-1 by tag
    by_tag = defaultdict(lambda: {"ce": [], "g": [], "oh": [], "emb": [], "zero": [], "nan": 0, "n": 0,
                                  "paths": defaultdict(list)})
    for r in grd:
        t = r["tag"]
        d = by_tag[t]
        d["ce"].append(float(r["ce"])); d["g"].append(float(r["total_grad_norm"]))
        d["oh"].append(float(r["output_head_grad_norm"])); d["emb"].append(float(r["embedding_grad_norm"]))
        d["zero"].append(float(r["zero_frac"])); d["nan"] += int(float(r["nan_inf_count"])); d["n"] += 1
        for pn, pv in r["paths"].items():
            d["paths"][pn].append(float(pv["norm"]))
    # P4-2 by category
    cat_fwd = defaultdict(lambda: {"ce": [], "pt": [], "gp": [], "n": 0})
    cat_sample_ce = defaultdict(lambda: defaultdict(float))
    cat_sample_g = defaultdict(lambda: defaultdict(float))
    cat_grad = defaultdict(lambda: {"g": [], "oh": [], "vecs": [], "ids": []})
    for r in fwd:
        ces = [float(x) for x in r["ce"].strip(",").split(",") if x]
        pts = [float(x) for x in r["p_gold"].strip(",").split(",") if x]
        gps = [float(x) for x in r["gp"].strip(",").split(",") if x]
        cats = [int(x) for x in r["cats"].strip(",").split(",") if x]
        if len(ces) != len(cats):
            continue
        sample_tot = sum(x for x in ces if x > 0) + 1e-12
        for c, ce, pt, gp in zip(cats, ces, pts, gps):
            if ce < 0: continue
            d = cat_fwd[c]
            d["ce"].append(ce); d["pt"].append(pt); d["gp"].append(gp); d["n"] += 1
            cat_sample_ce[c][r["id"]] += ce / sample_tot
    for r in grd:
        c = int(float(r["cat"]))
        if c < 0: continue
        d = cat_grad[c]
        d["g"].append(float(r["total_grad_norm"])); d["oh"].append(float(r["output_head_grad_norm"]))
        d["ids"].append(r["id"])
        if r.get("vec_file") and Path(r["vec_file"]).exists():
            d["vecs"].append(vec(r["vec_file"]))
    sample_ids = sorted({r["id"] for r in fwd})
    cat_summary = {}
    for c in range(5):
        f = cat_fwd[c]; g = cat_grad[c]
        sims = []
        vs = g["vecs"]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                if g["ids"][i] == g["ids"][j]:
                    continue
                sims.append(cosine(vs[i], vs[j]))
        cat_summary[CATS[c]] = {
            "token_count": f["n"],
            "total_ce_contribution": sum(f["ce"]),
            "mean_ce": sum(f["ce"]) / max(1, f["n"]),
            "mean_p_gold": sum(f["pt"]) / max(1, f["n"]),
            "mean_ce_grad_proxy": sum(f["gp"]) / max(1, f["n"]),
            "grad_record_count": len(g["g"]),
            "mean_grad_norm": sum(g["g"]) / max(1, len(g["g"])),
            "mean_gradient_direction_similarity": sum(sims) / max(1, len(sims)),
            "direction_similarity_pairs": len(sims),
            "sample_normalized_ce_share": sum(cat_sample_ce[c].get(s, 0.0) for s in sample_ids) / max(1, len(sample_ids)),
            "sample_normalized_grad_share": sum(
                sum(float(x["total_grad_norm"]) for x in grd if x["id"] == s and int(float(x["cat"])) == c) /
                max(1e-12, sum(float(x["total_grad_norm"]) for x in grd if x["id"] == s))
                for s in sample_ids) / max(1, len(sample_ids)),
        }
    # P4-3 module gradient paths
    paths = defaultdict(lambda: {"norms": [], "zero": [], "nan": 0})
    for r in grd:
        for pn, pv in r["paths"].items():
            paths[pn]["norms"].append(float(pv["norm"]))
            paths[pn]["zero"].append(float(pv["zero_frac"]))
            paths[pn]["nan"] += int(float(pv["nan_inf"]))
    w_by_path = defaultdict(lambda: {"w2": 0.0, "numel": 0, "params": 0})
    wf = OUT / f"weights_{name}.jsonl"
    if wf.exists():
        for line in wf.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            w = json.loads(line)
            d = w_by_path[w["path"]]
            d["w2"] += float(w["w_norm"]) ** 2
            d["numel"] += int(w["numel"])
            d["params"] += 1
    path_summary = {}
    for p, d in paths.items():
        wn = math.sqrt(w_by_path[p]["w2"]) if p in w_by_path else 0.0
        mg = sum(d["norms"]) / max(1, len(d["norms"]))
        path_summary[p] = {
            "mean_grad_norm": mg,
            "max_grad_norm": max(d["norms"]) if d["norms"] else 0.0,
            "mean_zero_frac": sum(d["zero"]) / max(1, len(d["zero"])),
            "nan_inf_count": d["nan"], "record_count": len(d["norms"]),
            "weight_norm": wn, "numel": w_by_path[p]["numel"], "param_count": w_by_path[p]["params"],
            "relative_grad_norm": mg / (wn + 1e-12),
        }
    result["checkpoints"][name] = {
        "p4_1_by_tag": {t: {"n": d["n"], "mean_ce": sum(d["ce"]) / max(1, d["n"]),
                            "mean_grad_norm": sum(d["g"]) / max(1, d["n"]),
                            "mean_output_head_grad_norm": sum(d["oh"]) / max(1, d["n"]),
                            "mean_embedding_grad_norm": sum(d["emb"]) / max(1, d["n"]),
                            "mean_zero_frac": sum(d["zero"]) / max(1, d["n"]),
                            "nan_inf_count": d["nan"],
                            "path_mean_norm": {p: sum(v) / max(1, len(v)) for p, v in d["paths"].items()}}
                        for t, d in by_tag.items()},
        "p4_2_by_category": cat_summary,
        "p4_3_by_path": path_summary,
        "counts": {"probes": len(fwd), "grad_records": len(grd)},
    }
    fp = OUT / f"factprop_{name}.json"
    if fp.exists():
        result["checkpoints"][name]["p4_4_factprop"] = json.loads(fp.read_text(encoding="utf-8"))

(OUT / "p4_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
(ROOT / "reports" / "p4_gradient_data.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

# compact console table
for name, d in result["checkpoints"].items():
    print("==", name, "counts", d["counts"])
    print("  P4-1 by tag:")
    for t, v in d["p4_1_by_tag"].items():
        print(f"   {t:12s} n={v['n']:3d} CE={v['mean_ce']:6.3f} |g|={v['mean_grad_norm']:9.3f} "
              f"oh={v['mean_output_head_grad_norm']:8.3f} zero={v['mean_zero_frac']:.4f} nan={v['nan_inf_count']}")
    print("  P4-2 by category:")
    for c, v in d["p4_2_by_category"].items():
        print(f"   {c:16s} n={v['token_count']:5d} CEsum={v['total_ce_contribution']:9.1f} "
              f"CEmean={v['mean_ce']:6.3f} |g|={v['mean_grad_norm']:9.3f} sim={v['mean_gradient_direction_similarity']:+.3f} "
              f"tokCE={v['mean_ce']:.3f} sampCEshare={v['sample_normalized_ce_share']:.3f} sampGshare={v['sample_normalized_grad_share']:.3f}")
    print("  P4-3 paths:")
    for p, v in sorted(d["p4_3_by_path"].items(), key=lambda kv: -kv[1]["relative_grad_norm"]):
        print(f"   {p:20s} |g|={v['mean_grad_norm']:9.3f} |w|={v['weight_norm']:10.2f} rel={v['relative_grad_norm']:.6f} "
              f"numel={v['numel']:9d} zero={v['mean_zero_frac']:.4f} nan={v['nan_inf_count']}")
print("P4_ANALYSIS_DONE")
