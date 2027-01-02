"""评估 MCQ 阶段权重：隔离 holdout 400 题 + DRAFTA-200 A 卷（新模板与原模板）。"""
import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p1_eval"
OUT.mkdir(parents=True, exist_ok=True)
Q200 = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K200 = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")


def build_prompt(q, style="new"):
    o = q["options"]
    lines = [q["question"]] + [f"{k}. {o[k]}" for k in "ABCD"]
    if style == "new":
        return "<u>题目：" + q["question"] + "\n" + "\n".join(f"{k}. {o[k]}" for k in "ABCD") \
               + "\n请从四个选项中选择一个。\n答案：<a><ans>"
    return "<u>" + "\n".join(lines) + "\n请只输出选项字母A/B/C/D。<a><ans>"


def score(in_path, out_path, gold_map, ckpt, tag):
    env = os.environ.copy()
    env["PATH"] = r"C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")
    env["SXPL_DIAG_LOGITS"] = "1"
    cmd = [str(ROOT / "build" / "sxpl_infer.exe"), "model_kind=sxpl", "mode=batch_jsonl", f"ckpt={ckpt}",
           f"input_jsonl={in_path}", f"out_jsonl={out_path}", "max_new=8", "temp=0", "top_k=1", "stop_tok=14", "seed=20261214"]
    lp = OUT / f"{tag}.log"
    with lp.open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = []
    for r in rows:
        raw = r["pred_raw"].strip()
        core = raw.replace("<end>", "").strip()
        exact = core in ("A", "B", "C", "D") and "<end>" in raw
        m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", raw)
        pred = m.group(0) if m else ""
        g = gold_map[r["id"]]
        d = r.get("diag", {})
        recs.append({"id": r["id"], "gold": g, "pred": pred, "exact": exact, "correct": pred == g,
                     "raw": raw, "pA": d.get("pA"), "pB": d.get("pB"), "pC": d.get("pC"), "pD": d.get("pD"),
                     "entropy": d.get("entropy")})
    acc = sum(r["correct"] for r in recs) / len(recs)
    exact_rate = sum(r["exact"] for r in recs) / len(recs)
    dist = Counter(r["pred"] for r in recs)
    # 按 gold 位置统计正确率（位置均衡性）
    by_gold = {k: round(sum(r["correct"] for r in recs if r["gold"] == k) / max(1, sum(r["gold"] == k for r in recs)), 4)
               for k in "ABCD"}
    s = {"tag": tag, "ckpt": ckpt, "n": len(recs), "accuracy": round(acc, 4),
         "format_exact": round(exact_rate, 4), "pred_dist": dict(dist), "by_gold_pos": by_gold,
         "mean_pABCD": {k: round(sum(r[k] or 0 for r in recs) / len(recs), 5) for k in ["pA", "pB", "pC", "pD"]},
         "mean_entropy": round(sum(r["entropy"] or 0 for r in recs) / len(recs), 4),
         "records": recs}
    (OUT / f"{tag}.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "records"}, ensure_ascii=False), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="p1")
    args = ap.parse_args()
    # holdout
    hold = [json.loads(l) for l in (ROOT / "data" / "p1_ans_micro" / "holdout" / "input.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hip = OUT / "hold_in.jsonl"
    hip.write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "gold"}, ensure_ascii=False) for r in hold) + "\n", encoding="utf-8")
    score(hip, OUT / "hold_pred.jsonl", {r["id"]: r["gold"] for r in hold}, args.ckpt, f"{args.tag}_holdout")
    # DRAFTA-200 A 卷，两种模板
    qs = [json.loads(l) for l in Q200.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["paper"] == "A"]
    key = {k: v["answer"] for k, v in json.loads(K200.read_text(encoding="utf-8")).items() if k.startswith("DRAFTA-A-")}
    for style in ["new", "old"]:
        ip = OUT / f"a200_{style}_in.jsonl"
        ip.write_text("\n".join(json.dumps({"id": q["id"], "prompt": build_prompt(q, style), "max_new": 8,
                                             "temp": 0, "top_k": 1}, ensure_ascii=False) for q in qs) + "\n", encoding="utf-8")
        score(ip, OUT / f"a200_{style}_pred.jsonl", key, args.ckpt, f"{args.tag}_A200_{style}")


if __name__ == "__main__":
    main()
