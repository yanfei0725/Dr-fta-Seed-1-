"""P0-GEN-DIAG: 5组最小生成诊断，固定 ckpt_step17500，贪心解码，不做训练也不改架构。"""
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p0_gen_diag"
OUT.mkdir(parents=True, exist_ok=True)
CKPT = str(ROOT / "runs" / "v03_round5_b3_dlg25" / "ckpt" / "ckpt_step17500.sxw")
Q_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")

qs = [json.loads(l) for l in Q_PATH.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["paper"] == "A"][:20]
key = json.loads(K_PATH.read_text(encoding="utf-8"))


def opt_lines(q):
    return "\n".join(f"{k}. {q['options'][k]}" for k in "ABCD")


sets = {}
# P0-1: 原始项目格式
sets["P0-1"] = [{"id": q["id"], "prompt": "<u>" + q["question"] + "\n" + opt_lines(q) + "\n请只输出选项字母A/B/C/D。<a><ans>",
                 "gold": key[q["id"]]["answer"]} for q in qs]
# P0-2: 普通自然语言回答（带选项，纯文本，无特殊标记）
sets["P0-2"] = [{"id": q["id"], "prompt": "问题：" + q["question"] + "\n" + opt_lines(q) + "\n请直接给出你的回答。",
                 "gold": key[q["id"]]["answer"]} for q in qs]
# P0-3: 只输出A/B/C/D（纯文本指令）
sets["P0-3"] = [{"id": q["id"], "prompt": "问题：" + q["question"] + "\n" + opt_lines(q) + "\n只输出一个字母：",
                 "gold": key[q["id"]]["answer"]} for q in qs]
# P0-4: 自由回答，不提供选项
sets["P0-4"] = [{"id": q["id"], "prompt": "请回答：" + q["question"], "gold": None} for q in qs]
# P0-5: 固定答案位置轮换，5个知识点 x 4个位置
rot_items = [
    {"stem": "2 + 3 = ?", "correct": "5", "wrong": ["4", "6", "7"]},
    {"stem": "水的化学式是什么？", "correct": "H2O", "wrong": ["CO2", "O2", "NaCl"]},
    {"stem": "在北半球，太阳通常从哪个方向升起？", "correct": "东", "wrong": ["西", "南", "北"]},
    {"stem": "地球为什么会有昼夜交替？", "correct": "地球自转", "wrong": ["地球公转", "月球遮挡", "太阳绕地球转"]},
    {"stem": "地图通常用什么表示山脉？", "correct": "棕色等高线或地形阴影", "wrong": ["蓝色线条", "绿色方框", "红色星号"]},
]
p05 = []
for i, it in enumerate(rot_items):
    for pos in range(4):
        opts = it["wrong"][:]
        opts.insert(pos, it["correct"])
        letters = "ABCD"
        p05.append({"id": f"P05_{i}_{letters[pos]}", "prompt": "问题：" + it["stem"] + "\n"
                    + "\n".join(f"{letters[j]}. {opts[j]}" for j in range(4))
                    + "\n只输出一个字母：", "gold": letters[pos]})
sets["P0-5"] = p05

env = os.environ.copy()
env["PATH"] = r"C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")


def extract(raw):
    s = (raw or "").strip()
    exact = s in ("A", "B", "C", "D")
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", s)
    return (m.group(0) if m else ""), exact


summary = {}
for name, items in sets.items():
    ip = OUT / f"{name}_in.jsonl"
    op = OUT / f"{name}_pred.jsonl"
    lp = OUT / f"{name}.log"
    with ip.open("w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "max_new": 20, "temp": 0.0, "top_k": 1}, ensure_ascii=False) + "\n")
    cmd = [str(ROOT / "build" / "sxpl_infer.exe"), "model_kind=sxpl", "mode=batch_jsonl", f"ckpt={CKPT}",
           f"input_jsonl={ip}", f"out_jsonl={op}", "max_new=20", "temp=0", "top_k=1", "stop_tok=14", "seed=20261214"]
    t0 = time.time()
    with lp.open("w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    preds = {r["id"]: r for r in (json.loads(l) for l in op.read_text(encoding="utf-8").splitlines() if l.strip())}
    recs = []
    hits = exact = invalid = 0
    for r in items:
        p = preds.get(r["id"], {})
        raw = p.get("pred_raw", "")
        letter, is_exact = extract(raw)
        hit = (r["gold"] is not None and letter == r["gold"])
        hits += int(hit); exact += int(is_exact); invalid += int(not letter)
        recs.append({"id": r["id"], "gold": r["gold"], "pred": letter, "exact": is_exact, "correct": hit,
                     "raw": raw, "n_new": p.get("n_new", -1)})
    dist = Counter(r["pred"] for r in recs)
    s = {"exp": name, "n": len(items), "rc": rc, "wall_s": round(time.time()-t0, 2),
         "correct": hits, "format_exact": exact, "invalid": invalid,
         "letter_dist": dict(dist),
         "avg_n_new": round(sum(r["n_new"] for r in recs)/len(recs), 2),
         "records": recs}
    (OUT / f"{name}_report.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    summary[name] = {k: v for k, v in s.items() if k != "records"}
    print(name, json.dumps(summary[name], ensure_ascii=False), flush=True)

(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("P0_GEN_DIAG_DONE ->", OUT / "summary.json")
