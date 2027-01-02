"""P0-GEN-ROOT: 只读根因诊断。对照题面/选项变化，导出 <ans> 位置完整 logits 与 H_s 状态。"""
import json
import os
import struct
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p0_gen_root"
OUT.mkdir(parents=True, exist_ok=True)
CKPT = str(ROOT / "runs" / "v03_round5_b3_dlg25" / "ckpt" / "ckpt_step17500.sxw")


def mcq(q, opts, instr="请只输出选项字母A/B/C/D。"):
    return "<u>" + q + "\n" + "\n".join(f"{k}. {opts[k]}" for k in "ABCD") + "\n" + instr + "<a><ans>"


items = []
# R1: 正确答案固定在 B，题面/知识点不同
for name, q, opts in [
    ("R1_math", "2+3等于多少？", {"A": "4", "B": "5", "C": "6", "D": "7"}),
    ("R1_chem", "水的化学式是什么？", {"A": "CO2", "B": "H2O", "C": "O2", "D": "NaCl"}),
    ("R1_geo", "地球昼夜交替的主要原因是什么？", {"A": "公转", "B": "自转", "C": "月球运动", "D": "潮汐"}),
    ("R1_phys", "一个物体质量为2kg，受到6N的合力，加速度是多少？", {"A": "2m/s²", "B": "3m/s²", "C": "4m/s²", "D": "6m/s²"}),
]:
    items.append({"group": "R1", "id": name, "prompt": mcq(q, opts), "gold": "B"})

# R2: 同一题目，选项排列轮换（正确答案落 A/B/C/D）
q2 = "2+3等于多少？"
for pos, gold in enumerate("ABCD"):
    vals = ["4", "5", "6", "7"]
    vals.insert(pos, "5")
    vals = vals[:4] if pos < 3 else ["4", "6", "7", "5"]
    # explicit construction: correct '5' at pos, distractors in fixed order
    wrong = [v for v in ["4", "6", "7"]]
    vals = wrong[:]
    vals.insert(pos, "5")
    opts = {k: vals[i] for i, k in enumerate("ABCD")}
    items.append({"group": "R2", "id": f"R2_{gold}", "prompt": mcq(q2, opts), "gold": gold})

# R3: 相同选项集合 A.2 B.3 C.4 D.6，不同题目
opts3 = {"A": "2", "B": "3", "C": "4", "D": "6"}
for name, q, gold in [
    ("R3_phys", "质量2kg的物体受到6N合力，加速度是多少m/s²？", "B"),
    ("R3_div", "6除以2等于多少？", "B"),
    ("R3_add", "3+1等于多少？", "C"),
    ("R3_sum", "2+4等于多少？", "D"),
]:
    items.append({"group": "R3", "id": name, "prompt": mcq(q, opts3), "gold": gold})

# R4: 真实 C6 训练样本 Teacher-Forcing（<ans> 前 64 token 前缀）
p = ROOT / "data" / "buckets_train" / "L0_C6_S0" / "tokens.u16"
a = np.fromfile(p, dtype=np.uint16)
idx = np.where(a == 11)[0]
for j, frac in enumerate([0.05, 0.25, 0.55, 0.85]):
    i = int(idx[int(len(idx) * frac)])
    prefix_ids = a[i - 64:i].tolist()
    # 用 tokenizer 解码后重新编码，保证与推理输入一致
    raw = OUT / f"r4_{j}.u16"
    txt = OUT / f"r4_{j}.txt"
    np.array(prefix_ids, dtype=np.uint16).tofile(raw)
    subprocess.run([str(ROOT / "build" / "sxpl_tok.exe"), "dec",
                    str(ROOT / "tokenizer" / "sxpl_bpe.txt"), str(raw), str(txt)], check=True, stdout=subprocess.DEVNULL)
    s = txt.read_text(encoding="utf-8", errors="ignore")
    items.append({"group": "R4", "id": f"R4_train_{frac}", "prompt": s + "<a><ans>", "gold": None})

ip = OUT / "root_in.jsonl"
op = OUT / "root_pred.jsonl"
lgf = OUT / "root_logits.bin"
stf = OUT / "root_state.bin"
for f in [op, lgf, stf]:
    if f.exists():
        f.unlink()
with ip.open("w", encoding="utf-8") as f:
    for r in items:
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "max_new": 8, "temp": 0.0, "top_k": 1}, ensure_ascii=False) + "\n")

env = os.environ.copy()
env["PATH"] = r"C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")
env["SXPL_DIAG_LOGITS"] = "1"
env["SXPL_DIAG_LOGITS_FILE"] = str(lgf)
env["SXPL_DIAG_STATE_FILE"] = str(stf)
cmd = [str(ROOT / "build" / "sxpl_infer.exe"), "model_kind=sxpl", "mode=batch_jsonl", f"ckpt={CKPT}",
       f"input_jsonl={ip}", f"out_jsonl={op}", "max_new=8", "temp=0", "top_k=1", "stop_tok=14", "seed=20261214"]
lp = OUT / "root.log"
t0 = time.time()
with lp.open("w", encoding="utf-8") as lf:
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
print("rc", rc, "wall", round(time.time() - t0, 2), "log", lp)

preds = [json.loads(l) for l in op.read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(preds) == len(items)

# 读取完整 logits 与 H_s
logits = []
with lgf.open("rb") as f:
    while True:
        b = f.read(8)
        if not b: break
        n = struct.unpack("<q", b)[0]
        logits.append(np.frombuffer(f.read(n * 4), dtype=np.float32).copy())
states = []
with stf.open("rb") as f:
    while True:
        b = f.read(8)
        if not b: break
        n = struct.unpack("<q", b)[0]
        u = np.frombuffer(f.read(n * 2), dtype=np.uint16).copy()
        states.append(((u.astype(np.uint32) << 16).view(np.float32)))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def stats(v):
    p = softmax(v)
    return {k: round(float(p[t]), 5) for k, t in [("A", 48), ("B", 49), ("C", 50), ("D", 51)]}, \
           {k: round(float(v[t]), 3) for k, t in [("A", 48), ("B", 49), ("C", 50), ("D", 51)]}


report = []
for r, pr, lg, hs in zip(items, preds, logits, states):
    probs, lgs = stats(lg)
    report.append({
        "group": r["group"], "id": r["id"], "gold": r["gold"],
        "probs_ABCD": probs, "logits_ABCD": lgs,
        "top1": pr["diag"]["top1"], "entropy": pr["diag"]["entropy"],
        "raw": pr["pred_raw"], "H_norm": round(float(np.linalg.norm(hs)), 3),
    })
    print(f"{r['group']} {r['id']:12s} gold={str(r['gold']):4s} p={probs} logits={lgs} top1={pr['diag']['top1']} raw={pr['pred_raw'][:32]!r}")

# 组内 logits 与隐藏态相似度
print("\n=== 组内变化幅度 ===")
for g in ["R1", "R2", "R3", "R4"]:
    rs = [x for x in report if x["group"] == g]
    L = np.array([logits[i] for i, x in enumerate(report) if x["group"] == g])
    H = np.array([states[i] for i, x in enumerate(report) if x["group"] == g])
    Hn = H / np.maximum(1e-6, np.linalg.norm(H, axis=1, keepdims=True))
    cos = Hn @ Hn.T
    lmean = L.mean(axis=0)
    lstd = np.sqrt(((L - lmean) ** 2).mean(axis=0))
    print(f"{g}: ABCD_logit_std={np.round([lstd[t] for t in (48,49,50,51)],3)} "
          f"logit_range={np.round(L[:,[48,49,50,51]].max(0)-L[:,[48,49,50,51]].min(0),3)} "
          f"H_cos_offdiag={np.round(cos[np.triu_indices(len(rs),1)],5)}")

(OUT / "root_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("ROOT_DONE ->", OUT / "root_report.json")
