"""P3-GEN-ROOT 只读诊断：同一上下文只改一个关键事实，对比 Teacher-Forcing 与自回归。
覆盖：短上下文/跨Chunk、事实问句/MCQ、原始/MCQ/INSTRUCT 三个权重。
"""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p3_gen_root"
OUT.mkdir(parents=True, exist_ok=True)

FILLER = ("背景资料：本次记录用于说明城市与人员的居住信息，以下条目按顺序排列，"
          "每条均包含姓名、时间与地点三个字段，供后续核对使用。") + "\n"

probes = []


def add(id, tag, prompt, target, long_ctx=False):
    p = (FILLER * 4) + prompt if long_ctx else prompt
    probes.append({"id": id, "tag": tag, "prompt": p, "target": target, "max_new": 16})


# 用户指定的最小事实对照（短）
add("FACT_A_short", "fact_short", "<u>小明住在北京。小红住在上海。\n问：小明住在哪里？<a><ans>", "北京")
add("FACT_B_short", "fact_short", "<u>小明住在上海。小红住在北京。\n问：小明住在哪里？<a><ans>", "上海")
add("FACT_C_short", "fact_short", "<u>小明住在北京。小红住在上海。\n问：小红住在哪里？<a><ans>", "上海")
# 同样三题，加 4 段填充 → 跨多 Chunk
add("FACT_A_long", "fact_long", "<u>小明住在北京。小红住在上海。\n问：小明住在哪里？<a><ans>", "北京", True)
add("FACT_B_long", "fact_long", "<u>小明住在上海。小红住在北京。\n问：小明住在哪里？<a><ans>", "上海", True)
add("FACT_C_long", "fact_long", "<u>小明住在北京。小红住在上海。\n问：小红住在哪里？<a><ans>", "上海", True)
# 纯文本版（无特殊标记）
add("FACT_A_plain", "fact_plain", "小明住在北京。小红住在上海。问：小明住在哪里？答案：", "北京")
add("FACT_B_plain", "fact_plain", "小明住在上海。小红住在北京。问：小明住在哪里？答案：", "上海")
# 数学短/长对照
add("MATH_A_short", "math_short", "<u>2 + 3 = ?\n答案：<a><ans>", "5")
add("MATH_B_short", "math_short", "<u>4 + 5 = ?\n答案：<a><ans>", "9")
add("MATH_A_long", "math_long", "<u>2 + 3 = ?\n答案：<a><ans>", "5", True)
# MCQ 选项位置轮换（同一题面，只改选项顺序）
add("MCQ_A", "mcq", "<u>题目：2+3等于多少？\nA. 5\nB. 4\nC. 6\nD. 7\n请从四个选项中选择一个。\n答案：<a><ans>", "A")
add("MCQ_C", "mcq", "<u>题目：2+3等于多少？\nA. 4\nB. 6\nC. 5\nD. 7\n请从四个选项中选择一个。\n答案：<a><ans>", "C")
add("MCQ_A_long", "mcq_long", "<u>题目：2+3等于多少？\nA. 5\nB. 4\nC. 6\nD. 7\n请从四个选项中选择一个。\n答案：<a><ans>", "A", True)
add("MCQ_C_long", "mcq_long", "<u>题目：2+3等于多少？\nA. 4\nB. 6\nC. 5\nD. 7\n请从四个选项中选择一个。\n答案：<a><ans>", "C", True)

ip = OUT / "probes.jsonl"
ip.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in probes) + "\n", encoding="utf-8")

CKPTS = {
    "ORIG": str(ROOT / "runs" / "v03_round5_b3_dlg25" / "ckpt" / "ckpt_step17500.sxw"),
    "MCQ": str(ROOT / "runs" / "p1_ans_micro_hi" / "ckpt" / "final.sxw"),
    "INSTRUCT": str(ROOT / "runs" / "p2_instruct_v2" / "ckpt" / "final.sxw"),
}
env = os.environ.copy()
env["PATH"] = r"C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")

summary = {}
for name, ck in CKPTS.items():
    op = OUT / f"{name}_diag.jsonl"
    lp = OUT / f"{name}.log"
    t0 = time.time()
    with lp.open("w", encoding="utf-8") as lf:
        rc = subprocess.run([str(ROOT / "build" / "sxpl_infer.exe"), "model_kind=sxpl", "mode=diag",
                             f"ckpt={ck}", f"input_jsonl={ip}", f"out_jsonl={op}", "max_new=16"],
                            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    print(f"=== {name} rc={rc} wall={time.time()-t0:.1f}s", flush=True)
    rows = [json.loads(l) for l in op.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        ar = r["ar"]
        first = ar[0]["next_id"] if ar else -1
        ent0 = float(ar[0]["entropy"]) if ar else 0.0
        pt0 = float(ar[0]["p_target"]) if ar else 0.0
        hn = [float(s["h_norm"]) for s in ar]
        hd = [float(s["h_delta"]) for s in ar]
        line = (f"  {r['id']:16s} len={r['prompt_len']:3d} TF_ce={float(r['tf_mean_ce']):6.3f} "
                f"TF_top1={float(r['tf_top1']):.2f} TF_pT={float(r['tf_p_target']):.4f} "
                f"AR_first={first:5d} AR_pT={pt0:.4f} AR_ent={ent0:.3f} "
                f"Hnorm={min(hn):.2f}..{max(hn):.2f} Hdelta_max={max(hd) if hd else 0:.3f}")
        print(line, flush=True)
    summary[name] = rows
(OUT / "all_diag.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
print("P3_GEN_ROOT_DONE ->", OUT / "all_diag.json")
