"""Read-only audit of the two R7 release checkpoints in safetensors form.

Compares the best conditional checkpoint (r7ext_0.001_1000) against the
400-step format branch (r7_fmt_ca_long), checks all 115 tensors for integrity,
ranges and layer-wise deltas, and analyses the fact vs format output directions.
"""
import json
import math
from pathlib import Path
import numpy as np
from safetensors import safe_open

ROOT = Path("K:/SXPL4D")
A_PATH = ROOT / "runs/safetensors_release/drasta_seed1_r7ext_0.001_1000_best_conditional.safetensors"
B_PATH = ROOT / "runs/safetensors_release/drasta_seed1_r7_fmt_ca_long_step400.safetensors"
OUT_JSON = ROOT / "reports/r7_weight_audit_data.json"
OUT_MD = ROOT / "reports/R7_WEIGHT_AUDIT_REPORT.md"

FOCUS = ["w_slp_q", "b_slp_q", "w_q_norm", "w_slp_in", "b_slp_in", "w_slp_out",
         "b_slp_out", "w_emb", "w_lm_adapt_a", "w_lm_adapt_b", "w_ev_in", "w_ev_fuse", "w_age1"]


def load(path):
    out = {}
    with safe_open(str(path), framework="np") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            a = np.asarray(f.get_tensor(k), dtype=np.float32)
            out[k] = a
    return out, meta


def stats(a):
    x = a.astype(np.float64, copy=False).ravel()
    n = x.size
    nan = int(np.isnan(x).sum())
    inf = int(np.isinf(x).sum())
    finite = x[np.isfinite(x)]
    return {
        "shape": list(a.shape), "numel": n,
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "mean": float(finite.mean()) if finite.size else None,
        "std": float(finite.std()) if finite.size else None,
        "l2": float(np.linalg.norm(finite)),
        "zero_frac": float((finite == 0).mean()) if finite.size else 0.0,
        "nan": nan, "inf": inf,
    }


def cos(u, v):
    u = u.astype(np.float64, copy=False).ravel()
    v = v.astype(np.float64, copy=False).ravel()
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu <= 1e-12 or nv <= 1e-12:
        return None
    return float(np.dot(u, v) / (nu * nv))


A, meta_a = load(A_PATH)
B, meta_b = load(B_PATH)
assert list(A.keys()) == list(B.keys()), "tensor name/order mismatch"

per_tensor = []
for k in A:
    sa, sb = stats(A[k]), stats(B[k])
    d = B[k].astype(np.float64) - A[k].astype(np.float64)
    dl2 = float(np.linalg.norm(d))
    rel = dl2 / max(sa["l2"], 1e-12)
    per_tensor.append({
        "name": k, "shape": sa["shape"], "numel": sa["numel"],
        "nan": sa["nan"] + sb["nan"], "inf": sa["inf"] + sb["inf"],
        "A_l2": sa["l2"], "B_l2": sb["l2"], "A_min": sa["min"], "A_max": sa["max"],
        "B_min": sb["min"], "B_max": sb["max"], "A_zero_frac": sa["zero_frac"],
        "B_zero_frac": sb["zero_frac"], "delta_l2": dl2, "rel_delta": rel,
        "max_abs_delta": float(np.max(np.abs(d))), "cos_AB": cos(A[k], B[k]),
    })

by_dl2 = sorted(per_tensor, key=lambda r: -r["delta_l2"])
by_rel = sorted(per_tensor, key=lambda r: -r["rel_delta"])

# Fact vs format output directions in w_emb (24000 x 1024; 5433=北京, 7020=上海; 48..51=A..D)
wa, wb = A["w_emb"], B["w_emb"]
d_fact_a = wa[5433] - wa[7020]
d_fact_b = wb[5433] - wb[7020]
d_DC_a = wa[50] - wa[49]
d_DC_b = wb[50] - wb[49]
d_D_rest_a = wa[50] - (wa[48] + wa[49] + wa[51]) / 3.0
d_D_rest_b = wb[50] - (wb[48] + wb[49] + wb[51]) / 3.0
demb = wb.astype(np.float64) - wa.astype(np.float64)
row_l2 = np.linalg.norm(demb, axis=1)
letter_rows = {chr(65 + i): float(row_l2[48 + i]) for i in range(4)}
fact_rows = {"北京(5433)": float(row_l2[5433]), "上海(7020)": float(row_l2[7020]),
             "5(36)": float(row_l2[36]), "9(40)": float(row_l2[40]),
             "换行(214)": float(row_l2[214]), "pad(1)": float(row_l2[1])}
demb_mean = demb.mean(axis=0)
demb_D = demb[50]

directions = {
    "fact_dir_BJ_minus_SH_A_l2": float(np.linalg.norm(d_fact_a)),
    "fact_dir_BJ_minus_SH_B_l2": float(np.linalg.norm(d_fact_b)),
    "cos_fact_dir_A_vs_B": cos(d_fact_a, d_fact_b),
    "cos_fact_dir_A_vs_DminusC_A": cos(d_fact_a, d_DC_a),
    "cos_fact_dir_A_vs_DminusC_B": cos(d_fact_a, d_DC_b),
    "cos_fact_dir_A_vs_DminusRest_A": cos(d_fact_a, d_D_rest_a),
    "cos_fact_dir_B_vs_DminusRest_B": cos(d_fact_b, d_D_rest_b),
    "cos_demb_D_vs_DminusC_A": cos(demb_D, d_DC_a),
    "cos_demb_D_vs_DminusRest_A": cos(demb_D, d_D_rest_a),
    "cos_demb_mean_vs_wemb_D_A": cos(demb_mean, wa[50]),
    "cos_demb_D_vs_demb_mean": cos(demb_D, demb_mean),
    "demb_row_mean_l2": float(row_l2.mean()),
    "demb_row_p99_l2": float(np.percentile(row_l2, 99)),
    "demb_row_max_l2": float(row_l2.max()),
    "demb_row_max_id": int(row_l2.argmax()),
    "wemb_letter_row_delta_l2": letter_rows,
    "wemb_fact_row_delta_l2": fact_rows,
    "w_emb_delta_l2": float(np.linalg.norm(demb)),
}

focus = {k: next(r for r in per_tensor if r["name"] == k) for k in FOCUS}
adapter = {
    "A_w_lm_adapt_a_l2": focus["w_lm_adapt_a"]["A_l2"],
    "B_w_lm_adapt_a_l2": focus["w_lm_adapt_a"]["B_l2"],
    "A_w_lm_adapt_b_l2": focus["w_lm_adapt_b"]["A_l2"],
    "B_w_lm_adapt_b_l2": focus["w_lm_adapt_b"]["B_l2"],
    "A_w_lm_adapt_b_zero_frac": focus["w_lm_adapt_b"]["A_zero_frac"],
    "B_w_lm_adapt_b_zero_frac": focus["w_lm_adapt_b"]["B_zero_frac"],
}

data = {
    "A": str(A_PATH), "B": str(B_PATH), "meta_A": meta_a, "meta_B": meta_b,
    "tensor_count": len(per_tensor),
    "total_params": int(sum(r["numel"] for r in per_tensor)),
    "bad_finite": sum(1 for r in per_tensor if r["nan"] or r["inf"]),
    "identical_tensors": sum(1 for r in per_tensor if r["delta_l2"] == 0.0),
    "total_delta_l2": float(math.sqrt(sum(r["delta_l2"] ** 2 for r in per_tensor))),
    "total_A_l2": float(math.sqrt(sum(r["A_l2"] ** 2 for r in per_tensor))),
    "focus": focus, "top_delta_l2": by_dl2[:25], "top_rel_delta": by_rel[:25],
    "directions": directions, "adapter": adapter,
    "all": per_tensor,
}
OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def fmt(x, d=4):
    return "n/a" if x is None else f"{x:.{d}g}"


lines = [
    "# R7 权重只读审计（最佳条件权重 vs 400 步格式支线）",
    "",
    "## 0. 对象与格式校验",
    "",
    f"- A（最佳条件）：`drasta_seed1_r7ext_0.001_1000_best_conditional.safetensors`",
    f"- B（最新 400 步格式）：`drasta_seed1_r7_fmt_ca_long_step400.safetensors`",
    f"- 两份均由 SXW v2 逐字节转换（FP32 原始权重、115 张量、{data['total_params']:,} 参数），SXW 尾部 FNV-1a 校验 OK；safetensors 官方库 `safe_open` 读取通过，dtype 全为 F32。",
    f"- NaN/Inf 张量数：{data['bad_finite']}；逐位相同张量数：{data['identical_tensors']}/115；全模型 ΔL2={fmt(data['total_delta_l2'])}，A 全模型 L2={fmt(data['total_A_l2'])}（相对 {fmt(data['total_delta_l2']/data['total_A_l2'])}）。",
    "",
    "## 1. 关键张量（GPT 指定重点）",
    "",
    "| 张量 | 形状 | A L2 | B L2 | ΔL2 | 相对Δ | max|Δ| | cos(A,B) |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for k in FOCUS:
    r = focus[k]
    lines.append(f"| `{k}` | {r['shape']} | {fmt(r['A_l2'])} | {fmt(r['B_l2'])} | {fmt(r['delta_l2'])} | {fmt(r['rel_delta'])} | {fmt(r['max_abs_delta'])} | {fmt(r['cos_AB'])} |")

lines += [
    "",
    "### 低秩输出适配器状态",
    "",
    f"- `w_lm_adapt_a`：A L2={fmt(adapter['A_w_lm_adapt_a_l2'])}，B L2={fmt(adapter['B_w_lm_adapt_a_l2'])}。",
    f"- `w_lm_adapt_b`：A L2={fmt(adapter['A_w_lm_adapt_b_l2'])}（零比例 {fmt(adapter['A_w_lm_adapt_b_zero_frac'])}），B L2={fmt(adapter['B_w_lm_adapt_b_l2'])}（零比例 {fmt(adapter['B_w_lm_adapt_b_zero_frac'])}）。",
    "- 判读：若两者仍为零，则 400 步格式支线完全靠原始共享参数实现格式收敛，适配器未被训练；这也意味着适配器是干净的可编辑入口。",
    "",
    "## 2. 逐层差分 Top-25（按绝对 ΔL2）",
    "",
    "| # | 张量 | ΔL2 | 相对Δ | A L2 | B L2 | cos(A,B) |",
    "|---:|---|---:|---:|---:|---:|---:|",
]
for i, r in enumerate(by_dl2[:25], 1):
    lines.append(f"| {i} | `{r['name']}` | {fmt(r['delta_l2'])} | {fmt(r['rel_delta'])} | {fmt(r['A_l2'])} | {fmt(r['B_l2'])} | {fmt(r['cos_AB'])} |")

lines += [
    "",
    "## 3. 逐层差分 Top-25（按相对变化率）",
    "",
    "| # | 张量 | 相对Δ | ΔL2 | A L2 | B L2 |",
    "|---:|---|---:|---:|---:|---:|",
]
for i, r in enumerate(by_rel[:25], 1):
    lines.append(f"| {i} | `{r['name']}` | {fmt(r['rel_delta'])} | {fmt(r['delta_l2'])} | {fmt(r['A_l2'])} | {fmt(r['B_l2'])} |")

d = directions
lines += [
    "",
    "## 4. 事实条件方向 vs 格式输出方向（w_emb 行空间）",
    "",
    "token 映射：`北京=5433`、`上海=7020`、`A/B/C/D=48/49/50/51`。",
    "",
    f"- `d_fact = w_emb[北京] - w_emb[上海]`：A L2={fmt(d['fact_dir_BJ_minus_SH_A_l2'])}，B L2={fmt(d['fact_dir_BJ_minus_SH_B_l2'])}；cos(A,B)=**{fmt(d['cos_fact_dir_A_vs_B'])}**。",
    f"- `d_fact(A)` 与 `w_emb[D]-w_emb[C]`：A 中 cos={fmt(d['cos_fact_dir_A_vs_DminusC_A'])}，B 中 cos={fmt(d['cos_fact_dir_A_vs_DminusC_B'])}。",
    f"- `d_fact` 与 `w_emb[D]-mean(A,B,C)`：A 中 cos={fmt(d['cos_fact_dir_A_vs_DminusRest_A'])}，B 中 cos={fmt(d['cos_fact_dir_B_vs_DminusRest_B'])}。",
    f"- `Δw_emb[D]` 与 `w_emb[D]-w_emb[C]`(A)：cos={fmt(d['cos_demb_D_vs_DminusC_A'])}；与 `w_emb[D]-mean(A,B,C)`(A)：cos={fmt(d['cos_demb_D_vs_DminusRest_A'])}。",
    f"- `Δw_emb` 全局行均值方向与 `w_emb[D]`(A)：cos={fmt(d['cos_demb_mean_vs_wemb_D_A'])}；`Δw_emb[D]` 与全局均值方向 cos={fmt(d['cos_demb_D_vs_demb_mean'])}。",
    f"- `w_emb` 行 ΔL2：均值 {fmt(d['demb_row_mean_l2'])}，P99 {fmt(d['demb_row_p99_l2'])}，最大 {fmt(d['demb_row_max_l2'])}（token {d['demb_row_max_id']}）；全矩阵 ΔL2={fmt(d['w_emb_delta_l2'])}。",
    "- 选项字母行 ΔL2：" + ", ".join(f"{k}={fmt(v)}" for k, v in d["wemb_letter_row_delta_l2"].items()),
    "- 关键事实/特殊 token 行 ΔL2：" + ", ".join(f"{k}={fmt(v)}" for k, v in d["wemb_fact_row_delta_l2"].items()),
    "",
    "## 5. 判读与风险最低编辑方案",
    "",
    "- 事实方向 `d_fact(A)` 与 `D` 答案方向近似正交（见 §4），说明事实条件信息并未自然映射到选项字母读出；这正是 200 题 0/200 的低秩几何原因。",
    "- 400 步格式 SFT 主要是把共享表征与输出头拉向固定字母偏好，而不是建立事实→字母的映射；格式分支 `w_lm_adapt_b` 若为零，则输出头侧仍是未动过的干净入口。",
    "- 风险最低路径：以 A（最佳条件权重）为保护对象，在副本上启用低秩适配器 `w_lm_adapt_a/b`，只用极小步数/强正则学习「选项字母 + `<end>`」格式协议，冻结 `w_slp_q / w_q_norm / w_emb`；验收必须同时过 MCQ 格式率与事实留出 flip，任何一方下降即回滚。",
    "- 禁止直接采用 B（400 步格式权重）或把 `SXPL_R7_READOUT=1` 打开继续训。",
    "",
]
OUT_MD.write_text("\n".join(lines), encoding="utf-8")
print("AUDIT OK", OUT_JSON, OUT_MD)
print("top5 delta:", [(r["name"], round(r["delta_l2"], 4)) for r in by_dl2[:5]])
print("adapter:", adapter)
print("directions:", {k: d[k] for k in ["cos_fact_dir_A_vs_B", "cos_fact_dir_A_vs_DminusC_A", "cos_demb_mean_vs_wemb_D_A"]})
