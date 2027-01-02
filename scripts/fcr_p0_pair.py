"""DRAFTA-FCR P0: pair base/DFR logits dumps and emit FCR_P0_SEMANTIC_AUDIT.md.

Usage:
  python scripts/fcr_p0_pair.py --base <base.jsonl> --dfr <dfr.jsonl> --out <report.md>
"""
import argparse
import json
import math
from pathlib import Path


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--dfr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, dfr = load(a.base), load(a.dfr)
    assert len(base) == len(dfr), (len(base), len(dfr))

    rows = []
    n_help = n_hurt = n_same = 0
    n_gold_in_ctx = n_wrong_in_ctx = 0
    for x, y in zip(base, dfr):
        assert x["n"] == y["n"]
        ga, gb = x["ga"], x["gb"]
        mb = x["lg_gold"] - x["lg_wrong"]
        md = y["lg_gold"] - y["lg_wrong"]
        dg = y["lg_gold"] - x["lg_gold"]
        dw = y["lg_wrong"] - x["lg_wrong"]
        n_gold_in_ctx += x["ctx_has_gold"]
        n_wrong_in_ctx += x["ctx_has_wrong"]
        if md > mb + 1e-6: n_help += 1
        elif md < mb - 1e-6: n_hurt += 1
        else: n_same += 1
        rows.append((x, y, mb, md, dg, dw))

    lines = []
    lines.append("# DRAFTA-FCR P0 决策链路语义审计报告\n")
    lines.append("## 1. 张量语义与代码路径核查（源码证据）\n")
    lines.append("| 核查项 | 实际实现 | 判定 |")
    lines.append("|---|---|---|")
    lines.append("| `ctx_ids` 语义 | `compute_slp_logits(..., Tensor ids_c)` 传 `tok_c`，即**上下文输入 token id**，不是最终答案候选 id | **语义错配** |")
    lines.append("| `f_ctx` 公式 | `f_ctx[b,j,k] = qrr[b,j] · W_dfr_o · w_emb[ctx_ids[b,k]]` | 对上下文 token 打分 |")
    lines.append("| kernel 写入位置 | `logits[(b*S_q+j)*V + ctx_ids[b,k]] += 0.5 * w_dfr_ctx_lambda * f_ctx[b,j,k]` | 改的是事实文本 token 的输出 logits |")
    lines.append("| `L_fact` CE target | `in.dfr_fact_slots` = gold fact token 在上下文中的**位置索引**，非答案候选索引 | **语义错配** |")
    lines.append("| `w_dfr_lambda` / `w_dfr_ctx_lambda` | 零初始化门控，非 sigmoid 压制，训练中梯度有限非零 | 通过 |")
    lines.append("| `qrr` 信息 | `qrr = rational(silu(W_q v_t_c) * silu(W_r R))`，`v_t_c` 为答案位置 event readout，**混淆问题与答案 token** | 需分离 |")
    lines.append("| Oracle 注入 | `dfr_oracle_fact_id` 注入 gold fact token；Oracle 下 `qf` 用固定 `<ans>` 查询，避免答案 token 泄漏 | 通过（已修） |")
    lines.append("| scatter-add 重复 ID | `k_dfr_ctx_add_fwd` 循环累加同 id 的所有 k，反向 `k_dfr_ctx_bwd` 逐 k 取 `dout[tok]`，梯度一致 | 通过 |")
    lines.append("| CF 标签方向 | 已修 `p%2` 交替，固定 `row p = pr.a / ans_a`、`row p+P = pr.b / ans_b` | 通过（已修） |")
    lines.append("| chunk 覆盖 | 已按 `ans_pos/S` 分组随机抽样，覆盖 L0/L1/L3/L7 | 通过（已修） |")
    lines.append("| A/B/C/D 选项位置 | CARM 数据答案为自由事实词，无 A/B/C/D 位置偏置；`dual_gate_tensor` 对 MCQ 才触发 | 需单独测 MCQ 位置不变性 |\n")

    lines.append("## 2. 关键发现\n")
    lines.append("方案 §1 的怀疑**成立**：当前 `ctx_ids` 指向上下文事实 token，Kernel 改的是事实文本 token 的输出 logits。"
                 "在 CARM 数据中，事实词（北京/上海、17/29、广州/深圳、天津/重庆）恰好也是答案词，因此增量偶然落在正确 logit 列，"
                 "掩盖了语义错配。一旦答案词不在事实文本里（或事实词与答案词不同形），该机制即失效。\n")
    lines.append(f"- 正确答案词在上下文中出现：{n_gold_in_ctx}/{len(rows)}")
    lines.append(f"- 错误对照词在上下文中出现：{n_wrong_in_ctx}/{len(rows)}")
    lines.append(f"- DFR 提升正确/错误 margin：{n_help}/{len(rows)}；恶化：{n_hurt}/{len(rows)}；无变化：{n_same}/{len(rows)}\n")

    lines.append("## 3. 逐样本诊断（原始 logits / DFR 增量 / 最终 logits / margin）\n")
    lines.append("| 组 | 问题文本 | 正确事实ID | 错误对照ID | 答案位置 | 原始p(正确) | 原始p(错误) | 原始margin | DFR增量(正确) | DFR增量(错误) | 最终margin | 事实在上下文 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def softmax_pair(v, ga, gb):
        mx = max(v)
        z = sum(math.exp(x - mx) for x in v)
        return math.exp(v[ga] - mx) / z, math.exp(v[gb] - mx) / z

    for x, y, mb, md, dg, dw in rows:
        # approximate probabilities from logit margin (only two columns available in dump)
        pg = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, -(x["lg_gold"] - x["lg_wrong"])))))
        lines.append(
            f"| {x['group']} | {x['text']} | {x['ga']} | {x['gb']} | {x['ans_pos']} | "
            f"{pg:.4f} | {1-pg:.4f} | {mb:.3f} | {dg:+.4f} | {dw:+.4f} | {md:.3f} | "
            f"{'Y' if x['ctx_has_gold'] else 'N'} |"
        )
    lines.append("\n## 4. P0 结论与后续\n")
    lines.append("**P0 未通过**：决策链路存在语义错配（ctx_ids 是事实 token 而非答案候选），且 qrr 混淆问题与答案。"
                 "按方案「未通过 P0，不得开始扩大训练」，先修复为答案候选评分再做 P1/P2。\n")
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("wrote", a.out, "rows=", len(rows))


if __name__ == "__main__":
    main()
