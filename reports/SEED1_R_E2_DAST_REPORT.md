# DRAFTA Seed1-R E2：D-AST 可微拓扑单变量验证报告

- 日期：2027-01-02
- 基线：`ckpt_step17500.sxw`（ORIG，只读）；E1 DAR 保持默认开启且不变；E2 仅改变 AST 候选边选择的信用分配路径，未改状态更新、Loss 主项、优化器与参数量（44,796,337）
- 开关：`SXPL_DAST=0` 逐位回退 E1（ORIG AST）；默认开启
- 数据：`runs/e2_dast300_0`、`runs/e2_dast300_1`、`scratch_lt/e2_edge_*.json`、`scratch_lt/e2_dast300_*_p5.json`

---

## 0. 结论

**架构验收通过，能力验收未通过（与 E1 相同，需 E4 CFD）。**

- 通过：AST 拓扑打分参数 `w_es/w_xq` 首次获得来自下游 LM 任务的「边选择信用分配」梯度；Gate Test 中 `w_es` 梯度 1.15e-8→4.67e-6（40.5×）、`w_xq` 7.25e-8→4.72e-6（65.1×）、`[GATE-AST]` 1.12e-7→1.13e-5（101×）；前向损失 `L_tot=11.70152, LM=10.27939` 与 `SXPL_DAST=0` 逐位一致；反事实边干预产生可测 logits 变化（L2 1.79 / 0.95）。
- 未通过：300 步小规模训练后事实 A/B 仍不改变 `nbr_idx`（0/4608）或 `w_edge`（L2=0.0000），`act_diff=0/128`，`delta_A=-0.1875` vs `delta_B=-0.2188`（方向仍错误）。通用 LM CE 不足以教会 AST 按事实选择拓扑；必须由 E4 CFD 提供反事实条件监督。
- 副作用（单独汇报）：300 步 LM 8.2296 vs 8.2562（-0.0266），但 top1 0.0430 vs 0.0454（-0.0024），速度 17.37K vs 17.97K tok/s（-3.3%），显存不变（6.68GB）。按「极小正收益默认开启」保留默认开启，并记录上述代价。

---

## 1. 实现：稀疏硬前向 + 候选池可微信用分配

`k_ast_select_neighbors` 的三段选择（G 几何 top-k_g、S 语义 top-k_s、X 跨区 top-k_x）与 `ast_edge_feat_var` 完全不变；`nbr_idx` 与 `w_edge` 前向逐位不变。

新增 `ModelAutograd::ast_dast_soft_agg` 与 HIP `k_ast_dast_soft_agg_fwd/bwd`（CPU 后端同公式实现，CUDA stub 补声明）：

- 对每个活动节点 `i`（`gi = act_idx[b,a]`），在 S 候选池 `cand_s[gi, 0..63]` 与 X 候选池 `cand_x[gi, 0..47]` 上构造软分布：
  `pS = softmax(dot(es_i, es_j)/sqrt(32)/tau)`，`pX = softmax(dot(xq_i, xq_j)/sqrt(64)/tau)`，`tau=4`。
- 软聚合 `m_soft_i = 0.5 * (Σ pS·h_j + Σ pX·h_j)`，以 `m_soft - detach(m_soft)` 零前向残差注入 `A_proj`（`sxpl4d_model.cpp:321`）。
- 反向采用带基线的分数函数梯度：`ds_c = p_c · (dp_c - Σ_k p_k dp_k) / (tau·sqrt(d))`，其中 `dp_c = 0.5·⟨∂L/∂A_proj, h_j⟩`（V(h) 由 softplus 之外的路径单独反传，此处 detached）；以 FP32 原子加累积到 `des32/dxq32`，再经 `cast_f32_to_bf16` 汇入 `es_v/xq_v → w_es/w_xq`。
- 这正是蓝图 §3.2 的「第二种梯度目标：边选择梯度」：被选中与未被选中的 S/X 候选边都获得下游任务信用，而不建立 N×N 全局稠密关系。

诊断扩展（默认路径不变）：`infer_chunk` 新增可选 `nbr_idx_override / w_edge_out / nbr_idx_out` 参数，用于蓝图 §3.3 的反事实边测试；新增只读工具 `tools/pos_audit/e2_ast_stats.cpp`。

---

## 2. 单变量验证结果

### 2.1 梯度闭环与前向一致（Gate Test）

| 项 | `SXPL_DAST=0` | `SXPL_DAST=1` | 倍数 |
|---|---|---|---|
| `L_tot` / `LM` | 11.70152 / 10.27939 | 11.70152 / 10.27939 | 逐位一致 |
| `w_es` grad norm | 1.1528e-08 | 4.6672e-06 | 40.5× |
| `w_xq` grad norm | 7.2544e-08 | 4.7219e-06 | 65.1× |
| `[GATE-AST]` | 1.1165e-07 | 1.1271e-05 | 101× |
| `[GATE-AGE]` | 4.3080e-04 | 4.3080e-04 | 逐位一致 |

### 2.2 300 步 A/B（与 E1 同配置：0.61M token，B=8, a=2, n_chunks=4, seg_chunks=2, lr=0.01）

| 变体 | step300 LM | top1 | tok/s | VRAM | 路由熵 | topA_mass | P5 `alt_act_logits_l2` |
|---|---|---|---|---|---|---|---|
| E2 OFF (`SXPL_DAST=0`) | 8.2562 | 0.0454 | 17.97K | 6.68GB | 6.2341 | 0.2698 | 0.000 |
| **E2 ON（默认）** | **8.2296** | 0.0430 | 17.37K | 6.68GB | 6.1591 | 0.3367 | **20.062** |

### 2.3 反事实边与事实拓扑敏感度（`e2_ast_stats.cpp`，只读，前后全参数位哈希一致）

| checkpoint | `fact_AB_edge_diff` | `fact_AB_wedge_l2` | `delta_A` | `delta_B` | `cf_remove_top_l2` | `cf_inject_alt_l2` |
|---|---|---|---|---|---|---|
| ORIG | 0/4608 | 0.0000 | +1.9961 | +1.9844 | 1.475 | 1.545 |
| E1_ON | 0/4608 | 0.0000 | +0.1875 | -0.1250 | 2.490 | 1.862 |
| E2_OFF | 0/4608 | 0.0000 | -0.2188 | -0.3438 | 2.178 | 2.473 |
| E2_ON | 0/4608 | 0.0000 | -0.1875 | -0.2188 | 1.786 | 0.950 |

反事实边干预（移除最大权重边 / 注入替代边）确实改变答案 logits，说明 AST 拓扑具有因果作用；但事实替换仍未改变 AST 拓扑，且答案概率方向仍错误。

---

## 3. 下一步

1. E2 默认开启（`SXPL_DAST=1`），因 LM 有正收益且建立了 AST 选择梯度闭环；记录 -3.3% 速度与 -0.0024 top1 的代价。
2. 进入 E3（状态记忆 GDS + Chunk 内因果读取 ICM），单变量验证；并与 `stable=0/0.01/0.1` 消融并行评估事实状态保留与跨 Chunk 检索。
3. E4 CFD 加入后复测 E2 的 `fact_AB_edge_diff`、`cf_remove_top` 与事实 A/B 条件预测。
