# DRAFTA Seed1-R E1：DAR 可微活动路由单变量验证报告

- 日期：2027-01-02
- 基线：`ckpt_step17500.sxw`（ORIG，只读）；E1 仅在 AGE 路由信用分配路径上做单变量改动，未改 AST、状态更新、Loss 主项、优化器与参数量（44,796,337）
- 开关：`SXPL_DAR=0` 关闭（逐位回退 ORIG）；默认开启；路由辅助权重 `SXPL_DAR_ROUTE_W`（默认 0.2）
- 数据：`scratch_lt/e1_*`、`scratch_lt/route_*.json`、`runs/e1_*`

---

## 0. 结论

**架构验收通过，能力验收未通过。**

- 通过：AGE 打分网络 (`w_age1/w_age2`) 首次获得来自 LM 目标与路由效用的真实端到端梯度；`test_model_gates` 的 `[GATE-AGE]` 从 `MISSING (0)` 变为 `OK (1.72e-3)`；前向硬 Top-A 与推理路径逐位不变；P0 25/25、模型 Gate Test 通过，VRAM 不变。
- 未通过：300 步小规模通用数据训练后，事实 A/B 替换仍不改变 `act_idx`（`act_diff=0/128`），TF 条件预测未出现可重复因果改善。E1 单独无法从通用 LM CE 中学会「事实驱动路由」；按蓝图需与 E4 CFD（反事实条件监督）配合复测。

---

## 1. 实现：稀疏前向 + 两条可微信用分配通路

### 1.1 前向不变

`src/propagation/sxpl4d_model.cpp:196-201` 仍调用 `m.b->age_select_active(age_s.t.view({B,N}), A, active_idx_out)`， hard Top-A 选择、AST 邻居表、状态更新和推理完全不变。DAR 只在 `ag.enabled == true`（训练）时注入辅助梯度路径；推理零开销。

### 1.2 通路 A：Dense Backpropagation 直通残差（LM 任务梯度）

`compute_slp_logits`（`sxpl4d_model.cpp:376-390`）：

```cpp
Var a1 = ag.silu(ag.linear(ag.reshape(H_prev_outer, {B * N, Ds}), m.p("w_age1"), m.p("b_age1")));
Var as = ag.linear(a1, m.p("w_age2"), m.p("b_age2"));
Var pc = ag.reshape(ag.softmax_rows(ag.scale(ag.reshape(as, {B, N}), 0.25f)), {B, 1, N}); // tau=4
Var hd = ag.bmm_nn(pc, ag.reshape(H_prev_outer, {B, N, Ds}));
Var hd_rep = ag.bmm_nn(ag.constant(ones_t), hd);
h_prev_act = ag.add(h_prev_act, ag.sub(hd_rep, ag.constant(hd_rep.t))); // forward +0, backward dense
```

前向严格等于原 `h_prev_act`（BF16 `x - x = 0` 精确）；反向把 LM CE 对 SLP 节点读出的梯度经稠密 `softmax(AGE)` 分配到全部 N=512 节点，再回到 `w_age1/w_age2`。这是 ReMoE / Dense Backprop 思想在 DRAFTA 节点路由上的迁移，不把全部节点做密集计算。

### 1.3 通路 B：路由效用/覆盖/预算辅助损失

`build_inner_chunk` 新增 `p = softmax(age_s / tau)`（`tau=4`）；用已受 LM 梯度训练的 `w_slp_k` 计算 detached 任务效用 `util = N * softmax(mean_seq(q·k / sqrt(D_q)))`，再调用 `ModelAutograd::dar_route_loss`：

`L_route = -lam_util·mean(p·util) + lam_cov·mean(p²) + lam_budget·mean_b((∑p² - 1/A)²)`

其中 `1/A = 1/128` 对应固定活动节点预算；`∑p²` 是参与度的 L2 代理，避免强迫所有节点均匀激活。HIP/CPU 后端新增 `k_dar_route_loss` 与 `CpuBackend::dar_route_loss`，CUDA stub 同步补声明。`L_route` 通过 `BridgeCtl::rRoute` 汇入内层 tape 反向，seed 为 `route_w`。

---

## 2. 单变量验证结果

### 2.1 梯度闭环（Gate Test）

| 开关 | `w_age1` grad norm | `w_age2` grad norm | `[GATE-AGE]` |
|---|---|---|---|
| `SXPL_DAR=0` | 0 | 0 | MISSING |
| `SXPL_DAR=1` | 非零 | 非零 | **OK, norm=1.72e-3** |

LM 损失 `10.27939` 与 ORIG 逐项不变；P0 25/25；`test_model_gates` 全流程通过。

### 2.2 300 步 A/B（0.61M token，B=8, a=2, n_chunks=4, seg_chunks=2, lr=0.01）

| 变体 | step300 LM | top1 | tok/s | VRAM | 路由熵（max 6.2383） | topA_mass | P5 `alt_act_logits_l2` |
|---|---|---|---|---|---|---|---|
| ORIG (`SXPL_DAR=0`) | 7.8531 | 0.0464 | 19.0K | 6.68GB | 6.2383 (初始) | 0.2532 | 86.68 (初始权重) / 120.4 (300步) |
| E1 仅辅助损失 (route_w=1.0) | 8.0514 | 0.0454 | 18.9K | 6.68GB | — | — | — |
| E1 无覆盖约束 (ST, cov=0.002) | 7.8430 | 0.0503 | 17.9K | 6.68GB | **0.0158（坍缩）** | 1.0000 | 352.2 |
| E1 强覆盖约束 (cov=0.5) | 7.9337 | 0.0483 | 17.9K | 6.68GB | 6.1894 | 0.3188 | 0.269（路由失效） |
| **E1 预算修正（默认）** | **7.9891** | **0.0508** | **18.4K** | **6.68GB** | **6.2275** | **0.2776** | **31.541** |

关键发现：
1. 无覆盖约束时路由器塌缩为单点（熵 0.0158，1/512 节点），违背动态计算与覆盖要求；
2. 强 `mean(p²)` 覆盖惩罚会把路由压成近均匀（熵 6.189，topA_mass 0.319），路由干预几乎不再影响输出（L2=0.269）；
3. 修正预算梯度（`∑p²` 目标 `1/A` 而非 `mean(p²)`，见 `k_dar_route_loss`）后避免坍缩，路由干预保留因果影响（L2=31.5），top1 略升（0.0508 vs 0.0464），速度 -3.2%，显存不变。

### 2.3 能力验收（未通过）

所有 E1 变体在 P5 事实 A/B 探针上 `act_diff = 0/128`（事实不改变活动节点），且 300 步后事实对比 `delta_A` 普遍从 ORIG 的 +2.906 退化到 0.1–1.0。说明：通用 LM CE 与基于 `w_slp_k` 的效用代理不足以教会 AGE 根据事实差异选择节点；这一步必须由 E4 CFD 的反事实条件监督提供明确信号。

---

## 3. 下一步

1. 保持 E1 默认开启（`SXPL_DAR=1`），因为它建立了 AGE 的真实梯度闭环，不破坏前向与推理、无显存代价、速度损失约 3%。
2. 进入 E2（AST 可微拓扑）与 E3（状态记忆/Chunk 内因果读取），各自单变量验收。
3. 在 E4 CFD 加入后，复测 E1 能力验收项：TF 条件替换是否改变目标概率、事实 A/B 是否改变 `act_idx`、路由干预是否产生可重复因果改善。若仍失败，则按蓝图第 11 节以 `Seed1-R-FromScratch` 为正式候选。
