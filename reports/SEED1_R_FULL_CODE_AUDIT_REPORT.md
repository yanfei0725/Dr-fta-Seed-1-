# DRAFTA Seed1-R 全仓架构审查报告（E0 阶段）

- 日期：2027-01-02
- 范围：`K:/SXPL4D` 全仓只读审查，对照 `思考了 1m 38s继续审查后，我已经发现一个比“AGE 梯.docx`（Seed1-R 蓝图）与 P3/P4/P5 诊断报告
- 基线权重：`ckpt_step17500.sxw`（ORIG，永久只读），当前准确参数量 **44,796,337**（约 44.8M）
- 约束：本报告阶段**未改动任何模型权重、架构、优化器、训练配置**，未启动训练

---

## 0. 结论摘要

| # | 发现 | 级别 | 源码确认 | 对 P4/P5 的解释力 |
|---|---|---|---|---|
| P0 | AGE Top-A 硬路由无端到端可微通路 | **架构缺陷（最严重）** | `sxpl4d_model.cpp:189-198`、`hip_backend.cpp:745-748`、`graph_kernels.hip:16,976` | 直接解释 AGE 零梯度比例 91.6%、敏感度 0.000014、事实替换 `act_diff=0/128` |
| P1 | AST 连续边可学，但邻居索引选择无任务梯度 | 架构缺陷 | `sxpl4d_model.cpp:205,253` | 解释 AST 敏感度 0.000567，同时说明「AST 全无梯度」的表述不准确 |
| P1 | `stable_mean_sq` 无条件惩罚 `mean(H^2)` | 训练机制 | `model_autograd.hpp:454-477`、`sxpl4d_model.cpp:1112`；默认 `stable=0.1f` | 可能压制长期记忆幅度，需独立消融 |
| P1 | 同 Chunk 状态存在 1-Chunk 读取延迟 | 架构协议（非 bug） | `sxpl4d_model.cpp:1055,1349,1608` | 解释同 Chunk 内事实不能经新流形状态被 SLP 读取；训练/推理一致，非 TF/AR 错位 |
| P2 | T-BPTT 在段边界截断状态链梯度 | 训练机制 | `sxpl4d_model.cpp:1221-1225` | `seg_chunks=4` 时 16 Chunk 被切 4 段；B4 bank-only tape 只补 G3 部分梯度 |
| P2 | LM CE 无事实→答案条件重要性权重 | 训练目标 | `ce_push_node`、`train_step` 统一 CE 归一化 | 解释 P4 答案内容梯度方向相似度 0.011–0.037 |
| P2 | Gate Test 未覆盖 `w_age1/w_age2` | 测试覆盖缺口 | `test_model_gates.cpp:263` | 过去 25/25 通过无法证明 AGE 可学 |
| P2 | TileLang Rational 前向 softplus 溢出风险 | 数值风险 | `hip_backend.cpp:444-453` vs 手写 `q > 20.0f ? q : log1p(exp(q))` | 大正数区间不等价，需 P5-RATIONAL-AUDIT |
| P3 | 公开 README 参数量 44.2M 与实际 44.8M 不一致 | 文档一致性 | 本仓根目录无 `README*`；公开仓库 README 需统一 | 影响模型卡/论文/实验报告口径 |
| P3 | CUDA 后端非完整可用，CPU 后端待独立构建验证 | 工程 | `src/core/backend_factory.cpp` | 后续跨后端验证需单列 |

**总判断**：问题不是「训练配方不对」或「参数量不够」，而是**学习闭环断裂**。AGE 的路由策略从未获得 LM 目标的梯度；AST 的拓扑选择没有选择梯度；答案内容在 CE 中的条件监督占比过低；状态范数正则与 Chunk 延迟共同削弱事实写入/读取。因此「如果最终修复涉及 AGE 可微路由，从头重训应作为正式候选」这一判断成立。

---

## 1. P0：AGE 是无端到端学习通路的硬路由器

### 1.1 前向通路（源码逐行）

`src/propagation/sxpl4d_model.cpp:189-198`：

```cpp
if (m.age_enabled_cfg) {
    Var age1 = ag.silu(ag.linear(ag.reshape(Hv_in, {B * N, Ds}), m.p("w_age1"), m.p("b_age1")));
    Var age_s = ag.linear(age1, m.p("w_age2"), m.p("b_age2")); // [B*N, 1]
    m.b->age_select_active(age_s.t.view({B, N}), A, active_idx_out);
    out.age_score = age_s.t.view({B, N});
}
```

`age_s.t` 是 `ModelAutograd` 的有梯度张量，但传给 `age_select_active` 后**只输出 `int32` 离散索引** `active_idx_out`。`out.age_score` 仅保存供统计/快照，不进入 `loss_total`。下游 `build_inner_chunk(...)` 与 `compute_slp_logits(...)` 只消费 `active_idx_out`。因此从 LM CE 到 `w_age1/w_age2` 不存在任何可微路径。

### 1.2 HIP 实现确认

`backends/hip/hip_backend.cpp:745-748`：

```cpp
void HipBackend::age_select_active(Tensor scores, int A, Tensor out) {
    int B = (int)scores.shape[0], N = (int)scores.shape[1];
    sxpl_launch_age_select_active(P16C(scores), PI(out), B, N, A, st_);
}
```

`kernels/propagation/graph_kernels.hip:16` 的 `k_age_select_active` 仅做 Top-A 离散选择，无对应反向接口；`ModelAutograd` 中无 AGE 选择的可微包装。

### 1.3 与实验证据的一致性

- P4 路径相对敏感度：`age 0.000014`，AGE 零梯度比例 **91.6%**（三 checkpoint 一致）。
- P5 Q1：事实进入后 `H_rel 0.00744–0.00765`、`F_rel 0.0108–0.0119`、`Z_rel 0.0019–0.0021`，但 `act_diff = 0/128`。
- P5 Q4：人工替换 `act_idx` 显著改变输出（ORIG logits L2=86.68、MCQ 96.68、INSTRUCT 201.19），而事实本身无法改变 `act_idx`。

**推论**：路由本身对输出有强因果作用，但它的选择策略不受事实和任务目标驱动。AGE 打分网络实质上是「随机初始化 + 随节点状态被动漂移」的硬选择器。提高 AGE 学习率不能凭空产生不存在的梯度路径。

---

## 2. P1：AST 拓扑选择缺少可微信用分配

`src/propagation/sxpl4d_model.cpp:205` 调用 `ast_select_neighbors(...)` 由 `es_v`/`xq_v` 产生离散 `nbr_idx`；`:253` 再用 `ag.ast_edge_feat_var(pv_in, zv_in, es_v, xq_v, nbr_idx, ...)` 构造连续边特征。

结论须精确区分：
- `w_es`、`w_xq` 参与连续边特征计算，**有梯度**；
- `w_ef1`、`w_ef_rel`、`w_ef_w` 学习已选边的特征与权重，**有梯度**；
- `nbr_idx` 的离散邻居选择决策**没有从下游任务来的选择梯度**，未选中边无法获得「本应被选中」的信用分配。

因此 P4 的 `ast 0.000567` 不能解读为「AST 全部无梯度」，准确表述是「AST 连续边计算可学，拓扑选择不可学」。修复应保留稀疏候选集（局部、语义、跨区域），在候选集内补边选择梯度与反事实边测试，而非建全局 N×N 矩阵。

---

## 3. P1：状态稳定性损失与 Chunk 延迟

### 3.1 `stable_mean_sq` 无条件压缩状态幅度

`include/training/model_autograd.hpp:454-477`：

```cpp
Tensor xv = x.t.view({rows, last_d});
b->mul(xv, xv, sq);
b->sum_cols(sq, rs);
b->sum_cols(rs.view({1, rows}), s2);
b->fill(ms, mean_scale);
b->mul(s2, ms, s2);
// 反向：g = grad_scale * x
```

实际计算 `L_stable = mean(H^2)`（非异常触发、非 NaN 保护），`sxpl4d_model.cpp:1112` 对 `last_bH_outer` 调用；`stage_warmup()` / `stage_joint()` 默认 `stable = 0.1f`。反向梯度 `grad_scale * x` 持续把最终节点状态幅度往 0 拉。这与「H 保存事实并跨 Chunk 传播」的目标冲突，但目前没有证据证明该正则无害或有害，须做 `stable ∈ {0, 0.01, 0.1}` 消融，同时看 CE、事实状态保留、跨 Chunk 检索与状态范数。

### 3.2 同 Chunk 1-Chunk 读取延迟（协议，非实现错位）

训练 `sxpl4d_model.cpp:1055`：

```cpp
InnerOut iout = build_inner_chunk(...);
Var logits_c = compute_slp_logits(*this, outer_ag, Var(H_cur_t, pH_outer), act_prev_t, ev_vt);
```

推理 `sxpl4d_model.cpp:1608`：

```cpp
Var logits = compute_slp_logits(*this, ag, Var(H_io.view({B, N, Ds}), -1), act_idx_io, ev.v_t);
```

两者都使用**更新前**的流形状态与上一 Chunk 的活动节点，配合当前 Chunk 因果 `ev.v_t`。因此当前 Chunk 的新事实可经 Event Encoder 因果扫描直接影响 `v_t`，但不能经新写入的 H 反馈给同 Chunk 后续 Token；需等下一 Chunk 读取。这是训练/推理一致的协议，不是 TF/AR 不一致，但构成短文本条件预测瓶颈。修复方向为 E3 的 Intra-Chunk Causal Memory（严格因果临时 Event Memory，Chunk 结束才统一提交长期状态）。

---

## 4. 训练系统审查

### 4.1 Event Encoder 因果扫描与梯度（本轮补齐）

`src/propagation/sxpl4d_model.cpp:113-141`：`encode_chunk_events` 顺序为 embedding → `dwconv_causal(k=4, dil=1)` → `causal_scan(lam, u)` → `w_m_up` 残差 → `w_ev_fuse` → `run_rat(rat_ev)` → `w_ev_tau / w_ev_str / w_rel_head / w_ev_msg`，输出 `v_t` 与 `ev_msg`。

`kernels/reduction/basic_kernels.hip:405-440`：

```cpp
m = l * m + (1.0f - l) * uv;              // fwd，严格因果（仅依赖 ≤t）
d_u[idx]   = dm_t * (1.0f - l);           // bwd
d_lam[idx] = dm_t * (m_prev - uv);
dm_next    = dm_t * l;
```

- 前向严格因果，无未来 Token 泄漏；
- 反向为递推 `m_t = λ_t m_{t-1} + (1-λ_t) u_t` 的精确反向（累计 `dm_t = d_m[t] + dm_next`），单步 BF16 读写；
- `dwconv_causal` 同样有 fwd/bwd 与参数梯度累加（`autograd.hpp:388-404`）。

**结论**：Event Encoder 的因果扫描与梯度实现正确，不是事实信息丢失的代码 bug；信息从 `v_t` 进入 SLP，但受 3.2 的 Chunk 延迟与 2 的路由断链约束。这与 P5 Q1「事实差异最早在 Event Encoder / H、F、Z 出现」一致。

### 4.2 T-BPTT 段边界截断

`sxpl4d_model.cpp:1221-1225` 在段边界把 `H/P/Z/F/act` 复制到 carry buffer，下一段作为新的输入张量；状态数值连续，普通内层状态图梯度不跨段。`seg_chunks=4` 时 16 Chunk 被切为 4 段；B4 bank-only tape 仅补偿 G3 fast-bank 的部分跨段梯度，不等于完整跨段 BPTT。对应 E5 的 Selective Exact BP：先做精确状态边界与梯度依赖审计，只对高价值状态链保留计算图。

### 4.3 LM CE 无条件重要性权重

`ce_push_node` 与 `train_step` 中全部有效 LM 目标走统一 CE 归一化，没有事实 Token → 答案 Token 条件依赖监督。P4 答案内容类梯度方向相似度 0.011–0.037、事实实体 0.322–0.392 与此吻合。修复应按 E4 引入条件依赖目标与反事实依赖损失 `L_CFD = max(0, m - log P(y_A|x,c_A) + log P(y_A|x,c_B))`，而非简单给答案 Token 乘 5。

### 4.4 BLAPO 参数分组、更新公式、状态恢复（本轮补齐）

`include/optim/blapo.hpp:23-69` 定义 6 个组（0 embedding、1 propagation、2 matrix、3 readout、4 norm_packed、5 ast_head），内核硬约束 `G <= 8`。`src/propagation/sxpl4d_model.cpp:499-560` 把 `w_age1/w_age2/w_es/w_xq/w_ef1/w_curv/...` 全部放入 `gid=1`（propagation），与 FCPE、SXPL、node_id_emb 等共享同一组超参与学习率；`w_rel_head`/`b_rel_head` 在 `gid=5`（ast_head）。

`tools/model_train/model_train.cpp:354-358,394-396,813` 的 `make_lr_vec` 允许 6 组独立 LR，默认全等于 `base_lr`；LR 调度为 warmup(0.1→1.0) + cosine/linear/min_ratio (`681-697`)。`872-880` 执行 `set_lr(lrs) → opt.step() → synchronize() → refresh_bf16_shadows() → synchronize()`，时序正确（先更新 FP32 主权重，再刷新 BF16 shadow）。

`src/optim/blapo.cpp:311-424` 的 CPU 参考实现给出更新公式：分组 `rgroup[g] = sqrt(mean(w^2)+eps_w)`；块级自适应裁剪阈值 `T` 随 `delta_rate` 向 `T_target` 移动，基于 `v_opt/v_raw` 的 EMA 与 `c_g/c_r`；`v_raw` 以 BF16 RNE 量化存储；步进为 `w ← a_g·w − lr·s_mul·clip(g, T)`，含 `alert` 半衰与 `zero_init_abs_step` 分支。设备侧三条路径 `SmallINELowLds / SmallINE / LargeINE` 对应 `blapo_ffi.dll` v25261214。

`export_state()` / `import_state()`（`blapo.cpp:276-309`）导出/导入 `signature`（每参数 `n,k,gid`）、`v_opt`、`T`、`v_raw_bf16`、`d_opt`、`d_raw`、`S_group`、`rcount`、`rgroup`、`applied_steps`；签名不匹配抛异常；`d_d_opt_next_/d_d_raw_next_` 均同步恢复。断点恢复的状态要素完整，未见串组或 shadow 时序错误。

**结论**：BLAPO 本身不是当前主要瓶颈；但它目前把 AGE、AST、FCPE、SXPL 混在同一 `gid=1` 组，无法单独测量/调节 AGE 与 AST 的真实学习率。按蓝图第 6 节，先测量每组梯度范数、更新范数、相对更新比例，再决定是否拆组；**不要直接给 AGE/AST 提 10 倍 LR**。

---

## 5. 工程与数值问题

### 5.1 TileLang Rational 前向 softplus 溢出风险

`backends/hip/hip_backend.cpp:444-453` 默认在 `rational_fwd` 调用 `sxpl_launch_tl_rational_fwd(...)`（提交 `f2100cd` 默认开启）。手写 kernel 使用稳定分段 `q > 20.0f ? q : logf(1.0f + expf(q))`；TileLang 版本使用 `den_floor + logf(1.0f + expf(q))`，大正数区间 `expf(q)` 可能溢出为 inf。此外 `sqrtf` 与 `rsqrtf` 亦有差异。已有提交承认 Rational 前向少量 BF16 元素相差 1 ULP、最大差 0.03125。需 P5-RATIONAL-AUDIT 做极端正负输入、分母下界、FP32/BF16/HIP 对照与多步传播误差回归，并统一输入归一化、分母下界、Chebyshev 系数、累加精度、BF16 转换与反向公式。

### 5.2 README 参数量口径

本仓 `K:/SXPL4D` 根目录当前无 `README*`，本地 `*.md` 搜索 `44.2M` 无命中；公开仓库 README 曾写「当前原型约 44.2M」，应按实际 `44,796,337`（约 44.8M）统一。

### 5.3 后端与构建

AMD HIP 为主开发路径；CUDA 尚不能视为完整可用后端；CPU 后端有代码但未独立验证构建。构建系统依赖 Windows PowerShell 与固定本机路径。

---

## 6. 与 P3/P4/P5 证据链的闭合

1. **P3**：TF/AR 首步 45/45 逐位一致，事实/数学目标 token 概率 0.0000–0.0004，MCQ 字母 0.238/0.287。→ 排除生成反馈路径故障。
2. **P4**：答案内容梯度方向相似度 0.011–0.037；AGE 敏感度 0.000014、零梯度 91.6%；事实替换 `act_diff=0`、`<ans>` logits cos≥0.9988；存在微弱「北京>上海」词汇先验（+1.5–2.2 logit），远不足以在 24,000 词表上推到 top-1。
3. **P5**：事实进入 Event Encoder / H、F、Z，但不进入 AGE/Anchor/活动节点；人工替换 `act_idx` 显著改变输出（L2 86.68–201.19）。
4. **本审查**：给出 1–3 的源码层机制——AGE 硬 Top-A 无反向通路、AST 拓扑无选择梯度、CE 无条件依赖监督、stable 正则压缩 H、1-Chunk 读取延迟、T-BPTT 截断。

证据链闭合，决策树落在「AGE 未利用事实信息」分支；修复优先级按蓝图：E1 DAR → E2 D-AST → E3 GDS/ICM/条件稳定 → E4 CFD → E5 Kernel/BLAPO/Selective BP → E6 整合训练与评测。

---

## 7. 续训 vs 重训结论

- 仅改 Loss 与数据配比：续训可行性高，优先续训。
- 改 AGE 路由公式、AST 拓扑选择：续训可行性中低，必须做续训与从头训练对照。
- 改状态更新公式：续训可行性低至中，重训优先。
- Kernel 优化：续训可行性高，不需要重训。

**因此不能默认「在 ckpt_step17500 上续训就能修好」**。保留三个正式分支：`Seed1-ORIG`（永久只读）、`Seed1-R-Continue`（兼容初始化续训）、`Seed1-R-FromScratch`（完整修复架构从头训练），三者同 Tokenizer、同数据协议、同 Token 预算、同测试集。现阶段不启动任何正式训练。

---

## 8. 已完成与下一步

本阶段（E0）已完成：
- 全仓核心计算链逐行核实（Token → Event Encoder → AGE → AST → FCPE/OASP → Rational SXPL → 状态更新 → SLP → LM CE → Autograd → BLAPO）；
- 补齐 Event Encoder 因果扫描/梯度与 BLAPO 参数分组/更新公式/状态恢复两项审查；
- 与 P4/P5 数据闭合，形成本报告。

下一步（按蓝图顺序，单变量推进）：
1. **P5-RATIONAL-AUDIT**：R0 原始有理函数只读数值与条件敏感度审计；
2. **Task #7**：统一 README 参数量、补 Gate Test 对 `w_age1/w_age2` 的梯度核验、修 TileLang Rational softplus 稳定形式并做数值回归；
3. **E1 DAR**：稀疏前向 + 可微路由信用分配，小规模单变量验证；
4. E1 通过能力/架构/性能验收后，再进 E2–E4 与公平训练对照。
