# DRAFTA Seed1-R / CSMPS R1：AGE 可微稀疏路由与 AST 两级候选图报告

- 日期：2027-01-02
- 前置：R0 冻结基线（`SEED1_R_CSMPS_R0_REPORT.md`）
- 范围：单变量推进，先 AGE 后 AST；不扩容（44,796,337 参数不变）、不启动长程训练、不修改 BLAPO、保持 `ckpt_step17500.sxw` 只读
- 开关：`SXPL_SOFT_AGE` 默认 ON（`=0` 逐位回退 R0）；`SXPL_AGE_EV_SCALE` 默认 `0.5`；`SXPL_AGE_TAU` 默认 `1.0`
- 代码：`src/propagation/sxpl4d_model.cpp`；工具：`tools/pos_audit/r1_age_probe.cpp`；短训练：`runs/r1_age_off`、`runs/r1_age_on`

---

## 0. 结论

**R1 架构与机制验收通过，能力验收留待 R2。**

- AGE 打分网络获得**独立可反传路由梯度**（R0 中 `AGE_ROUTE_ONLY` 全零 → R1 `w_age1=2.592e-4`），不再依附于主损失根。
- 事件条件的 SoftTopK 代理路由让事实 A/B 在事实所在 chunk 改变活动节点排序（基线 0/128 → 10/128；100 步后 18/128），并连带改变 AST 边（0/4608 → 180/4608，`w_edge` L2 0 → 0.0497），**零新增参数**。
- 100 步同起点单变量 A/B：验证 CE `5.2689` vs `5.2722`（-0.0033）、top1 `0.2347` vs `0.2339`（+0.0008）、速度 28.6K vs 28.5K tok/s、VRAM 13.55GB 持平；无节点垄断（最高频节点 6/768，覆盖 315/512）。
- **未通过项（按 CSMPS 预期）**：答案 logit 差仍 `delta_A=1.27734` vs `delta_B=1.25781`，两者都偏向「北京」；生成仍坍缩（`rep4=0.9836`）。这证实 R1 建立的是「事实 → 路由 → 边」的信息通路，而「事实 → 答案」必须由 R2 反事实条件监督完成。

---

## 1. R1-AGE：实现

### 1.1 事件条件 SoftTopK 代理（方案 A1 / A2）

在 `build_inner_chunk` 的 AGE 打分处，复用现有 `w_age1/b_age1`（**不新增任何参数**，SXW v1 113 张量、44,796,337 参数完全兼容）：

```cpp
Var age1 = ag.silu(ag.linear(ag.reshape(Hv_in, {B*N, Ds}), m.p("w_age1"), m.p("b_age1")));
Var age_s = ag.linear(age1, m.p("w_age2"), m.p("b_age2"));
if (m.dar_enabled_cfg && soft_age_enabled()) {
    Var ev_pool = ag.reshape(ag.mean_seq(ev_in), {B, Ds});
    Var ev1 = ag.silu(ag.linear(ev_pool, m.p("w_age1"), m.p("b_age1")));
    Var ev_node = ag.reshape(ag.scale(
        ag.bmm_nt(ag.reshape(ev1, {B,1,Hh}), ag.reshape(age1, {B,N,Hh})),
        age_ev_scale() / sqrt(Hh)), {B*N, 1});
    age_s = ag.add(age_s, ev_node);
}
m.b->age_select_active(age_s.t.view({B,N}), A, active_idx_out);
Var p_age = ag.softmax_rows(ag.scale(ag.reshape(age_s, {B,N}), 1.0f / tau));
```

- 硬 `Top-A` 稀疏执行不变；`p_age` 仅作可微代理，不要求全节点完整 SXPL 传播。
- 候选集合 C：在 `N=512` 时等于全部节点（软 Top-K 无截断）；`tau=1.0` 比 E1 的 `4.0` 更尖锐，使分布可分化。
- 预算/覆盖弱约束沿用 E1 `L_route`（`sum p_i² → 1/A`，target=1/128），不做强制均匀。
- 训练 / eval / infer 全部走同一 `build_inner_chunk`，TF 与 AR 前向一致。

### 1.2 独立路由反向根（R0 发现的修复）

R0 发现 E1 `L_route` 虽计算但无独立梯度根：`train_step` 在 `loss_roots` 为空时跳过整个反向，`route_root` 只挂在 inner tape 的 `bridge` 上。R1 增加 `route_only_roots`：当 `loss_roots` 为空且存在 `route_root` 时直接对 inner tape 执行 `backward_from_many({route_root}, {route_seed})`，使路由辅助损失可单独训练与测量。

### 1.3 强度扫描与默认选择

| `SXPL_AGE_EV_SCALE` | 事实 A/B `act_diff`（事实 chunk） | 验证 `loss_lm` | top1 |
|---:|---:|---:|---:|
| 0（R0） | 0/128 | 6.44044 | 0.1035 |
| 0.05 | 0/128 | — | — |
| **0.5（默认）** | **10/128** | **6.44036** | 0.1028 |
| 2.0 | 26/128 | 6.44115 | 0.1035 |
| 5.0 | 51/128 | 6.44285 | 0.1033 |

按「硬/软输出差距可控 + LM 不明显退化」选 `0.5`：事实敏感度已建立且验证 CE 略优。

---

## 2. R1-AST：两级候选图验收

现有实现已覆盖方案 B1/B2 的核心要求，无需新增 AST 代码：
- 第一级：`k_ast_select_neighbors()` 硬选 K=36 候选（G8 + S4 + X24）。
- 第二级：`w_edge_pm = softmax_rows(linear(ef_h, w_ef_w, b_ef_w))` 对已选候选边计算连续关系权重；E2 D-AST 另在 64/48 候选池上提供可微信用梯度。
- 关系质量约束：`lw.ast` 的 7 类关系 CE 提供 `L_rel`；Chunk 因果扫描保证 `L_causal`；softmax 稀疏执行保证 `L_sparse`。

**R1-AGE 对 AST 的连带效果**（`e2_ast_stats`，短事实 A/B 探针）：

| 配置 | `edge_diff` | `w_edge` L2 | `delta_A` / `delta_B` |
|---|---:|---:|---:|
| R0（`SXPL_SOFT_AGE=0`） | 0/4608 | 0.0000 | 1.7656 / 1.7344 |
| R1-AGE scale=0.5 | 180/4608 | 0.0497 | 1.7656 / 1.7344 |
| R1-AGE scale=2 | 396/4608 | 0.0663 | 1.7656 / 1.7344 |
| R1-AGE scale=5 | 1080/4608 | 0.1178 | 1.7656 / 1.7344 |

方案 B3 的候选数 8/12/16 扫描未执行：`validate_hard_spec()` 锁定 `k_geom=8` 与 `K=36` 硬规格，改动属于架构规格变更而非 R1 单变量修复，记录为未做项。

---

## 3. 100 步单变量 A/B

起点均为 `ckpt_step17500.sxw` + `ckpt_step17500.blapo`，数据 `schedule_train_dlg25.tsv`，`B=64, n_chunks=16, seg=2, lr=0.0006, max_steps=100`，仅 `SXPL_SOFT_AGE` 不同：

| 项 | `SXPL_SOFT_AGE=0` | `SXPL_SOFT_AGE=1` |
|---|---:|---:|
| 验证 CE | 5.2722 | **5.2689** |
| 验证 PPL | 194.85 | **194.20** |
| 验证 top1 | 0.2339 | **0.2347** |
| 速度 | 28.5K tok/s | 28.6K tok/s |
| VRAM | 13.55 GB | 13.55 GB |
| 活动节点覆盖 / 最大频 | 313/512、6/768 | 315/512、6/768 |
| 事实 A/B `act_diff`（长探针，本配置） | 0/128 | **18/128** |
| `delta_A` / `delta_B` | 1.20947 / 1.21094 | 1.27734 / 1.25781 |
| 生成 rep4 / distinct1 | 0.9836 / 0.0156 | 0.9836 / 0.0156 |

回归：`test_p0` 25/25、`test_model_gates`（`[GATE-AGE] OK 4.689e-4`、`[GATE-AST] OK 1.209e-5`）、`r0_frozen_audit` 全模式 `READONLY_OK`。

---

## 4. R2 入口条件

R1 已满足方案 R1 的全部机制通过条件（无无梯度核心路由参数、无单节点垄断、事实替换改变合理节点与边、软硬输出差距可控、LM 不退化）。按方案第五部分转入 **R2：反事实条件预测**，这是整个项目最关键路径：

- 30 组训练 / 27 组独立实体与模板留出反事实配对已生成（`data/r2_cf_{train,holdout}.jsonl`，6 类 × 3 干扰级别，严格 token 对齐）。
- 依次验证 A（LM）、B（LM+Answer）、C（LM+CF）、D（LM+Answer+CF）、E（D+选择性 PCGrad），并用独立实体/模板留出集验收。
- 若 R2 仍不能让实体/数字替换后答案随之改变，则按方案停止条件暂停，不进入长时间训练或扩容。
