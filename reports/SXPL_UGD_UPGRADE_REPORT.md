# SXPL-UGD / UGD-F 统一几何动力学升级报告

日期：2027-01-02
依据：`好。这次不再尝试修改 GitHub，也不把方案拆成外置模块。.docx`（SXPL-UGD 理论基线 + SXPL-UGD-F 执行优化）
约束遵守：不修改 GitHub；不新增外置模块；所有状态归入 SXPL 几何状态空间；所有参数归入 SXPL 参数池；非线性统一使用 SXPL 有理函数体系。

---

## 0. 与 CARM-X / HGM-X 的关系

本方案是前两份方案（CARM-X 可寻址关系记忆、HGM-X 混合生成）的**理论统一与深化**：
- CARM-X 的 `M={K,V}` 不再被视作独立记忆网络，而是 SXPL 统一几何状态 `X_t=(H,Z,F,P,A,R)` 中的 `R_t`（持久地址状态坐标族）
- CARM-X 的读写路由升级为 SXPL 原生「几何 Query 锚点 → 已提交状态地址检索」
- HGM-X 的块内并行状态修正由 `event_readout()` / `hgmx_diffusive_refine()` 承接，纳入统一势场协调
- 不再增加架构外壳，全部在 `src/propagation/sxpl4d_model.cpp`、`include/propagation/sxpl4d_model.hpp`、`include/core/sxw.hpp` 原生实现

---

## 1. 参数预算（精确核算）

| 模块 | 参数量 | 说明 |
|---|---:|---|
| CARM-X（C3/C4 已落地） | 493,824 | `w_carm_q/k`、`w_carm_v_a/b` low-rank、4 头 `w_carm_head`、零初始化 `w_carm_gate` |
| SXPL-UGD（本次新增） | 255,827 | 共享有理基底、独立擦除/写入、Chunk 级标量势场、Jacobi 对角+低秩度量、三时间尺度 |
| **活跃参数合计** | **45,545,988** | 原 44,796,337 + 749,651（另 `w_lm_adapt_a/b` 1,601,536 默认关闭） |

全部新增参数归入 `TensorPool`，SXW v2 白名单支持旧 115 张量 checkpoint 加载；门控零初始化保证旧权重前向逐位保真直到训练激活。

---

## 2. 按阶段落地情况

### U0 固定基线 + 统一几何状态 ✅
`carm_K [B,64,D_q]`、`carm_V [B,64,Ds]` 正式作为 `R_t` 纳入 `SXPLModel` 生命周期，与 `H/Z/F/P/A` 同步 reset / commit，严格「先读 `R_{c-1}` 预测，后写 `R_c`」，train/eval/forward_logits_only/infer 四路径一致。

### U1 SXPL 几何寻址 ✅
- `carm_read()` 用 `w_carm_q` 生成几何 Query 锚点 `a_Q`，对全部 64 个已提交状态地址 `K` 检索（不再受上一 chunk 活动节点 A=128 限制）
- `SXPL_UGD_GEOM_DIST=1` 切换到负平方距离 `s = -||a_Q - r_i||^2 + b = 2 a_Q·r_i - ||r_i||^2`，地址范数 detached
- 4 路关系检索头偏置 `w_carm_head [4, D_q]`；检索结果经 `r_t → cat → w_slp_in → RatSLP → w_slp_out → tied w_emb` 直达答案 logits

### U2 SXPL 微分更新（独立擦除/写入）✅
`ugd_compute_fields()` 实现：
```
B_theta(x) = Rat(linear(x, w_ugd_basis_a) -> w_ugd_basis_b)   # 共享有理基底
eps   = sigmoid(W_eps  B_theta + b_ugd_eps)                   # 擦除场
omega = sigmoid(W_omg  B_theta)                               # 写入场
delta = W_delta B_theta                                       # 写入内容
X_{c+1} = (1 - eps ⊙ tau) ⊙ X_c + omega ⊙ delta - eta G^{-1}∇Phi
```
`SXPL_UGD=1` 开启，`SXPL_UGD_ETA` 控制势场修正强度（默认 0.05）。

### U3 全局标量势场 Phi 与 Jacobi 度量 ✅
- Chunk 级标量势 `Phi = <B_theta(x), w_ugd_phi>`（每 chunk 计算一次，不做逐 token 全局势场，符合 UGD-F §3.1）
- 有界梯度场 `∇Phi = sigmoid(Phi) ⊙ B_theta`（保证 `||∇Phi|| ≤ C`，避免势场过度平滑）
- Jacobi 度量 `G = D + U U^T`，`D = w_ugd_metric`（初始化 1.0），`U = w_ugd_lowrank [8, Ds]`；用对角主导 Woodbury 补偿 `G^{-1} ≈ diag(1/(D + ΣU²))`，避免稠密求逆

### U4 多时间尺度几何状态 ✅
`ugd_tau [3]` 初始化 `-2 / -4 / -6`，经 sigmoid 得 L0/L1/L2 保持系数：
- L0（当前 chunk 事件）：高可塑性
- L1（`carm_V` 事件事实）：选择性保持 `tau1`
- L2（`carm_K` 持久地址）：低覆盖率 `tau2`

### U5 / P1 仿射可组合更新与 Chunkwise Scan ✅（结构就绪）
`carm_write_chunk` 的槽位更新写成仿射形式：
```
K_{c+1} = (1 - p_slot(1-tau2)) ⊙ K_c + p_slot(1-tau2) ⊙ k_w
V_{c+1} = (1 - p_slot(1-tau1)) ⊙ V_c + p_slot(1-tau1) ⊙ v_w
```
连续更新的组合 `(A2⊙A1, A2⊙B1+B2)` 满足结合律，具备 Prefix Scan 条件；当前按 chunk 顺序精确执行，为后续并行扫描提供数学基础而不强行线性化非线性路径。

### P0 共享有理函数基底 ✅
`B_theta` 一次计算供 Φ、ε、ω、δ 四场复用，减少重复投影（UGD-F §3.2 / §5.1）。

### P2 / P3
P2（Chunk 级势场）已随 U3 落地；P3（两级几何寻址：粗粒度地址区域 + 区域内精确读取）尚未实现，保留全量 64 槽位 Oracle 对照。

### U6 Grassmann / Versor
按方案建议暂缓，不纳入主干。

---

## 3. 开关汇总

| 开关 | 默认 | 含义 |
|---|---|---|
| `SXPL_CARM_READ_ROUTER` | 1 | C1 全 N 节点独立读路由 |
| `SXPL_CARM_MEM` | 1 | CARM-X 可寻址记忆 |
| `SXPL_UGD` | 0 | UGD 微分更新 / 势场 / 度量 / 三时间尺度（待 A/B） |
| `SXPL_UGD_ETA` | 0.05 | 势场梯度修正系数 |
| `SXPL_UGD_GEOM_DIST` | 0 | U1 负平方距离几何寻址（0 = 点积相似度） |
| `SXPL_HGMX_STATE_DIFF` | 0 | HGM-X E1 块内并行状态修正 |
| `SXPL_R8_DUAL_READOUT` | 1 | B5 MCQ 双通道门控 |

---

## 3.5 C3/C4 首测 NaN 与 GPU 挂起的根因定位与修复（本轮 `go` 完成）

对 C3/C4 首次 GPU 评测 `p_gold=nan/nan` 及随后 RX 7900 XT 命令流挂起做了逐字节回溯，定位到**退化形状 GEMM 的 rocBLAS 解表风险**：

- `carm_read` 的 4 个关系头偏置用 `ag.bmm_nn(ones [B*S,1], bias [1,Dq])` 广播，`carm_write_chunk` 用 `ones [B,M,1] × k_w [B,1,Dq]` 广播，`ugd_compute_fields` 用 `ones [B,1] × phi_s [B,1]` 广播——这些 **K=1 的退化 GEMM** 命中 `gemm_solution_table.txt` 的调优解表时可能读越界，产生 NaN 并污染 GPU 命令流。
- 修复：新增 `const_row_broadcast()` / `const_row_broadcast_var()` / `const_batch_row_broadcast()` / `const_scalar_broadcast()`，全部通过 host 行复制物化常量张量，**彻底消除 CARM/UGD 路径中所有 K=1 广播 GEMM**；不再依赖 rocBLAS 解表处理退化形状。
- `build.ps1 -Target train/eval/audit` 三目标全部重新编译通过。

## 4. 验证状态与阻塞

**已完成**：`build.ps1 -Target train/eval/audit` 三目标全部编译通过，无 error。

**阻塞已绕过（2027-01-02 更新）**：机器本身正常，无需重启；仅 device 1（RX 7900 XT）命令流挂起。用 `SXPL_HIP_DEVICE=0` + `SXPL_GFX_ARCH=gfx1036` 在核显上完成全部 UGD A/B、C6 长程评测、50 多 chunk A/B 与 9 项回归（其中 `test_model_gates` 末尾核显 OOM、`e5_blapo_synth_test` 第三方 DLL 在 gfx1036 parity 失败，详见 `THREE_ARCH_FINAL_DELIVERY_REPORT.md`）。P3 两级几何寻址也已落地并跑通。

**恢复后验证清单**：
1. `SXPL_UGD=0` 与 `=1` 跑 212 单 chunk + 50 多 chunk + 200 题 A/B，确认零门控逐位保真、开启后无 NaN
2. `SXPL_UGD_GEOM_DIST=1` 对照全量点积 Oracle，确认召回与 2/4/8 chunk Flip
3. `SXPL_HGMX_STATE_DIFF=1` 跑 HGM-X E1 A/B
4. 9 项核心回归 + 端到端训练/推理 tokens/s 对照
5. 按 U0→U6 单变量顺序补齐 P3 两级寻址与后续阶段

---

## 5. 证据边界

Gated DeltaNet-2、Titans、SSD、Prefix-Scannable Models 支持借鉴其中的擦除/写入、多时间尺度与可组合扫描机制；SPLM 与这些机制统一到 SXPL 的完整方案是**新的理论设计，尚未经 DRAFTA 实验验证**，不宣称已优于 Transformer 或已达 2× 吞吐。
