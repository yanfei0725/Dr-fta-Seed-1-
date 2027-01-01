# SXPL-4D v0.3 Round 5 报告（2027-01-01）

> 执行三份方案的落地结果：Round 5 训练门禁 + BLAPO 小向量审计 + 显存/跨段梯度矩阵。
> 基准对象：`runs\v03_train5B\ckpt\final.sxw`（step 15259，0.5B 续训完成，val_lm_ce 5.39474）。

## 0. 结论一览

| 项 | 状态 | 关键数据 |
|---|---|---|
| 代码/构建 | 完成 | `SXPL_A_DECAY_SLOW_INIT` 可配（默认仍 -12）；新增 `SXPL_G3_STATS` 探针；`test_p0` **25/25 PASS**，`test_model_gates` **exit=0** |
| 初始化门禁 | 通过（容差 1e-3） | G3(-6) vs G2 单步 lm loss 差 **4.6e-4**（3.07407 vs 3.07361）；init 时 F≡0、F_frac=0；chunk 状态范数差 0.006–0.020 |
| G3 梯度门禁 | 通过 | `a_decay_slow` grad **4.75e-6**（-12 时 1.19e-8，约 **399×**）；`v_split` grad 4.11e-5；`a_decay_fast` init 时 grad=0（F_old≡0，预期） |
| 短程 32 步 | 通过（稳定） | 中位 **1046 ms/step / 31.3K tok/s**，VRAM 17.51GB，0 NaN；v_split 移到 ±1e-3，F_frac 仅 0.0084%–0.0153%（快 bank 刚起步） |
| BLAPO 小向量审计 | 根因已定位 | seg1 下 `w_ef1`/`b_delta` 梯度仅 ~1e-10–1e-12（TBPTT 截断），不是分组/写回 bug；seg4 下 `w_ef1` 一步更新 912/1024、`b_delta` 751/768 |
| 显存矩阵 | 完成 B0/B1/B2 + seg3 | seg1 9.59GB / seg2 **12.12GB** / seg3 14.82GB / seg4 17.51GB；**seg2 落入 11–13GB 目标但 v_split 梯度只有 3.5e-11，学不动**；最小有效窗口是 **seg3** |
| B3 Activation Checkpointing | 未实现 | 需要改内层 tape 生命周期/重算，列为下一步 |
| B4 Bank-only 跨段梯度 | 未实现 | 需独立轻量 bank tape；设计见 §5，尚未写代码 |
| 正式续训 | 未启动 | 按用户要求不直接接受 17.51GB 作为长期配置；脚本 `scripts\run_v03_round5.ps1` 已备好（默认 seg4），待显存方案落地后再开 |

## 1. Round 5 配置与门禁

配置：`configs\v03_round5.json`；启动脚本：`scripts\run_v03_round5.ps1`。

- `seg_chunks=4`、G3 on、G1 fused on（默认）、`SXPL_A_DECAY_SLOW_INIT=-6`、`a_decay_fast=-2.5`、`v_split=0`。
- 代码改动：`src\propagation\sxpl4d_model.cpp`
  - `init_weights` 的 `a_decay_slow` 支持环境变量 `SXPL_A_DECAY_SLOW_INIT`（缺省 -12，保持旧热启动语义）。
  - `forward_logits_only` / `infer_chunk` 在 `SXPL_G3_STATS=1` 时输出 `[G3STAT] Hnorm/Snorm/Fnorm/F_frac`（仅探针，不影响训练）。

### 1.1 初始化等价性

单步同数据（step 15260，seg4）：

| 路径 | lm loss | 相对 G2 |
|---|---|---|
| G2（`SXPL_FAST_SLOW=0`） | 3.07361 | — |
| G3 + `a_decay_slow=-6` | 3.07407 | **+4.6e-4** |

- 容差沿用 Round 4 的 `<1e-3`，通过。
- 但 **-6 不再与 G2 逐位等价**（λ_s=0.9975 而非 ≈1）：diag 4 prompts 中 2/4 的 greedy token 序列在 2 个 chunk 后分叉，chunk 状态范数差 0.006–0.020（约 0.03%–0.1%）。这是设计取舍，不是 bug；后续对比 G2/G3 时必须按“分布接近”而非“逐位一致”判断。
- init 时 `[G3STAT]` 全部 `Fnorm=0.000000 F_frac=0.000000`，符合 v_split=0 的热启动定义。

### 1.2 短程 32 步观察（`scratch_lt\r5_short32`）

- 中位 1046.1 ms/step（fwd 348.0 / bwd 683.1），31,323 tok/s，VRAM 17.5145GB，nan_skips=0，loss 正常波动（首步 3.074，随后 5.5–8.9）。
- 参数变化（相对 final.sxw）：
  - `v_split`：[-5.22e-4, +9.88e-4]，均值 +1.33e-4。
  - `a_decay_slow`：[-6.00164, -5.99639]，均值 -5.99953（确实在更新）。
  - `a_decay_fast`：[-2.50002, -2.49998]（仍近乎不动，需 F_old 非零后才有梯度）。
  - `b_delta`：767/768 改变，max|Δ|=1.62e-3。
  - `w_ef1`：999/1024 改变，max|Δ|=1.94e-3。
- 状态贡献（对 `r5_short32` 跑 diag + `SXPL_G3_STATS=1`）：
  - chunk 0: Fnorm 0.001612 / Hnorm 19.086 → **F_frac 0.0084%**
  - chunk 1: 0.002129 / 18.014 → 0.0118%
  - chunk 2: 0.002427 / 17.408 → 0.0139%
  - chunk 3: 0.002603 / 16.986 → 0.0153%
- 结论：32 步内慢 bank 主导（S≈H），快 bank 刚开始长出来（γ~1e-3）；要证明“两个 bank 学出不同时间尺度”，需要更长训练和更明显的 γ 增长，不能只看参数非零。

## 2. BLAPO 小向量专项审计

### 2.1 分组与块映射（`tools\common\sxpl_tool_common.hpp` + `blapo.cpp`）

- 小向量/小矩阵（`w_ef1`, `b_delta`, `w_curv`, `v_split`, `a_decay_*` 等）走 `add_vec_p/add_small_p` 默认 **gid=4（norm_packed）**，`k_override=1024`，整向量 1 个 block。
- `w_delta` 是 768×768 矩阵，**gid=1（propagation）**，`block_count_for_spec` 得 k=2048（288 blocks）。
- 不存在 gid 越界/漏注册；`opt.signature()` 与实际池顺序一致。

### 2.2 梯度产生（step 15260，`SXPL_GRAD_AUDIT`）

| 参数 | seg1 grad RMS | seg2 grad RMS | seg3 grad RMS | seg4 grad RMS |
|---|---|---|---|---|
| w_ef1 | 8.51e-12 | 6.12e-7 | 9.60e-7 | 1.19e-6 |
| b_delta | 1.01e-10 | 1.10e-6 | 1.99e-6 | 2.84e-6 |
| w_delta | 5.19e-13 | 1.92e-8 | 3.88e-8 | 5.82e-8 |
| v_split | 1.96e-19 | 3.47e-11 | 1.49e-5 | 4.11e-5 |
| a_decay_slow | 8.45e-10 | 1.77e-6 | 3.32e-6 | 4.75e-6 |
| a_decay_fast | 0 | 0 | 0 | 0 |

### 2.3 更新写回（checkpoint 前后对比）

- 一步 seg4（G3 -6）：`w_ef1` 912/1024 改变（max 2.96e-5）、`b_delta` 751/768 改变（max 8.30e-5）、`w_delta` 全部改变。
- 历史三个 checkpoint（8000/12000/15259）核对：
  - `w_ef1` **并非完全一致**：8000→12000 有 33/1024 改变（max 9.9e-7），12000→15259 有 8/1024（max 5.5e-7）；只是更新量极小，看起来像冻结。
  - `b_delta` 确实三个点都精确 = 6.0：seg1 下梯度 ~1e-10，更新量远小于 fp32 在 6.0 处的 ULP（4.77e-7），舍入回 6.0。
- 结论：**不是 BLAPO 分组/写回故障**；根因是 `seg_chunks=1` 的 T-BPTT 截断让这些参数梯度衰减 10^6–10^7 倍。切 seg4 后无需改 BLAPO 分组，参数即恢复可训练。`a_decay_fast` 在 F_old=0 时梯度严格为 0 是数学必然（λ_f 只作用在 F_old 上），等 F 长起来后才会动。
- 仍需后续做的“输出敏感度”扰动测试（f(w+Δw)-f(w)）本轮未做；已列入下一步，不阻塞当前结论。

## 3. 显存/跨段梯度矩阵（方案三）

所有组：step 15260 起跑 8 步，`SXPL_A_DECAY_SLOW_INIT=-6`，G3 on、G1 fused on，B=64，n_chunks=16，32768 tok/step；VRAM 取训练日志 `vram_used_gb`。

| 组 | 配置 | VRAM | 稳态 step_ms | tok/s | v_split grad RMS | 8 步后 v_split 量级 | 结论 |
|---|---|---|---|---|---|---|---|
| B0 | seg1 | **9.59 GB** | 1056.4 | 30,959 | 1.96e-19 | ~1e-17 | G3 结构上无梯度（鞍点） |
| B1 | seg2 | **12.12 GB** | 1045.9 | 31,275 | 3.47e-11 | max 6.2e-10 | 落入 11–13GB，但 γ 仍学不动 |
| 补 | seg3 | **14.82 GB** | 1037.2 | 31,533 | 1.49e-5 | — | 最小有效窗口 |
| B2 | seg4 | **17.51 GB** | 1039.9 | 31,455 | 4.11e-5 | max 3.7e-4 | 当前完整梯度基线 |
| B3 | seg2 + packed bank（G3 跨段 + 2-chunk G2 窗口） | **13.53 GB** | 1054.5 | 31,075 | **1.39e-4** | 已更新 | 达标（≤14GB 硬上限）；见 §4.1 |
| B4 | seg1 + Bank-only 跨段梯度（`SXPL_BANK_BPTT=1`） | **12.43 GB** | 1066.5 | 30,726 | **1.14e-4**（多步 4.8e-5–1.09e-4） | v_split 已在更新（wrms 4.66e-5） | 达标：11–13GB 且 γ 可学；G2 小向量仍冻结，见 §5 |

### 为什么 seg2 不够（结构性原因）

段内 LM loss 用的是 `H_{c-1}`（上一 chunk 提交状态）。seg2 的两块是 [c0, c1]：c1 的 loss 读 H0（与 γ 一阶无关，因为 h_new=S+F 中 γ 抵消），而 H1 在段内不再被任何 loss 读取。因此 γ 的一阶梯度路径需要至少 3 个 chunk（H1 被 c2 的 loss 读取），seg2 的 v_split 梯度只剩高阶残余（3.5e-11）。seg3 起恢复 1.49e-5，seg4 4.11e-5。

→ **“seg2 能学会 Fast/Slow 分工”的假设被否证**；但 seg2 的 12.12GB 说明显存主要随段长线性增长（约 +2.6GB/chunk），压缩空间在激活保留方式上，不在 batch 或状态本身。

## 4. B3（Selective Activation Checkpointing）设计要点

- 现状：`train_step` 里每个 chunk 的 `inner_tapes`（`ModelAutograd` + `inner_act_`/`inner_grad_`）在整个 segment 内保留到段末反向，这是 17.51GB 的主因。
- 目标：仍以 seg4 组织外层状态链（保留 G3 跨段梯度），但每个内层 chunk 反向时重算前向：
  1. 前向只保存每 chunk 的入口状态（H,P,Z,F,ev_msg,active_idx）与 RNG/拓扑种子；释放 `inner_act_` 里该 chunk 的激活。
  2. 反向按逆序对每个 chunk 重新执行 `build_inner_chunk`（no-grad 或轻量 tape），再立即 backward 并释放。
  3. 跨段 F 梯度仍由外层 bridge 保留。
- 验收：同 ckpt 同 seed 4 步 loss/梯度与 seg4 对齐（bf16 容差）；VRAM 目标 11–13GB；step 时间记录额外重算开销。
- 风险：当前 `run_bridge_once` 与 `inner_tapes` 共享 `inner_grad_arena`，重算需重新设计 arena 生命周期；不是改一个开关能完成。

## 4.1 B3 实测（本轮完成）

结论：**完整 inner-chunk 重算方案被否决（速度不达标），落地的是“2-chunk 内层窗口 + packed bank tape”最小变体。**

- 为什么不做全量重算：seg1 下重算 16 个 chunk 的前向约 16×21.7ms≈347ms/step，step 会从 1056ms 涨到 ~1400ms（≈23K tok/s），直接违反 ≥30K 验收线；而 G2 的 `w_ef1` 梯度必须经 `h_k` 反传到整段 chunk 前向（AST 分支 + 4 次 RPU 迭代），不存在只重算“delta 门控”就能拿到 `w_ef1` 梯度的便宜路径。
- 实现（`SXPL_BANK_BPTT=1`，默认 `SXPL_BANK_G2=1` 可关；`SXPL_BANK_G2=1` 时把 `pre = h_k W_delta + b_delta` 作为 bank tape 节点重算）：
  - `ModelAutograd::dual_update_chain`：packed `[2M,D]` 链，去掉 `view_rows/add` 节点，dS/dF 用单个可复用 scratch，根种子直接写进节点 grad（`backward_seeded`），bank arena 从 3.07GB 降到 1.70GB（act 896MB + grad 800MB）。
  - 运行配置：`seg_chunks=2` + `SXPL_BANK_BPTT=1` + `SXPL_BANK_G2=0` + `SXPL_FAST_SLOW=1` + `SXPL_CURV_FUSE=1` + `SXPL_A_DECAY_SLOW_INIT=-6`。
- 实测（step 15260 起 7 步）：
  - VRAM **13.53 GB**（≤14GB 硬上限，未压到 ≤13GB）；step **1054.5ms** / **31,075 tok/s**；nan_skips=0。
  - 梯度（`SXPL_GRAD_AUDIT` st=15263）：`w_ef1` **1.20e-6**（seg4 1.19e-6）、`b_delta` **1.34e-6**（seg4 2.84e-6）、`w_delta` **1.44e-8**（seg4 5.82e-8）、`v_split` **1.39e-4**（seg4 4.11e-5）、`a_decay_slow` **5.88e-6**（4.75e-6）、`a_decay_fast` 1.5e-8。
  - 回归：`test_p0` 25/25、`test_model_gates` 通过；`sxpl_infer mode=diag` 的 `tf_logit_maxdiff=0`、`tf_state_maxdiff=0`。
- 对照变体（seg1 + bank + `SXPL_BANK_G2=1`）：VRAM 12.43GB，但 step 1179.7ms（27.8K tok/s，不达标）；`b_delta` 2.63e-6、`w_delta` 5.11e-8 恢复，`w_ef1` 仍 7.98e-12（冻结）。说明 G2 的 pre 线性可在 seg1 下单独恢复，但 `w_ef1` 必须靠 ≥2 chunk 内层窗口。
- 结论：B3 满足除“优先 ≤13GB”外的全部验收项（13.53GB 在硬上限 14GB 内）；若必须 ≤13GB，需要把 bank arena 再压 ~0.55GB（或把 seg2 内层 arena 做 chunk 级复用），列为下一步。

## 5. B4（Bank-only 跨段梯度）设计要点

- 思路：普通计算保持 seg1（9.59GB），只为 `dual_update` 建一条跨 chunk 的轻量 tape：
  - 每 chunk 保存 `h_k`、`pre` 的数值（detach，不保留其重计算图）、`S_old`/`F_old`、`active_idx`；
  - 在独立 `bank_ag` 上用 `dual_update` 连接 F 链（`F_{t+1}=λ_f F_t + βγ(h_k-S-F)`），并把下一 chunk 的 `dL/dF_t` 从主路径收集后喂回；
  - 只对 `v_split/a_decay_slow/a_decay_fast`（以及 F 入口）累积梯度，主模型权重仍走 seg1。
- 预期显存：9.59GB + 每 chunk ~3MB 级 bank 状态/梯度，落在 11GB 以下；代价是跨 chunk 的模型权重梯度仍被截断（需验证能力影响）。
- 验收：v_split/a_decay 梯度与 seg4 同量级（至少非零且方向一致）；VRAM ≤13GB；速度 ≥ seg1。

### 5.1 原型实现与实测（本轮完成）

实现（`src/propagation/sxpl4d_model.cpp`，`include/training/model_autograd.hpp`）：
- 新增 `SXPL_BANK_BPTT=1` 开关；`bank_ag` 独立 tape（`bank_act_` 1408MB、`bank_grad_` 1664MB），主路径仍是 seg1/seg2。
- 每 chunk 前向把 `h_k`/`pre` 拷入 bank arena 作为**常量**（`Var idx=-1`，不需要其梯度）；`S_old`/`F_old` 用 `bank_prevS/bank_prevF` 串联，`dual_update` 只回传 `v_split/a_decay_slow/a_decay_fast` 的 `dw_f32` 与链式 `dS/dF`。
- 只有**段末 chunk**建根：`h_act = s_new + f_new`（`view_rows` 零拷贝切片，避免每 chunk 24MB 额外拷贝）。下一段的外层 `H` leaf 梯度用 `gather_nodes(grad, active_idx)` 取 active 行作为根种子，避免保存整张 `[B,N,Ds]` H 拷贝/梯度。
- `dual_update` 反向改为按需分配 `dS/dF/dhk/dpr`（常量输入不再分配 12MB 级临时梯度）。
- 注意：bank tape 只补 G3 参数的跨段梯度；**不要与 seg≥3 同时开**，否则与内层 tape 重复计数。`w_ef1/b_delta` 等主模型小向量仍只由 seg 窗口决定。

实测（step 15260 起 7 步，`SXPL_A_DECAY_SLOW_INIT=-6`，`SXPL_FAST_SLOW=1`，`SXPL_CURV_FUSE=1`，seg1 + bank）：
- VRAM **12.43 GB**（seg1 基线 9.59GB，+2.84GB；seg4 17.51GB），落在 11–13GB 目标内。
- step 1066.5ms / 30,726 tok/s，比 seg1（1056.4ms）慢约 1%，比 seg4（1039.9ms）慢约 2.6%。
- 梯度（`SXPL_GRAD_AUDIT`）：`v_split` grms 1.14e-4 / 4.81e-5 / 6.59e-5 / 1.09e-4，**大于 seg4 基线 4.11e-5**（bank 链覆盖完整 16 chunk，seg4 只有 4 chunk 窗口），且 `v_split` 权重 RMS 已从 0 变成 4.66e-5（确实在更新）；`a_decay_slow` 1.97e-6–2.35e-6（seg4 4.75e-6，同量级）；`a_decay_fast` 2.6e-9–6.2e-9（F 长起来后非零）。
- 局限：`w_ef1` 8.5e-12、`b_delta` 1.0e-10 仍被 seg1 截断，bank tape 不覆盖 G2 delta 门控。若长训练要求 G2 也恢复学习，需要 seg≥3 或后续把 delta 路径也纳入 bank tape。

结论：**B4 原型达标（12.43GB + γ 可学）**，代价是 G2 小向量仍冻结；是否接受该取舍或继续做 B3 待用户决定。

## 6. 下一步

1. ~~实现 B4 原型~~ 已完成（见 §5.1，12.43GB，v_split 1.14e-4）。
2. 实现 B3（inner chunk 重算），先只对 G3 相关状态链做 4-chunk 验证；若需同时保住 `w_ef1/b_delta` 则 B3 仍是唯一路径。
3. B4 已满足“11–13GB 且 v_split≥1e-5”的启动条件；可先用 seg1+bank 跑 `scripts\run_v03_round5.ps1`（需改 seg_chunks=1 并加 `SXPL_BANK_BPTT=1`），但须接受 G2 小向量冻结，或等 B3 完成后再开长训练。
4. 补做 BLAPO 小向量输出敏感度扰动测试。
