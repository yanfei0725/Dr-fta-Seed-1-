# SXPL-4D FFE 架构迁移 · Stage A 执行报告（2027-01-01）

> 依据文档《我认为，这个问题应该从 SXPL-4D 的计算架构本身重新设计》（FFE：Fused Field Execution）。
> 文档要求：先澄清两个测量问题 → 阶段 A（张量化 + RPU 融合）→ 阶段 B（AST-FP）→ 阶段 C（Parallel State Scan）；
> 全程可热启动（权重/BLAPO 状态不丢）、不改模型参数量（44.8M）、不改数学对象。

## 0. 结论一览

| 项 | 状态 | 关键数据 |
|---|---|---|
| 测量 Q1：122 节点是否=122 次独立 GPU launch | **已实测（新增 launch 计数器）** | 每步 **9819** 次 dispatch（6859 kernel launcher + 2960 GEMM）；每 chunk 614 次 dispatch，对 122 个 tape 节点 → **1 个节点 ≈ 5 次真实 dispatch** |
| 测量 Q2：算力/带宽/空闲 拆分 | **已实测** | GPU compute engine 忙占比 **110–125%**（8 次 0.9s 采样，WDDM 计数器 >100%=引擎无空洞）→ **不是 host 发射空洞**；带宽估算 ≈33GB/step ≈40ms（≈3%）；算力核算 **≈34 TFLOP/step → 26 TFLOPS** = 实测 rocBLAS 峰值 83.2 的 **31%** |
| ③ HIP Graph | **仍不做**（新数据支持） | 引擎已经 100% 忙；2000 次 launch 的全图化收益社区实测 1.12×→≤1%；本轮 dispatch 计数还证明 launch 不是长尾成因 |
| Stage A-1：RPU 融合 `gate_residual` | **已实现并上线**（HIP kernel，env `SXPL_FFE_RPU=0` 可关） | 单开该组融合：kernel dispatch **6859 → 6107（-752/步，-11.0%）**；P0 对拍通过 |
| Stage A-2：G2 Delta 融合 `delta_lerp` | **已实现并上线**（env `SXPL_FFE_DELTA=0` 可关） | 含在上面 752 内；P0 对拍通过 |
| Stage A-3：Event Encoder 跨 chunk 批量 | **已实现并实测**（env `SXPL_FFE_BATCH_EV=0` 可关） | 16 chunk 串行 → 1 次 `M=n_chunks*B=1024 行 × S=32`（32,768 位置）大 GEMM；**整体 dispatch 6107+752 → 5300 kernel + 2555 GEMM（-20.0%）**；编码器私有 arena 峰值 548.6MB |
| Stage A 合计 | **上线** | 每步 dispatch **9819 → 7855（-20.0%）**；kernel 6859→5300；GEMM 2960→2555 |
| 数值/热启动 | **验证通过** | P0 **22/22**；diag 开/关生成 token 完全一致、logit 最大差 0.031（bf16 级）、状态范数相对差 ≈1e-4；4 步训练 loss 对齐到 ≤5e-4 |
| 干净 A/B 计时 | **已完成（空卡 31 步中位）** | 旧 exe **1255.6 ms**（26057 tok/s）→ 新 exe FFE 全开 **1222.0 ms**（**26770 tok/s，+3.5%**）；fwd 356.3→338.9，bwd 886.8→870.9，"other" 9.9→9.9 不变 |
| 续跑 | **已从 ckpt_step8000 用新构建续跑**（PID 21440，17:27 起） | 实测稳态 1230–1237 ms / 26.7K tok/s（旧构建 1255–1268 ms / 25.9–26.0K）；lr 0.00171 与连续调度一致，0 progress 丢失 |
| Stage B AST-FP / Stage C 并行扫描 | 设计已给（§4），未实现 | 需先做 A 的干净 A/B 与 rocBLAS override 线索验证 |

## 1. 两个测量问题的实测答案（文档要求先澄清）

### 1.1 新增的测量设施
- `kernels/kutil.h`：`SXPL_LAUNCH_TICK()`，4 个 `.hip` 文件共 **66 个 `sxpl_launch_*` launcher** 入口各插一次（脚本 `scratch_lt/add_ticks.py`）。
- `backends/hip/hip_backend.cpp`：`sxpl_klaunch_*` / `sxpl_gemm_*` 两组 host 计数器；`gemm_bf16` / `bmm_bf16`（rocBLAS 与 hipBLASLt 都经过）各 +1。
- `src/propagation/sxpl4d_model.cpp`：`train_step` 开头清零、结尾打印（env `SXPL_LAUNCH_COUNT=1`）。

### 1.2 实测计数（B=64, n_chunks=16, 32768 token/step）

| 配置 | kernel launch | GEMM 调用 | dispatch 合计 |
|---|---|---|---|
| 旧路径（关全部 FFE） | **6859** | **2960** | **9819** |
| 只开 RPU+Delta 融合 | 6107（-752） | 2960 | 9067 |
| 只开事件批量（融合关） | 6955 | 2960 | 9915 |
| 全开（当前实现） | **5300** | **2555** | **7855（-20.0%）** |

- 单 chunk：旧路径 ≈ **429 kernel + 185 GEMM = 614 dispatch**，而 `SXPL_NODE_PROF` 看到的 tape 节点是 122 个 → **一个节点平均扇出 ~5 次真实 GPU dispatch**（例如一个 `linear` 节点反向 = bias_bwd + dgrad GEMM + wgrad GEMM + acc）。
- 结论：122 节点**确实**对应真实独立 launch，而且数量比“122”多 5 倍。文档的怀疑是对的，但“长尾=launch 开销”这一半不对（见下）。

### 1.3 是什么在吃时间（算力 / 带宽 / 空闲）

1) **引擎无空洞**：训练运行中采样 Windows `GPU Engine(*)\Utilization Percentage`，训练进程 compute 引擎 8 次采样 110.2 / 123.9 / 125.5 / 113.9 / 124.7 / 125.8 / 118.6 / 117.8 %（WDDM 计数可 >100%，含义是引擎队列持续非空）→ **host 发射速度不是瓶颈，HIP Graph 收益上限天然很小**（与社区 1.12× 的实测一致）。
2) **不是带宽**：每步 elementwise 类 kernel 数量 ≈ 1100 个，典型张量 [8192×768] bf16（12.6MB）→ 读写 ~38MB/kernel，全步合计 ~33GB ≈ 40ms（1TB/s 量级）→ 占比 ~3%。
3) **是 GPU 端计算效率**：
   - FLOPs 核算（fwd，单 step）：w_sx_mid [8192,2048]×[2048,2048] 4 iters×16 chunks ≈ **4.4 TFLOP**（占 fwd 11.5 TFLOP 的 38%）、w_sx_up+w_sx_dn+w_sx_h 等 prop 线 ≈ 3.9 TFLOP、AST agg / A_proj / O_proj / FCPE ≈ 1.1 TFLOP、SLP（含 24000 词表 head）≈ 1.85 TFLOP、事件编码器 ≈ 0.13 TFLOP。反向 ≈ 2× → **合计 ≈ 34 TFLOP/step**。
   - 1.30 s/step → **≈ 26 TFLOPS 有效算力 = 本机实测 BF16 rocBLAS 峰值 83.2 TFLOPS 的 31%**。
   - 剩下 ~69% 损失在：小/瘦 GEMM 的 rocBLAS gfx1100 解选型（社区 2048³ 用 `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` 可得 2.18×）、rational 的超越函数 + 低占用尾部、AST agg 的非 GEMM 反向。
4) 推论：Stage A 的融合/批量把 **dispatch 数砍了 20%**，但只砍 GEMM 的 13.7%（大 GEMM 一次都没少），所以预期端到端收益是**个位数 %**（干净 A/B 见 §5）；真正 2× 级收益在 **GEMM 选型（rocBLAS override / Tensile tuning）** 和 **减少总 FLOPs 路径（Stage B/C 不会减少 FLOPs，它们是减少 dispatch/串行度）**。这一点必须在下一轮开始前讲清楚，否则会误判 FFE 的收益来源。

## 2. Stage A 实现细节（全部精确数学、不改参数量、可热启动）

### 2.1 说明：`seg_chunks=1` 的真实结构
训练配置 `seg_chunks=1, n_chunks=16` 下 `n_segs = 16`：每 chunk 一个 T-BPTT 段、每段自带 `outer_ag` tape 与 arena 重置（不是“一段 16 chunk”）。所以事件编码器批量必须**跨段**做，且第一版“段内批量”在 `seg_chunks=1` 下是空操作（+96 次切片开销）→ 已改为**步级批量**。

### 2.2 跨 chunk 批量事件编码器（`SXPL_FFE_BATCH_EV`，默认开）
- `src/propagation/sxpl4d_model.cpp` `train_step`：步首先用常驻缓存 `FfeEvCache`（act 768MB / grad 1536MB，实测峰值 act 548.6MB、backward 峰值 ~1.06GB）reset 后建立独立 `ModelAutograd evb.ag`，一次对全部 `n_chunks*B = 1024` 行（32768 位置）执行 `encode_chunk_events`（`M=32768` 的 embedding/linear/rational/dwconv/causal_scan）。
- 每 chunk 的 3 个消费张量 `v_t / ev_msg / r_logits` 直接取批量输出行切片（`Tensor::slice_rows`，零拷贝）作为每段 `outer_ag` 的 leaf；段内反向照旧；段末把三个 leaf 的梯度 `copy_d2d` 进步级平坦 grad 缓冲。
- 步末在 `evb.ag` 上做一次 `backward_from_many({v_t, ev_msg, r_logits}, {g_vt, g_msg, g_rl})`，梯度直接累加到同一批 `ParamTensor::dw_f32`（与其余路径一致，BLAPO 无感知）。
- 编码器只依赖 token id 不依赖流形状态 → 数学完全等价；不新增参数 → `.sxw`/`.blapo` 完全兼容。

### 2.3 RPU 尾部融合（`SXPL_FFE_RPU`，默认开）
`build_inner_chunk` 传播迭代尾部原来是 6 个节点链：
`sigmoid(tr_pre) → mul_rows(R,tr) → scale(0.5) → add(h,·)`，且 `R = main_r + 0.5*rdn`（2 节点）→ 反向约 8 个小 kernel。
替换为 `ModelAutograd::gate_residual(h, main_r, rdn, tr_pre, s=0.5, rw=0.5)`：
- 前向：`k_gate_residual_fwd`（1 kernel）：`out = h + s·tr·(mr + rw·rdn)`，`tr = bf16(sigmoid(trpre))`（保留旧路径 bf16 舍入点）。
- 反向：`k_gate_residual_bwd`（1 kernel，1 block/row）：`dmr = s·tr·dout`、`drdn = s·rw·tr·dout`、`dtrpre[m] = s·tr(1−tr)·Σ_d dout·(mr+rw·rdn)`（LDS 归约），`dh = dout` 直接 acc。
- P0 校验：`FFE gate_residual fwd+bwd HIP vs float reference | relL2=0.000845/0.003528`。

### 2.4 G2 Delta 融合（`SXPL_FFE_DELTA`，默认开）
原来 `beta=sigmoid(pre); err=sub(h_k,h_old); out=add(h_old,mul(beta,err))`（4 节点/约 8 kernel 反向）→ `delta_lerp`：
- 前向 `k_delta_lerp_fwd`：`out = h_old + β(h_k − h_old)`，`β = bf16(sigmoid(pre))`。
- 反向 `k_delta_lerp_bwd`：`dh_old = dout(1−β)`、`dh_k = dout·β`、`dpre = dout(h_k−h_old)β(1−β)`。
- P0 校验：`FFE delta_lerp fwd+bwd HIP vs float reference | relL2=0.001109/0.003609`。

### 2.5 新增代码位置
- `kernels/kutil.h`（launch tick）、4 个 `.hip`（66 launcher tick）
- `kernels/reduction/basic_kernels.hip`（`k_gate_residual_fwd/bwd`、`k_delta_lerp_fwd/bwd` + 4 launcher）
- `include/core/hip_kernel_api.h`（计数器 + 4 launcher 声明）
- `include/core/backend.hpp` / `backends/hip/hip_backend.hpp` / `.cpp`（4 个虚接口 + HIP 实现 + 计数器）
- `include/training/model_autograd.hpp`（`gate_residual` / `delta_lerp` / `slice_rows` / `acc_at_offset`，非 HIP 自动回退旧组合）
- `src/propagation/sxpl4d_model.cpp`（RPU/Delta 切换、步级事件批量、`[LAUNCH]/[FFE]` 调试打印）
- `tests/numerics/test_p0_primitives.cpp`（2 个新 P0 项，20 → 22 项）

## 3. 等价性与热启动验收

| 检查 | 结果 |
|---|---|
| `test_p0.exe` | **passed=22 failed=0**（原 20 + FFE gate_residual + FFE delta_lerp） |
| `sxpl_infer mode=diag` 开/关融合（v02_candidate final.sxw） | 生成 token 序列**完全一致**（`[275,350,489,598,417,342,342,1261]`）；157 个数值字段中最大绝对差 logit 0.031（0.7% 相对）、状态范数 21.9526 vs 21.9525（4e-5 相对）；`tf_logit_maxdiff=0`、`tf_state_maxdiff=0` 两条路径都成立 |
| 4 步训练对照（同 ckpt step4000、同 seed、同数据，on vs off） | step4001 lm 3.5983/3.5983，top1 .4651/.4653；4002 7.0496/7.0494；4003 6.7433/6.7433；4004 6.2375/6.2378；nan_skips=0 |
| 参数/检查点 | 参数量不变 44,794,033；无新参数 → `.sxw`、`.blapo` 直接热启动 |
| 显存 | 新增编码器常驻私有 arena：act 768MB（峰值 **548.6MB**）+ grad 1536MB（峰值 ~1.06GB）；总显存 ~11GB，仍在 16.5GB 预算内 |

## 4. 下一步（Stage B / Stage C 与 GEMM 选型，待干净 A/B 后排序）

- **Stage B · AST-FP**：当前 `ast_agg_bwd` 仍是 ~10ms/chunk（compute_KV / dh_exact / dw_edge_VM / linear_fwd_dwrel），结构是 E=B·A·K=294,912 条边的逐边 gather/scatter。按文档：把边按关系类型/源目标固定到分块关系矩阵，`Y_r = M_r H W_r`，反向尽量回到 GEMM；预期把 ast 部分从“deep chain 小 kernel”变成 2–3 个大 GEMM + 少量 scatter。风险：`k_ast_M_edge` 融合历史失败（1.61 vs 0.82ms）→ 必须做 A/B 再替换。
- **Stage C · Parallel State Scan**：先查最小跨 chunk 状态（H 的 768 维是否可低秩压缩），在 4 chunk 一组上做“组内串行 + 组间并行前缀”的分层扫描，误差预算与串行状态/val loss 单独验收；文档三种实现里优先“低维状态转移”。
- **GEMM 选型（最高性价比，非 FFE）**：`ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` 针对本模型 6~8 个主形状（M=8192/32768 × N=768/2048/24000）生成 override 表，社区报告 2048³ 可达 **2.18×**（548.5→251.2µs）。单这一项上限就可能超过 Stage A 全部收益。
- **Micro-fusion 尾巴**：`u = lin(h)+A_proj+O_proj`（add3）、`h_start = h + 0.5·ev`、`x_tilde = pos + 0.2·dp` 可再做 3 个融合，预计再省 ~200 kernel/step（小）。

## 5. 验证与复现

- 构建：`pwsh -File scripts\build.ps1 -Target p0` → `build\test_p0.exe`（22/22）；`-Target eval` 产出新 `sxpl_eval.exe` / `sxpl_infer.exe`。
- 探针（训练占用 GPU 时也能跑，只信 kernel/GEMM 计数与 loss）：
  `build\sxpl_train_ffe.exe mode=train ... max_steps=4003 log_every=1 val_every=999999 ckpt_every=999999` + env `SXPL_LAUNCH_COUNT=1`；开关 `SXPL_FFE_RPU=0 / SXPL_FFE_DELTA=0 / SXPL_FFE_BATCH_EV=0`。
- 探针目录：`scratch_lt\probe_ffe2_{allon,alloff}`、`scratch_lt\ffe_diag_{on,off}.json`、`scratch_lt\add_ticks.py`。
- **干净 A/B 说明**：探针期间 0.5B 训练（PID 1452）占用 GPU，WDDM 时间片使探针计时失真（off 2.0s/step、on 2.0–2.3s/step 均不可采信）→ 干净计时需在训练结束（约 20:00）或从 ckpt step8000 暂停后空卡上进行（见 §6）。

## 6. 干净 A/B 结果（空卡）与续跑

### 6.1 方法
0.5B run 在 step 8000 落盘 `ckpt_step8000.sxw/.blapo`（17:21:48）后暂停（旧进程在 8052 被杀，从 ckpt8000 续跑无进度损失）。旧 exe 已备份为 `scratch_lt\sxpl_train_old.exe`（15:46 构建，pre-FFE）。分别从 ckpt8000 跑 31 步（start_step=8001, log_every=1, val 关闭），取第 4–31 步中位。

### 6.2 结果（ms/步，中位）

| 配置 | step_ms | fwd | bwd | other | wall tok/s | 相对旧 |
|---|---|---|---|---|---|---|
| old exe（pre-FFE） | 1255.6 | 356.3 | 886.8 | 9.9 | 26057 | — |
| new exe，FFE 全关 | 1260.3 | 358.1 | 889.9 | 10.1 | 25960 | +0.4%（噪声） |
| new exe，FFE 全开（每步 hipMalloc arena 版） | 1279.1 | 346.6 | 878.9 | **51.3** | 25577 | -1.9% ← 反优化 |
| **new exe，FFE 全开（arena 缓存版，最终）** | **1222.0** | **338.9** | **870.9** | **9.9** | **26770** | **+3.5%** |

- **重要发现**：第一版把编码器私有 arena（1.5GB×2）每步 `hipMalloc/hipFree`，单步多出 **+41ms "other"**（12.5→53.6），把融合收益吃掉且倒亏。改成进程内常驻缓存（`FfeEvCache`：act 768MB / grad 1536MB 常驻，步首 `reset` + 3 次 memset 清零 grad 缓冲）后 "other" 回到 9.9ms，端到端拿到 **+3.5%**。
- 拆分：fwd -17.4ms（-4.9%）、bwd -15.9ms（-1.8%）。这与 dispatch 计数一致（-20% dispatch 但 GEMM 只 -13.7%，大 GEMM 一次没少）。
- 吞吐收益 **小但为正**；要 2× 级收益必须走 §4 的 GEMM 选型（rocBLAS Tensile override）与后续 Stage B/C。

### 6.3 续跑
- 新脚本 `scripts\run_v03_train5B_resume.ps1`（ckpt_step8000 + start_step=8001 + tokens_offset=262144000 + max_steps=15259，其余参数与连续调度完全一致；`lr_scale_at` 只依赖绝对 step/max_steps，故 lr 曲线与不中断时逐点相同：续跑首步 lr0=0.00171，与 run 在 8001 的连续值一致）。
- PID 21440 起跑后日志确认：step 8051 1236.8ms/26.7K，step 8101 1230.3ms/26.68K，nan_skips=0，train.log.err 为空。预计剩余 7158 步 × 1.23s ≈ **2.45h → 约 20:05 到 15259**，之后还有 val + final ckpt。
- 重启造成的 3 行重复日志已清理（`scratch_lt\train_log_before_cleanup.jsonl` 留档），`train_log.jsonl` 保持严格单调。

