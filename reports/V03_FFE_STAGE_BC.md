# SXPL-4D FFE · 阶段 B（AST-FP）+ rocBLAS 解选型 + 阶段 C 首测（2027-01-01）

> 承接 `reports/V03_FFE_STAGE_A.md`。本轮完成三件事：
> ① gfx1100 rocBLAS 每形状解枚举 + 选优（**最高性价比**，已接入 `gemm_bf16`）；
> ② Stage B **AST-FP**：`ast_agg_bwd` 由 6 段逐边链（3 个 [E,Ds] 大中间量）改写为 3 个无中间量的关系基 kernel（**已实现、P0 通过、空/抢卡均 3×+**）；
> ③ Stage C **低维跨 chunk 状态压缩**首测（4-chunk 组误差预算）：**负结果**（ΔH 近满秩，rank≈256 才有 ~99% 能量且 logit 误差仍 ~1e-2）。
> 训练侧接入方式：新 exe `build\sxpl_train_ffeb.exe` 已链接；后台守候脚本 `scratch_lt\prep_swap.ps1` 在 step 12000 落盘后自动做空卡 A/B → 换 exe → 从 `ckpt_step12000` 续跑（权重/BLAPO 不丢）。

## 0. 结论一览

| 项 | 状态 | 关键数据 |
|---|---|---|
| ① rocBLAS 解选型（`rocblas_gemm_ex_get_solutions` + `algo=solution_index`） | **已实现并接入**（`gemm_solution_table.txt`，73 个形状；env `SXPL_GEMM_SOL=0` 关，`SXPL_GEMM_SOL_FILE` 改路径） | 73 形状 `default 767.3 → 527.4 ms/step`（**−239.9 ms/step，−31.3%**，抢卡同进程内相对计时）；最大单点 `N T 64 7 294912`（w_ef_rel wgrad）**3.55→0.19 ms（19.1×，−53.9 ms/step）**、`N T 16 64 294912`（w_ef1 wgrad）3.44→2.15（−20.6 ms/step）；大 GEMM 也普遍 1.1–1.8×（w_sx_mid 1.25/1.08/1.11，sx_up fwd 1.69，lm head fwd 1.58） |
| ① 正确性 | 入表前逐个候选与默认解数值比对（采样 4096 点 relL2<5e-3 才收）；`test_p0.exe` **22/22**；4 步训练对拍 | 探针 off vs on：`|Δlm| ≤ 2.7e-4`、top1 ±0.0005、ast 完全一致、nan=0 |
| ② Stage B AST-FP（`SXPL_AST_FP`，默认开，`=0` 回退旧链） | **已实现** | `ast_agg_bwd` 单 chunk（B=64,A=128,K=36,Ds=768,E=294912）：旧链 **12.58 ms**（中位，同抢卡条件）→ 新 **3.70–3.84 ms**（**3.3×**）；拆分 `cdw 1.2 / ddrel 1.09 / dh 1.36 ms`；峰值显存**省 1.36 GB**（不再有 M_edge/K_edge/V_edge 三个 453MB 缓冲） |
| ② 数值 | **P0 22/22**（`dw_edge 4e-6 / dw_rel 1e-5 / dd_rel 1e-6 / dh 0` vs CPU float 参考）；新旧路径梯度 relL2 | dh 1.65e-3、dwe 3.15e-3、dwr 2.55e-3、ddr 1.63e-3（=旧路径 bf16 中间量舍入量级） |
| ③ Stage C 低维状态压缩（4-chunk 组） | **首测完成，负结果** | 每 chunk 只改 B·A=1024/4096 行，但 ‖ΔH‖/‖H‖≈0.11–0.21、**ΔH 谱很平**：top-64 仅 80–82% 能量、top-128 90–98%、需 **rank≈256（1/3 维度）** 才到 99%。误差预算：rank256 → logit relL2 ~1e-2、top1 对齐 98.1–98.4%、4 chunk 后状态误差 2.4–2.9%；rank≤64 → 误差接近"完全不传状态更新"（top1 89–95%）；rank=768 与串行**逐位一致**（探针机制正确） |
| 续跑/切换 | 守候脚本已就绪（18:10:46 起） | step 12000 ckpt 出现 → 停训 → 空卡 A/B（旧 exe vs 新 exe 各 8 步）→ 截断重复日志 → 换 `sxpl_train.exe` → 从 ckpt12000 续跑到 15259；结果写 `scratch_lt\swap_log.txt` |

---

## 1. rocBLAS 解选型（gfx1100，社区线索闭环）

**背景**：ROCm/rocm-libraries#10783 指出 navi31 的 WMMA logic 表是 512 点合成网格、`Alik_Bljk`(transA=T) 表"记录效率不复现"；官方推荐的 `rocblas-gemm-tune`/override 机制在 Windows 包里没有 exe。但 `rocblas.dll` 导出 beta 接口 `rocblas_gemm_ex_get_solutions` 且 `rocblas_gemm_ex(..., rocblas_gemm_algo_solution_index, solution_index, 0)` 可直接指定解 → **不需要 override 文件**，直接在调用点指定。

**工具**：`scratch_lt/gemm_tune.cpp`（`build\gemm_tune.exe`）
1. 内置模型 GEMM 形状目录（29 个 linear × fwd/dgrad/wgrad = 81 个唯一 `(ta,tb,m,n,k,ctype)`，含每步调用次数）；
2. 每形状：默认解计时（chrono，≥15ms 重复量）→ 151–179 个候选解全部 screen（数值检查：与默认解输出逐点比，采样 4096 点 relL2<5e-3）→ 前 6 名精测 → 输出表行 `ta tb m n k ctype sol_idx default_ms best_ms speedup calls_per_step`。

**接入**（`backends/hip/hip_backend.cpp` `gemm_bf16`）：启动时读 `K:/SXPL4D/gemm_solution_table.txt`（env `SXPL_GEMM_SOL=0` 关闭；`SXPL_GEMM_SOL_FILE=` 指定其他路径）；命中 `(ta,tb,m,n,k,ct)` 且 lda/ldb/ldc 与生产一致时用 `algo_solution_index`，失败自动回落默认解。batched（bmm）未做。

**结果**（`scratch_lt/gemm_tune_log.txt`，全程与训练抢卡，故绝对 ms 偏高，看相对）：73/81 形状有 ≥1.02× 收益（其余 8 个不动）：
- 合计每步 GEMM 估时：**767.3 → 527.4 ms（−239.9 ms，−31.3%）**；对照 FFE Stage A 后单步总时 ~1220 ms，上限 ~19%。
- Top 单点：w_ef_rel wgrad `N T 64 7 294912` 3.553→0.186 ms（**19.1×**，−53.9 ms/step）、w_ef1 wgrad `N T 16 64 294912` 3.443→2.153（−20.6）、sx_up fwd `T N 768 8192 2048` 1.69×（−16.6）、sx_up dgrad `N N 2048 8192 768` 1.75×（−13.8）、lm head fwd `T N 24000 2048 1024` 1.58×（−12.3）、sx_mid dgrad `N N 2048 8192 2048` 1.25×（−12.2）。这与旧日志里"AST edge head 节点（[294912,7]/[16]）3.5ms"完全对上——之前它们是 rocBLAS 给这些超瘦形状选了个坏解。
- 注意：收益最大的几个是"默认解病态"而非新解异常；表内排除了 2 个略变差形状（0.97×/0.88×）；每条入表都过数值检查。

**验证**：`test_p0.exe` 22/22（加载 73 形状表）；`scratch_lt\probe_ffeb_{off,on}` 从 ckpt8000 各跑 4 步：off/on loss 差 ≤2.7e-4（bf16 级）。
**待补**：空卡 A/B 数字由守候脚本在 ckpt12000 处产出（`scratch_lt\bench_stageA` vs `bench_stageAB`）。

---

## 2. Stage B · AST-FP（`ast_agg_bwd` 关系基重写）

### 2.1 数学结构（为什么旧链要 6 次扫 453MB 缓冲）
聚合前向：`agg[ba,β,d] = Σ_{k∈β} w_edge[e]·(Σ_r w_rel[e,r]·d_rel[r,d])·h[g_e,d]`。
所有逐边向量都活在 `d_rel` 的 7 行张成空间里，反向所有量都是
`P[e,d] = dagg[ba,β(e),d]·h[g_e,d]` 与 `d_rel` 的收缩：

| 旧路径（6 段 + rocBLAS，3 个 [E,Ds] 缓冲 = 1.36GB） | AST-FP（3 个 kernel，0 中间大缓冲） |
|---|---|
| `linear_dgrad` 写 M_edge=w_rel@d_rel [E,Ds] 453MB | `k_ast_fp_cdw`：`C[e,r]=Σ_d P[e,d]·d_rel[r,d]`；`dw_rel[e,r]=w_edge[e]·C[e,r]`；`dw_edge[e]=Σ_r w_rel[e,r]·C[e,r]` |
| `compute_KV` 写 K_edge/V_edge 906MB | 同上（P 在寄存器里算，不落盘） |
| `dw_edge_VM` 读 906MB | 同上 |
| `linear_fwd_dwrel`（瘦 GEMM [E,768]×[768,7]）读 K_edge | 同上（C 用 LDS 里的 d_rel 现算） |
| `k_ast_ddrel`（split-K atomic）读 K_edge | `k_ast_fp_ddrel`：`dd_rel[r,d] += Σ_e w_edge·w_rel[e,r]·P[e,d]`（按 ba 切片寄存器累加，每 block 一次 atomicAdd） |
| `dh_exact` 按 reverse-CSR 读 M_edge | `k_ast_fp_dh`：`dh[b,g,d] = Σ_{e→(b,g)} (Σ_r w_edge·w_rel[e,r]·d_rel[r,d])·dagg[ba,β,d]`（不读任何 E×Ds 中间量） |

### 2.2 实现（`kernels/propagation/graph_kernels.hip`）
- `k_ast_fp_cdw`：**32-lane 组/边、8 组/block、persistent grid-stride 336 block**（每 CU 4 block）；`d_rel` 以 fp32 `float2[7][Ds/2]` 驻 LDS（21.5KB），G/H 以 uint32 bf16x2 读（128B/wave 合并）；7 个 acc 用 `__shfl_down(...,32)` 归约（兼容 wave32/64）；lane0 写 dw_rel/dw_edge。
- `k_ast_fp_ddrel`：grid `(ceil(Ds/256), NG=512)`；每线程 1 个 d，按 ba 走三桶顺序循环（只保留 7 个 acc，避免 21 个寄存器数组被动态索引→local spill）；末尾 7 次 atomicAdd。
- `k_ast_fp_dh`：`B*N` 个 block，每线程最多 4 个 d（覆盖 Ds≤1024）；`d_rel` 一次载入 28 寄存器，单遍扫入边。
- 入口 `HipBackend::ast_agg_bwd`：`SXPL_AST_FP` 默认开，`=0` 回退旧链（旧链代码保留未动）；`SXPL_AGG_TIMING` 打印 `fp_all3` 单段。
- 启动器拆分：`sxpl_launch_ast_fp_{cdw,ddrel,dh}` + 合并 `sxpl_launch_ast_fp_bwd`（`include/core/hip_kernel_api.h`）。
- 迭代史（避免重走）：首版 `d_rel` 布局 `[Ds][8]` 造成 16-way LDS bank conflict（cdw 6.65 ms）→ 改 `[7][Ds/2] float2` + persistent grid → 1.17–1.2 ms；ddrel 首版 `accb[21]` 动态索引 spill（2.48 ms）→ 分桶顺序累加 → 1.09 ms；dh 由 3 遍 d 循环改单遍 → 1.36 ms。一次 `sd` 清零与填值间缺 `__syncthreads` 的 race 已修（P0 曾报 dw 0.10 → 修后 4e-6/1e-5）。

### 2.3 A/B 与数值（`scratch_lt/bench_ast_fp.cpp`，生产形状 B=64,A=128,K=36,Ds=768）
| 路径 | 单 chunk `ast_agg_bwd` 中位（15 rep，抢卡同条件） |
|---|---|
| 旧 6 段链（SXPL_AST_FP=0） | **12.58 ms**（min 9.70, p75 14.64） |
| **AST-FP（3 kernel）** | **3.70–3.84 ms**（min 2.77；另一次 4.39–5.55 抖动） |
| 拆分 | cdw 1.17–1.22 / ddrel 0.92–1.09 / dh 1.36（min 0.99） |

- 数值（同随机输入、同 rev-CSR，`scratch_lt/cmp_astfp.py`）：dh **1.65e-3**、dw_edge **3.15e-3**、dw_rel **2.55e-3**、dd_rel **1.63e-3**（相对 L2；旧路径 bf16 中间量 M/K/V 的舍入量级，新路径 fp32 全精度累加更准）。
- `test_p0.exe`：FCPE+AST 对拍 `dw_edge=0.000004 dw_rel=0.000010 dd_rel=0.000001 dh_all=0.000000`，**22/22**。
- 收益估算：16 chunk × ~8 ms ≈ **−128 ms/step**（抢卡条件下的 12.58→3.8；空卡若旧链 ~9–10ms 则约 −90 ms/step）≈ **7–10%**。

---

## 3. Stage C · Parallel State Scan：4-chunk 组低维状态压缩首测（负结果）

### 3.1 探针设施（新增、env 门控，不影响训练）
- `src/propagation/sxpl4d_model.cpp::forward_logits_only`：
  `SXPL_SS_DUMP_H=<prefix>` → 每个 chunk 边界写 `_H{k}/_P{k}/_Z{k}/_ach{k}.bin`（k=0..n_chunks）；
  `SXPL_SS_INIT_STATE=<prefix>` + `SXPL_SS_INIT_IDX=k` → 从快照 k 起跑（可替换 H 做扰动实验）。
- `scratch_lt/probe_state_scan.cpp`（`build\probe_state_scan.exe`，链接 `sxpl4d_model_ss.obj`）：按 eval 的第一个 val batch（B=8，16 chunk×32 tok）跑 `forward_logits_only`，转储 logits（[G,B,S,V] bf16）。
- 参考快照：`scratch_lt\ss\ref_*`（ckpt_step8000，290MB，3.2s）。

### 3.2 跨 chunk 状态统计（`scratch_lt/ss_stats.py`）
- 每 chunk 只有 **B·A = 1024 / 4096 行**（=A=128 个 active 节点 × 8 batch）被改写（POS/Z 同理），其余行逐位不变。
- 状态量级：`‖H_t‖≈48–60`，**`‖ΔH_t‖/‖H_t‖ ≈ 0.11–0.21`**（不是小扰动；ΔH 每 chunk 5–13 的 Frobenius 范数）。
- 谱（`ΔH` 的 B·A×768 矩阵 SVD，能量占比）：

| rank k | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| chunk 0 ΔH | 14% | 23% | 38% | 59% | 83% | 99.7% | 100% |
| chunk 4 ΔH | 16% | 27% | 42% | 62% | 82% | 96.7% | 100% |
| chunk 12 ΔH | 15% | 23% | 35% | 53% | 73% | 90.6% | 98.9% |
| 全 16 chunk 汇总 ΔH | 8% | 13% | 20% | 33% | 52% | 75% | 93% |
| H 本身（边界采样） | 5% | 8% | 12% | 20% | 34% | 55% | 80% |

→ **ΔH 和 H 都是近满秩**：越往后（active 集合越分散）谱越平，rank≈256（1/3 维度）才到 99%，H 本身要 rank≈512 才 97.7%。

### 3.3 4-chunk 组误差预算（`scratch_lt/ss_budget.py`）
方法：在边界 k0 把 `ΔH = H_k0 − H_k0−1`（仅 1024 改动行）做 rank-k 截断 → 重建 `H̃_k0 = H_k0−1 + ΔH_k`（bf16）→ 以参考的 P/Z/ach 从 k0 继续跑 4 个 chunk → 与串行参考比 logits / top1 / 终态。rank=768 时与参考**逐位一致**（机制自检通过）。

| k0=8（chunk 8..11） | ΔH 能量 | logits relL2 | top1 对齐串行 | mean\|ΔLSE\| | 4 chunk 后 ‖ΔH_end‖/‖H‖ |
|---|---|---|---|---|---|
| rank 0（完全丢弃边界更新） | 0% | 4.49e-2 | 87.9% | 0.209 | 12.3% |
| rank 16 | 41% | 3.61e-2 | 93.6% | 0.140 | 11.2% |
| rank 32 | 60% | 3.08e-2 | 94.2% | 0.115 | 9.6% |
| rank 64 | 80% | 2.93e-2 | 94.6% | 0.110 | 7.8% |
| rank 128 | 94% | 1.86e-2 | 96.7% | 0.065 | 5.1% |
| rank 256 | 99.9% | 9.49e-3 | 98.4% | 0.029 | 2.9% |
| rank 768 | 100% | 0 | 100% | 0 | 0 |

| k0=4（chunk 4..7） | ΔH 能量 | logits relL2 | top1 对齐 | mean\|ΔLSE\| | 终态误差 |
|---|---|---|---|---|---|
| rank 0 | 0% | 3.88e-2 | 89.9% | 0.153 | 12.3% |
| rank 64 | 82% | 2.13e-2 | 91.0% | 0.090 | 7.0% |
| rank 128 | 98% | 1.06e-2 | 96.8% | 0.035 | 4.0% |
| rank 256 | ~100% | 1.05e-2 | 98.1% | 0.029 | 2.4% |
| rank 768 | 100% | 0 | 100% | 0 | 0 |

### 3.4 结论与建议
1. **"低维状态转移"路线在当前模型上不成立**：要拿到可接受精度需要 rank≈256–768，几乎不省状态维度；rank≤64 的压缩误差与"直接不传状态"同量级，会显著改变输出分布（logits 误差 3–4%、top1 降 5–12 个点）。
2. **不要直接改训练默认路径**：任何 ≤rank256 的近似在 4 chunk 内就引入 1–3% 状态漂移，长序列误差会累积，且现有 val loss/生成验收无法容忍。
3. 可行方向（需训练/架构变动，列为下一阶段候选，不在本轮动）：
   - **状态低秩正则/瓶颈**：训练时给 ΔH 加低秩约束（或把 active 状态经 r=64–128 瓶颈再写回）——否则"可压缩状态"永远不会自己出现；热启动时先把瓶颈设成近似恒等（零残差）。
   - **分段并行的分层扫描（第三种实现）**：4-chunk 组内仍串行（**零近似、数学等价**），只把组间排序成 4 路流水/overlap 提升 CU 利用率——这是唯一不需要误差预算的"并行"形式；但它省的是串行延迟，不减少 FLOPs，在本机 GPU 已经被 GEMM 吃满（util 110–125%）的情况下预期收益低。
   - 局部仿射化 + 并行前缀：Jacobian 传播成本 ≥ 串行本身，不划算。

---

## 4. 热启动与切换流程（自动守候）
- 新构建：`build\sxpl_train_ffeb.exe` = FFE Stage A（RPU/Delta 融合 + 事件批量）+ Stage B AST-FP + rocBLAS 解表；**无新参数**（44,794,033 不变），`.sxw` / `.blapo` 直接热启动，lr 走绝对步数余弦（一致）。
- `scratch_lt\prep_swap.ps1`（18:10:46 起在后台守候，pid 18540）：
  1. 等 `ckpt_step12000.{sxw,blapo}` 稳定（>100MB、8s 大小不变）→ `Stop-Process sxpl_train`；
  2. 空卡 A/B：`bench_stageA`（旧 exe + `SXPL_AST_FP=0;SXPL_GEMM_SOL=0`）vs `bench_stageAB`（新 exe 全开），各从 ckpt12000 跑 8 步（取 12003–12008 中位）；
  3. `scratch_lt\trunc_log_at.py 12000` 截断重复日志（备份 `train_log_before_trunc_*.jsonl`）；
  4. `build\sxpl_train.exe` 备份为 `scratch_lt\sxpl_train_ffe_stageA.exe`，拷入新 exe；
  5. `scripts\run_v03_train5B_resume.ps1 -CkptSxw ckpt_step12000.sxw -CkptBlapo ... -StartStep 12001 -TokensOffset 393216000 -MaxSteps 15259` 续跑；
  6. 90s 后把首步读数与 A/B 结果写入 `scratch_lt\swap_log.txt`。
- 回退：`SXPL_AST_FP=0`、`SXPL_GEMM_SOL=0` 可分别关闭；整包回退用 `scratch_lt\sxpl_train_ffe_stageA.exe`。

## 5. 复现与文件
- 解表工具/数据：`scratch_lt\gemm_tune.cpp`、`build\gemm_tune.exe`、`scratch_lt\gemm_tune_log.txt`、`K:\SXPL4D\gemm_solution_table.txt`（73 行）。
- AST-FP：`kernels\propagation\graph_kernels.hip`（`k_ast_fp_{cdw,ddrel,dh}` + 启动器）、`include\core\hip_kernel_api.h`、`backends\hip\hip_backend.cpp`（`ast_agg_bwd` 分支）；微基准 `scratch_lt\bench_ast_fp.cpp`、`scratch_lt\cmp_astfp.py`、dump `scratch_lt\astfp_{old,new}.bin`。
- Stage C：`scratch_lt\probe_state_scan.cpp`、`scratch_lt\ss_stats.py`、`scratch_lt\ss_budget.py`、快照 `scratch_lt\ss\`。
- P0 校验命令：`pwsh -File scripts\build.ps1 -Target p0` → `build\test_p0.exe`（22/22）。
- 探针对拍：`scratch_lt\probe_ffeb_{off,on}\train_log.jsonl`。
- 切换守候：`scratch_lt\prep_swap.ps1`、`scratch_lt\swap_log.txt`、`scratch_lt\trunc_log_at.py`、`scratch_lt\parse_ab.py`。
