# SXPL-4D FFE Research Plan（2027-01-01）

> 目标：在不改模型数学定义与权重的前提下，建立一套面向 SXPL-4D 的 GPU 执行研究栈；每条主线独立 A/B，先做 Tile 化 RPU，再做 AST-FP 重排与 Parallel State Scan。本文是研究计划与当前源码/计时基线，不是已实现成果。

## 0. 当前基线（实测，2027-01-01）

硬件：RX 7900 XT（gfx1100，84 CU，20GB），ROCm 7.2，HIP + rocBLAS；无 rocprof。

| 项 | 数值 | 来源 |
|---|---|---|
| 训练配置 | B=64，n_chunks=16，32768 tok/step，seg4 | `scratch_lt\r5_short32\train_log.jsonl` |
| step | 1046 ms（fwd 348 / bwd 683 / blapo 1.9 / other ~13） | 同上 |
| 吞吐 | 31.3K tok/s | 同上 |
| VRAM | 17.51GB（seg4；seg1 为 9.59GB） | `reports\V03_ROUND5.md` |
| 每 chunk | fwd ≈21.7ms，bwd ≈42.7ms | 348/16、683/16 |
| dispatch（Stage A 后） | 5300 kernel + 2555 GEMM = 7855/step（原 9819，-20%） | `V03_FFE_STAGE_A.md` |
| GPU 利用率 | compute engine 110–125%，无 launch 空洞；带宽约占 3% | `V03_FFE_STAGE_A.md` |
| 有效算力 | ≈26 TFLOPS = 本机 rocBLAS BF16 峰值 83.2 的 31% | `V03_FFE_STAGE_A.md` |
| rocBLAS 解表 | 73 形状已接入，GEMM 估时 767.3→527.4 ms/step（-31.3%） | `V03_FFE_STAGE_BC.md` |
| AST-FP | `ast_agg_bwd` 12.58→3.70–3.84 ms/chunk（3.3×） | `V03_FFE_STAGE_BC.md` |
| Stage C 低维状态 | 负结果：ΔH 近满秩，rank≈256 才 99% 能量 | `V03_FFE_STAGE_BC.md` |

### 源码瓶颈定位（基于当前 `K:\SXPL4D` 源码与既有剖析）

- `src\propagation\sxpl4d_model.cpp`：`build_inner_chunk` 单 chunk 约 122 个 tape 节点，每个节点平均扇出 ~5 次 GPU dispatch（`V03_FFE_STAGE_A.md` §1.2）。
- 后向主要三块（`reports\SPEED_OPTIONS.md` 节点剖析，抢卡条件下相对值）：
  1. `ast_agg_bwd`（Stage B 已从 12.58ms 降到 ~3.8ms/chunk）；
  2. rational 系 kernel（`kernels\rational\rational_kernels.hip`；768/2048 宽分支，已做 grid 并行度优化，但仍占后向约 1/3）；
  3. 102 个小节点长尾（elementwise/gather/norm），Stage A 已融合 RPU/delta 并批量事件编码器。
- 前向最大 GEMM 在 `w_sx_mid`/`w_sx_up`/`w_sx_dn`/LM head；已由 rocBLAS 解表覆盖。
- 显存：seg4 下 `inner_tapes` 每 chunk 保留完整激活/grad arena，约 +2.6GB/chunk；与执行栈优化（减少中间张量/重算）直接相关。

## 1. 六项技术评估与排序

| 顺序 | 方向 | 论文/来源 | 对 SXPL 的落点 | 预期收益 | 风险 | 本轮状态 |
|---|---|---|---|---|---|---|
| 1 | TileLang / Tile 化 RPU | TileLang (arXiv 2504.17577) | 把 Rational SXPL 的 `u = W_h h + W_a AST + W_o C`、分母 softplus、门控、残差更新融进同一 Tile，中间量留 LDS | 减少碎 kernel 与显存往返；目标 rational 后向降 20–50% | 中；TileLang 需 gfx1100 自测，官方 CI 以 gfx942 为主 | **本机未安装 tilelang**（import 失败），先出实验规格与基线，未跑通 |
| 2 | AST-FP（HC-SpMM + Graphite 思路） | HC-SpMM (2024), Acc-SpMM (2025), Graphite (2025) | 对 AST 边按 degree/关系类型分桶、重排、块化；规则关系走密集 GEMM，不规则边走专用 kernel；不丢边、不采样 | 在已实现的 AST-FP 3.3× 基础上继续压 `cdw/ddrel/dh` | 中高 | 已有 Stage B AST-FP 基线；下一轮做 degree-aware 重排 A/B |
| 3 | Mamba 式 Parallel State Scan | Mamba (Gu & Dao), associative scan | 只对可结合的状态子系统做前缀扫描；非线性部分保持原路径；先找最小跨 chunk 状态 | 若成立可改并行度；但 Stage C 显示 ΔH 近满秩 | 高 | 未开始；先做可结合性/低秩结构分析 |
| 4 | MLIR / SXPL IR | MLIR upstream (arXiv 2404.15204) | 为传播/映射/门控/状态更新建小型执行 IR，自动决定融合与 buffer 复用 | 长期降低人工融合成本 | 高，工程量大 | 未开始 |
| 5 | LDS 异步流水线 | FlashAttention-3 (NeurIPS 2024) | 借鉴双缓冲/预取/LDS 分块，用于 rational 与 AST 局部传播；不移植 WGMMA/TMA | 隐藏访存延迟 | 中高 | 未开始 |
| 6 | Forward/Backward Recomputation | 通用 checkpointing | 与 B3 显存方案共用：重算 inner chunk 激活，降 VRAM | 显存 17.5→11–13GB 目标 | 中 | 与 `reports\V03_ROUND5.md` §4 的 B3 合并推进 |

## 2. 第一优先级：Tile 化 RPU 实验规格

**不变式**：同一 checkpoint、同一输入，前后向数值与现有 HIP 路径在 bf16 容差内一致；不新增参数；不改 `.sxw`/`.blapo` 格式。

**切分**：先只做 `rat_sx`（768 宽）的 forward/backward，不动整个模型。输入 `[M=8192, C=768]`，参数 `a,b,g,s` 按 `rat_groups` 分组。

**A/B 指标**（每次同卡独占，交错 3 轮取中位）：

| 指标 | 记录方式 |
|---|---|
| 数值 | fwd/bwd relL2 vs 现有 HIP（`test_p0` 同款参考） |
| 速度 | 单算子 µs + 整步 ms + tok/s |
| Kernel | launch 数、每 kernel 时间（`SXPL_LAUNCH_COUNT` / `SXPL_NODE_PROF`） |
| 资源 | VGPR、LDS、occupancy（编译报告/`--save-temps`） |
| 显存 | 峰值 VRAM、中间张量字节数 |
| 稳定性 | 连续 200 步无 NaN、loss 对齐 |

**落地步骤**：
1. 在 `scratch_lt\tilelang_rpu\` 建独立基准：现有 HIP `rational_fwd/bwd` vs TileLang 实现，输入固定种子。
2. 先通过 `test_p0` 的 rational 数值项（relL2 阈值沿用 0.02/0.03）。
3. 单算子赢 ≥15% 且数值通过，才替换 `HipBackend::rational_fwd/bwd` 并做整步 A/B；否则记录负结果，不进入主干。
4. 本机当前 `import tilelang` 失败，需先安装并确认 ROCm/HIP 后端在 gfx1100 可编译；安装前不写假结果。

## 3. AST-FP 第二阶段（HC-SpMM/Graphite 思路）

- 现状：`kernels\propagation\graph_kernels.hip` 的 `k_ast_fp_cdw/ddrel/dh` 已把 6 段链改成 3 个 kernel（12.58→3.8ms/chunk）。
- 下一实验：按 active 节点邻居度数分桶（低/中/高），同桶节点打包成规则块做批量 GEMM；验证：
  - 不丢边（边集合哈希一致）；
  - 梯度 relL2 vs 现 AST-FP；
  - `ast_agg_bwd` 单 chunk 时间与峰值显存。
- 否决线：若分桶开销 > 收益，或引入 >0.5% 数值漂移，则保留现 AST-FP。

## 4. Parallel State Scan 前置分析

- Stage C 已证：ΔH 近满秩（rank≈256 才 99%），直接低秩压缩不可行。
- 下一步只做“可结合性”分析：把 `dual_update` 中与状态线性相关的部分写成 `(A_t, b_t)` 组合，检查 A_t 是否随 token/状态变化；若 A_t 依赖状态（非线性），则只能对局部固定窗口做精确分段扫描，不强行近似。
- 验收：先离线用快照验证组合前后状态逐位/误差 <1e-3，再谈 kernel。

## 5. 与显存方案（方案三）的接口

- B3 Selective Activation Checkpointing 与本文第 6 项是同一件事的两面：执行栈减少中间张量 + 反向重算。
- 在 Tile 化 RPU 落地后，可进一步把 rational 内部中间量留在 LDS，从源头减少需要 checkpoint 的激活量；两者收益可叠加，但 A/B 必须分开测。

## 6. 本轮交付与未完成

- 已交付：本文（基线、排序、实验规格、验收标准）；基线数据均来自 `K:\SXPL4D` 现有报告与日志。
- 未完成：TileLang 未安装，Tile 化 RPU 未编译/未跑；AST-FP 分桶、Parallel Scan、MLIR、异步流水线均未实现。以上均为研究计划，不是已验证收益。

## 7. 六项技术状态更新（2027-01-01 晚）

| 项 | 状态 | 本轮实际产出 |
|---|---|---|
| 1 TileLang / Tile 化 RPU | **编译执行已通过（2027-01-01 23:03）** | 源码构建 ROCm 版 TVM/tilelang 成功（绕开 tvm_objs.lib 4GB LNK1248），gfx1100 内核 `COMPILE_OK 2.44s` 并在 RX 7900 XT（设备 1）`RUN_OK [3.0,...]`，见 `scratch_lt/tilelang_rpu/RESULT.md`；性能 A/B 尚未做 |
| 2 AST-FP blocked SpMM | 已实现并 A/B | 新增 `k_ast_fp_cdw_blocked`（`SXPL_AST_BLOCKED` 默认开（`=0` 关），按 ba 分块，G 三桶 bf16 缓存进 LDS 一次，d_rel fp32 LDS）：P0 25/25（含 AST 数值项）；fp_all3 2.787→2.768 ms（-0.7%），step 级无显著变化 → G 读已在 L2 命中，blocked 收益可忽略；度数分桶因 K 恒定无意义 |
| 3 Mamba 式 Parallel Scan | 可结合性已验证，整体并行化不成立 | `scratch_lt/scan_test/assoc_test.py`：G3 dual-bank 递推对 (S,F) 严格仿射，8 个变换平衡树组合与串行误差 0.000e+00、结合律误差 0.0；但 A_t 依赖 `pre_t(h_k)`、`h_k` 又依赖串行 H 状态，所以不能对整模型做前缀扫描，只能对固定输入的分段做精确扫描（收益低） |
| 4 MLIR / SXPL IR | 原型 | `scratch_lt/sxpl_ir/ir_demo.py`：op-list → elementwise 贪心融合，RPU 尾 4 op 融成 1 个 `fused_elem`；未接入 C++ 运行时 |
| 5 LDS 异步流水线 | 未做 | 仅完成现状确认（AST cdw 已用 21.5KB LDS 驻留 d_rel）；本轮 blocked 变体把 G 桶也放入 LDS，但双缓冲/prefetch 版本未写 |
| 6 Forward/Backward Recomputation (B3) | 已完成最小变体并实测 | 见 `reports/V03_ROUND5.md` §4.1：seg2 + packed bank，13.53GB / 31.1K tok/s，G2+G3 梯度全部恢复；全量重算因 +347ms 速度不达标被否决 |

### BLAPO 输出敏感度扰动测试（补做）

工具：`sxpl_infer mode=diag` + 新环境变量 `SXPL_PERTURB="name:eps;name:name:abs"`（对 f32 master 加确定性高斯扰动，refresh bf16 shadow；相对 eps 或绝对 a<val>）。检查点 `runs/v03_train5B/ckpt/final.sxw`，2 条 prompt、greedy 16 token、`SXPL_FAST_SLOW=1`：

| 扰动 | 生成 token 变化 | 说明 |
|---|---|---|
| w_ef1 eps=0.01（Δrms=2.5e-3） | 1/2 prompt 变 | 输出敏感、方向/幅度合理 |
| b_delta eps=0.1（Δ=0.6） | 1/2 prompt 变 | 强敏感（b_delta=6 处 sigmoid 未饱和端） |
| a_decay_slow abs=0.5 | 1/2 prompt 变 | 强敏感 |
| v_split abs=0.05 | 1/2 prompt 变 | 输出敏感（但该 ckpt 的 v_split 本身为 0） |
| w_delta abs=0.001 / 0.05 | 0/2（abs=2.0 时 top1_p 0.03934→0.03819） | 被 b_delta=6 的 sigmoid 饱和压制：Δβ≈β(1-β)·Δpre≈2.5e-3·Δpre，小扰动不可见 |

结论：G3/G2 小参数更新确实能改变模型输出，不是“参数动了但输出无感”；`w_delta` 在 warm-start `b_delta=6` 下输出敏感度低是饱和效应，需在长训练中观察 b_delta 演化。

## 8. 本轮追加（2027-01-01 晚二）

- **LDS 预取尝试（负结果，已回退）**：在 `k_ast_fp_cdw_blocked` 内对下一条边 H 行发 `__builtin_prefetch`，`fp_all3` 2.768 → 2.949 ms（+6.5%），已回退；blocked 仍默认开（`SXPL_AST_BLOCKED=0` 关）。双缓冲版本未做。
- **SXPL IR 接入运行时（部分）**：`Autograd` 增加 `SXPL_IR_DUMP=1` 运行时 op trace，`train_step` 导出 `scratch_lt/sxpl_ir/trace.json`；`analyze_trace.py` 实测 388 ops（add 209 / scale 80 / gate_residual 64 / mul_rows 17 / curv_add 16 / sigmoid 2），可融合链只剩 1 条 → 现有融合已覆盖主要 elementwise 链。未实现 IR→代码生成。
- **TileLang 源码**：已克隆 `tilelang_src`（含 TVM 子模块），构建尚未启动/未完成。
- **TileLang 源码构建进展**：已克隆 `scratch_lt/tilelang_src`；cmake 配置成功（`-G "Visual Studio 18 2026" -A x64 -DUSE_ROCM=C:/rocm -DUSE_LLVM=OFF -DUSE_Z3=OFF`，输出 `ROCM Backend is enabled`）；首次编译在 TVM `random_engine.h` 撞 MSVC C2091（`std::random_device()()`），已本地补丁为局部变量写法并重启 Release 编译（日志 `scratch_lt/tl_build.log`）。

## 9. 本轮追加（2027-01-01 23:03）：TileLang ROCm 源码构建打通

- **链接**：`tvm_objs.lib` 超 4GB 触发 `LNK1248`（MSVC lib.exe 上限）。`llvm-lib` 手工归档可行但 MSBuild 仍会重建；最终绕过：`tvm.vcxproj` / `tvm_compiler.vcxproj` 链接时本就以 `<Object Include>` 直接吃 535/609 个 obj，不走 `tvm_objs.lib`，删掉两者对 `tvm_objs.vcxproj` 的 `ProjectReference` 后分别构建 `--target tvm/tvm`、`--target tvm/tvm_compiler`，产出 `lib/Release/tvm.dll` 与 `lib/tvm_compiler.dll`（39MB）。
- **接入**：用 `build_tl/lib` 的 `tvm_compiler.dll`、`tvm_runtime.dll`、`tvm_ffi.dll` 与 4 个 cp314 pyd 覆盖 `scratch_lt/tilelang_py/tilelang/lib/`（旧 lib 备份 `lib_wheel_bak`）。
- **编译门禁**：clang 21 + MSVC 14.51 头文件冲突，内核编译需 `-D_CMATH_=1 -D_COMPLEX_=1`（与 `scripts/build.ps1` 同款绕法）；主机侧 clang-cl 链接需 MSVC `INCLUDE/LIB` 环境变量。
- **设备坑**：本机 HIP 设备 0 是核显 gfx1036，设备 1 才是 RX 7900 XT（gfx1100）；gfx1100 kernel 在设备 0 报 `209 no kernel image is available`。环境内 torch 是 2.16.0+cpu，绕过 torch 适配器用 `tvm_ffi.load_module(executable.so)` + `tvm.runtime.empty(..., tvm.device("rocm",1))` 执行。
- **结果**：`smoke3.py` `COMPILE_OK 2.44s`（生成含 gfx1100 hsaco 的 `executable.so`）；`smoke5.py` `RUN_OK [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]`。TileLang 门禁解除，下一步是把 RPU 前向写成 TileLang kernel 与手写 `k_*` 做 A/B（需避开占显存的训练进程）。
- **RPU 前向 A/B（2027-01-01 23:20，`scratch_lt/tilelang_rpu/ab/RESULT.md`）**：真实形状 M=8192/D=768、E=294912/DC=64，BF16；手写 HIP 逐字复制 vs TileLang：gate_residual 0.0580→0.0305ms（1.90×）、delta_lerp 0.0541→0.0351ms（1.54×）、curv_add 0.1095→0.1040ms（1.05×），三者在 6.29M/6.29M/18.87M 元素上全部逐位一致（mismatch=0）。换算 step 级：gate_residual 64 次 + curv_add 16 次 ≈ 1.85ms/step，仅占 ~0.17%（elementwise 占比小）；delta_lerp 当前 FAST_SLOW=1 不走。要更大收益需 TileLang 化重 kernel（rational/AST SpMM/GEMM 融合）并接入 C++ 训练路径。

## 10. TileLang codegen 接入 C++ 训练路径（2027-01-01 23:45，默认开启）

- 新增 `kernels/tilelang_gen/tilelang_gen_kernels.hip`：TileLang 生成的 `gate_residual_kernel`、`curv_add_kernel` 与 rational 前向模板（`tl_rat_fwd_kernel<C,G,BLOCKS>`），配套 `sxpl_launch_tl_*` 与手写回退；`scripts/build.ps1` 的 `hipObjs` 已加入该目标，`include/core/hip_kernel_api.h` 加声明。
- `HipBackend` 默认开启：`SXPL_TILELANG=0` 关闭全部 TileLang 路径；`SXPL_TILELANG_RAT=0` 单独关闭 rational 前向（保留 elementwise）。
- rational 前向 A/B（`scratch_lt/tilelang_rpu/ab/bench_rat_{hip,tl}.py`）：rat_sx(8192,768,G24) 0.0855→0.0768ms（1.11×）、rat_sxA(8192,2048,G64) 0.2007→0.1213ms（1.65×）、rat_ev(32768,640,G20) 0.2380→0.2212ms（1.08×）。
- **数值口径说明（单独汇报）**：elementwise 两个 kernel 与手写**逐位一致**；rational 前向用 `1/sqrtf` 替代手写的 `rsqrtf`，导致约 0.01% 元素差 1 个 bf16 ULP（maxdiff 0.03125），非逐位一致。P0 25/25、model_gates 通过；20 步训练 loss 差异在训练固有噪声内（同配置重跑也有 1e-4 抖动）。若要求严格逐位热启动一致，用 `SXPL_TILELANG_RAT=0`。
- **端到端 20 步 A/B**（从 ckpt_step17500，同配置，取 18 步中位数）：全开 step **1035.95ms**（fwd 332.8ms） vs 全关 **1047.65ms**（fwd 339.7ms）→ **-11.7ms/step（1.12%）**，fwd -6.9ms（2.03%）。VRAM 13.53GB 不变。
- 尚未做：rational 反向（手写 0.096–0.393ms/次，含共享内存规约与原子加）、AST SpMM（3 kernel 合计 3.65ms/chunk ≈ 58ms/step）、GEMM 融合（rocBLAS 解表已占 527ms/step）。
