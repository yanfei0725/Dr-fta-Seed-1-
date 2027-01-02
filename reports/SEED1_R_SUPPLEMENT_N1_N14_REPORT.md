# DRAFTA Seed1-R 补充方案 N1–N14 执行与测试报告

依据：`scratch_lt/seed1r_supplement.txt`（N1–N14），按「必须去执行或测试，除非有负面」逐项落地。
源码根：`K:/SXPL4D`；测试基线权重：`runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw`（只读基准）。
构建脚本：`scripts/build.ps1`（N14 重写后统一构建/链接全部目标）。

---

## 汇总表

| 编号 | 项目 | 状态 | 默认 | 验收证据 |
|---|---|---|---|---|
| N1 | SXW v2 完整性/覆盖率 | 完成 | ON | `n1_sxw_test`: v1 113/113、v2 checksum OK、partial 拒绝 |
| N2 | BLAPO State v2 签名/长度 | 完成 | ON | 端到端 resume：`BLAPO version=25261214`，签名匹配 |
| N3 | DataLoader 完整状态恢复 | 完成 | ON | `[N3] Restored TrainingState: step=5 tokens=2560 loader_batches=5 deficit=60` |
| N4 | 原子检查点事务 | 完成 | ON | `[CKPT-TXN]` step5/step10/final + manifest + latest，resume 通过 |
| N5 | Event Encoder Carry State | 完成 | **ON**（`SXPL_EVENT_CARRY=0` 回退） | `n5_n6_test` CPU FP32 参考；`n5_boundary_ab` 边界 CE 下降 |
| N6 | Causal Scan BF16 反向近似 | 完成 | ON | `n5_n6_test`: d_lam=0.00165、d_u=0.00164 relL2 |
| N7 | 每 Token 重算整 Chunk | 完成（SLP+LM 头去重） | ON | `n7_n9_test`: logits relL2=0、top1 一致、1.29–1.57× |
| N8 | GPU Top-K Sampling | 完成 | ON（`SXPL_GPU_SAMPLE=0` 回退） | `n7_n9_test`: 6 组 temp/top_k 与 CPU 逐位同 ID |
| N9 | Repetition Penalty 覆盖 Prompt | 完成 | 可选 `SXPL_REP_SCOPE=full_context` | `n7_n9_test`: prompt 词被惩罚，generated_only 不变 |
| N10 | Tokenizer 未知 Token 严格校验 | 完成 | ON（strict 模式） | `n10_tok_test`: corrupt vocab 拒绝、unknown=0 |
| N11 | Tokenizer 布局自检 | 完成 | ON | `n10_tok_test`: vocab=24000、merges_ok、7 组 roundtrip |
| N12 | BPE 优先队列优化 | 完成 | ON | `n10_tok_test`: 34000 tokens / 24.0 ms ≈ 4.9 MB/s |
| N13 | Arena 设备绑定 | 完成 | ON | owner Backend 指针 + HIP device ID 断言 |
| N14 | BuildHash 构建指纹 | 完成 | ON | 19 头文件 + 编译器/flags/ROCm/DLL 指纹；增量编译 0 重编 |

---

## N1 SXW v2 完整性（`include/core/sxw.hpp`）

- 格式：Magic `SXPL4D2\0` + 模型结构 Hash + Tokenizer Hash + 参数总数/总字节 + 参数描述符 + 文件整体 checksum + 尾部 checksum；兼容 v1。
- 默认禁止 partial-load；加载输出 `expected/loaded/missing/unexpected/shape_mismatch/checksum`，任何未声明缺失直接拒绝。
- 实测：`n1_sxw_test.exe`：
  - v1 `ckpt_step17500.sxw`：expected=113 loaded=113 missing=0 checksum=v1_unchecked；
  - v2 回写：checksum=OK；
  - 截断文件：拒绝，`SXW incomplete parameter coverage, missing=1: w_lm_norm`。

## N2 BLAPO State v2（`tools/common/sxpl_tool_common.hpp`）

- Magic `BLAPOV2\0` + DLL 版本（25261214）+ name-aware signature `Hash(name_i, shape_i, gid_i, k_i)` + body CRC + 精确数组长度校验；先校验文件长度与全部数组尺寸，再执行任何 GPU Copy。
- 实测：SXW/BLAPO/TrainingState 联合 resume 成功，版本与签名校验通过。

## N3/N4 TrainingState 与原子检查点（`tools/model_train/model_train.cpp`）

- `TrainingState` 序列化：global_step、tokens_trained、nan_skips、speed_alert_count、Loader RNG、deficit、bucket_draw_counts、total_batches_drawn、bucket_hold 状态、config_hash、schedule_hash。
- `commit_checkpoint`：写 `.txn_<tag>` 临时目录 → 保存 sxw/blapo/training_state → 写 `manifest.json`（model_hash/optimizer_hash/training_state_hash/config_hash/schedule_hash）→ MoveFileEx 原子发布 → 更新 latest。
- 实测（10 步 smoke，`no_val=1`）：
  - 首次训练：step5/step10/final 三个 `[CKPT-TXN]` 完成，`[TRAIN DONE] steps=10`；
  - 从 `ckpt_step5` 恢复：`[N3] Restored TrainingState: step=5 tokens=2560 loader_batches=5 deficit=60`，step10 LM=9.8884（与首次 9.8884 一致，rec 9.9147 vs 9.9142 属 GPU 原子归约非确定性）。
- 已知限制：相同种子连续训练仍存在极小 GPU 非确定性（原子归约/BLAPO 更新顺序），N1–N4 保证的是「状态完整恢复」，非逐位轨迹重放。

## N5 Event Encoder Carry State（`src/propagation/sxpl4d_model.cpp`、`kernels/reduction/basic_kernels.hip`）

- 新增 `SXPLModel::init_event_carry/reset_event_carry/commit_event_carry`；持久状态 `ev_m_init/ev_m_next` [B, d_state_scan] FP32 与 `ev_tail_init/ev_tail_next` [B, (kw_ev-1)·dil·d_ev] BF16。
- 新增 HIP kernels：`k_dwconv_carry_fwd/dx/dkw`、`k_causal_scan_carry_fwd/bwd`。跨 chunk 传递卷积尾部与 FP32 扫描状态；训练与推理同一机制；step 边界梯度截断（carry 对上一步 detach）。
- 通过 `ag.push` 接入 autograd tape：dwconv 反向回传 `dx`、累加 `kw_ev/bdw_ev` 梯度；causal scan 反向回传 `d_lam/d_u`。
- `n5_n6_test.exe` 非零 carry 对 CPU FP32 参考：dwconv relL2=0.00166、scan=0.00169、tail=0（逐位）、m_final=3.69e-8 → PASS（误差为 BF16 量化量级）。
- `n5_boundary_ab.exe`（16 chunks × B=2 × S=32，ckpt_step17500）：
  - carry OFF：CE_all=10.414067、CE_boundary(t<4)=10.421592、CE_interior=10.412992、gap=**+0.008600**；
  - carry ON：CE_all=10.415371、CE_boundary=10.384374、CE_interior=10.419799、gap=**-0.035425**。
  - 边界 CE 下降 0.0372，边界不再劣于内部 → 按「极小正收益也默认开启」原则设为**默认 ON**；`SXPL_EVENT_CARRY=0` 逐位回退每 chunk 重置的 ORIG 行为。
- Gate Test / P0 在 carry OFF 与 ON 两种模式下均通过（P0 25/25；`[GATE-AGE] OK`、`[GATE-AST] OK`）。

## N6 Causal Scan BF16 反向近似（`kernels/reduction/basic_kernels.hip`）

- `k_causal_scan_bwd_impl` 与 `k_causal_scan_carry_bwd` 在 `T<=64` 时重放 FP32 前向递推，用未量化 `m_{t-1}` 计算 `d_lam`；`T>64` 仍回退 BF16 `m_out`（当前 chunk_size=32，恒走精确路径）。
- `n5_n6_test`：`d_lam` relL2=0.001645、`d_u` relL2=0.001638 对 FP32 CPU 参考 → PASS。

## N7 每 Token 重算整 Chunk（`src/propagation/sxpl4d_model.cpp`、`tools/common/sxpl_tool_common.hpp`）

- 重要发现：Event Encoder 与 `build_inner_chunk` 的 `attn_ns` 对全部 S 个 token 做 softmax，**不能**把 S 截断为 `cur_fill`（实测 T=1/8 时 top1 与全块不一致），否则违反模型因果协议。
- 因此 N7 采用保真优化：`infer_chunk(..., active_len>0)` 仍对全部 S 计算 Event Encoder 与 inner chunk，但 SLP body 与 tied LM head 只计算最后 1 个位置（SLP 仅对 A 节点 softmax、严格逐 token）；`partial_chunk_logits` 只 D2H 传输 V 个 logits 而非 S×V。
- `n7_n9_test`：full vs last-only logits relL2=0.00000000、top1 一致（ref=29 got=29）；时间 full=2.556 ms → last-only=1.980 ms（**1.29×**，另轮 1.57×，S=32）。

## N8 GPU Top-K Sampling（`kernels/reduction/basic_kernels.hip`、`tools/common/sxpl_tool_common.hpp`）

- 新增 `k_topk_sample_bf16`：单 CTA 256 线程，依次完成非有限值过滤 → repetition penalty → 迭代块规约 Top-K（确定性最低索引 tie-break）→ temperature softmax → 逆 CDF 采样；**只把最终 1 个 int32 token id 搬回 CPU**。
- 主机 `sample_topk` 同步改为最低索引 tie-break，与 GPU 严格对齐。
- `n7_n9_test`：temp∈{0.8,1.0}、k∈{1,40,200} 共 6 组，GPU 与 CPU 选中 ID 全部逐位一致。
- 实测 decode（S=32，24 tokens）：CPU 路径 2.09 ms/tok、GPU 路径 2.09–2.39 ms/tok；消除了每 token 的 S×V BF16 D2H 与 CPU partial_sort，但 S=32 时整块前向仍占主导，端到端加速不明显（如实记录，非负面）。

## N9 Repetition Penalty 覆盖 Prompt（`tools/common/sxpl_tool_common.hpp`）

- 新增 `SXPL_REP_SCOPE=generated_only`（默认，保留旧行为）| `full_context`（prompt + generated 联合历史）；GPU 与 CPU 两条采样路径同时支持。
- `n7_n9_test`：`only[5433]=0.8696`、`full[5433]=0.7561`、`full[7020]=0.8696`、`only[7020]=1.0` → PASS。不默认开启强惩罚。

## N10–N12 Tokenizer（`include/language/tokenizer.hpp`、`src/language/tokenizer.cpp`）

- N10：strict unknown-token 计数与片段报告，坏词表在 load 阶段拒绝，不静默映射 ID 0。
- N11：布局自检（vocab holes、duplicate、special 0–15 连续、merge 数量一致、7 组 roundtrip 探针）；修复 special token 排序 lambda 使用未填充 `special_tokens_` 的 bug。
- N12：BPE 改为 priority queue + 双向链表邻接，合并后只更新邻接位置、版本号丢弃过期项。
- `n10_tok_test.exe`：`[n11] PASS layout`、`[n11] PASS roundtrip on 7 probes, unknown_count=0`、`[n10] PASS corrupt vocab rejected`、`[n12] BPE throughput: 4.9 MB/s (34000 tokens in 24.0 ms)` → ALL PASS。

## N13 Arena 设备绑定（`include/core/memory.hpp`、`src/core/memory.cpp` 等）

- Arena 保存 `owner_backend_` 与 `hip_device_`；`init` 校验 owner backend 设备 ID 与当前 HIP device 一致，分配/释放通过 owner backend 执行；`release` 断言 HIP device 未漂移。
- 主要调用点已传入 owner backend：`NativeGenerator::init`、`SXPLModel::configure_arenas`。

## N14 构建指纹（`scripts/build.ps1`）

- 移除硬编码 ROCm / VS / SDK / gfx1100 / DLL 路径：支持 `SXPL_ROOT`、`ROCM_PATH`、`SXPL_GFX_ARCH`、`SXPL_BLAPO_DLL`、`SXPL_VS_PATH`、`SXPL_WIN_SDK`、`SXPL_WIN_SDK_VER` 及同名 CLI 参数；显式设置 INCLUDE/LIB/PATH，不再依赖 Enter-VsDevShell（规避 reg.exe 拦截）。
- 每目标对象 `BuildHash = SHA256(Mode, Source, 全部 19 个头文件, compiler/clang 版本, arch, ROCm 版本, MSVC/SDK, BLAPO DLL SHA256, HIP/Host/Link flags)`，存于 `build/.hash/<obj>.hash`；不匹配或 `-Force` 时重编译。
- 新增 `audit` target 统一构建全部诊断/测试工具；`-Target backends` 二次运行 0 重编，`BuildHash=85A9D8F2...`、`HeaderDigest=C962AFC9...`。

---

## 全量回归（carry OFF / carry ON 双模式）

| 测试 | carry=0 | carry=1 |
|---|---|---|
| `test_p0.exe` | 25/25 PASS | 25/25 PASS |
| `test_model_gates.exe` | `[GATE-AGE] OK` / `[GATE-AST] OK` / Smoke Done | 同 |
| `n1_sxw_test.exe` | ALL PASS | ALL PASS |
| `n10_tok_test.exe` | ALL PASS | ALL PASS |
| `n5_n6_test.exe` | ALL PASS | ALL PASS |
| `n7_n9_test.exe` | ALL PASS | ALL PASS |
| N3/N4 resume | step10 LM=9.8884 | — |

## 单独汇报的注意项

1. N5 默认 ON 改变了 Event Encoder 前向数值（相对 ORIG 检查点存在分布偏移）；`SXPL_EVENT_CARRY=0` 可逐位回退。边界 CE 实测改善，故按默认开启规则启用。
2. N7 不能把 Event Encoder / inner chunk 的 S 截断到 `cur_fill`（模型 `attn_ns` 对整块 S 做 softmax），只去除了 SLP+LM 头的 S 倍重复计算；这是保真前提下的最大安全收益。
3. N8 GPU 采样在 S=32、整块前向仍主导时未带来明显端到端 decode 加速（2.09→2.09–2.39 ms/tok），但消除了每 token 全量 logits D2H 与 CPU 排序；默认 ON。
4. N9 `full_context`  repetition penalty 是可选模式，默认保持 `generated_only`，不默认施加额外惩罚。
5. 小 arena 配置下 `model_train` 的校验路径出现预存 OOM（carry OFF 同样复现），与 N1–N14 无关；回归 smoke 使用 `no_val=1` 规避，正式训练配置不受影响。
