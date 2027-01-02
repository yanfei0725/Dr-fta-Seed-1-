# DRAFTA Seed1-R E5：Kernel / BLAPO / 反向传播数值与性能验证报告

日期：2027-01-02。基线权重：`runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw`（只读，44,796,337 参数）。
本阶段遵循 E0–E4 纪律：单变量验证、数值回归优先、不启动正式长训练、不推送。

---

## E5-1 Rational Kernel 数值统一与 FP32 参考回归

新增共享设备数学头 `kernels/rational/rational_math.h`，统一手写 HIP 与 TileLang codegen 的：
输入归一化 `1/sqrt(1+u²)`、Chebyshev 4 阶递推、分母下界 `den_floor`、稳定 softplus `max(q,0)+log1p(exp(-|q|))`、稳定 sigmoid、IEEE 倒数 `__frcp_rn`、BF16 RNE 转换（沿用 `kutil.h`）。
两个 kernel 文件均改为引用该头；新增 `sxpl_launch_rational_bwd_variant` 供 opt/base 反向显式切换。

工具：`tools/pos_audit/e5_rational_unify_test.cpp`，输出 `build/e5_rational_unify_test.out`。

| 组 | 手写 vs TileLang | vs FP64 参考 relL2 | 分母下界 | bwd_opt vs bwd_base (`du` relL2) |
|---|---|---|---|---|
| normal_768 (M=128) | 0/98304 差（逐位） | 3.14e-6 | 0.119 ≥ 1e-3 PASS | 5.51e-6 |
| extreme_u (±1e4) | 0/98304 | 1.20e-7 | 0.073 ≥ 1e-3 PASS | 3.55e-9 |
| extreme_Qpos (+100) | 0/98304 | 3.89e-6 | 100.001 PASS | 0 |
| extreme_Qneg (-100) | 0/98304 | 3.19e-5 | 0.001 PASS | 0 |
| floor_boundary (1e-6, Q=-50) | 0/98304 | 2.38e-5 | 1e-6 PASS | **3.77e-2（见风险）** |
| normal_640 / normal_2048 | 0/40960、0/131072 | 1.56e-6 / 1.60e-5 | PASS | ≤1.32e-5 |
| TileLang 专用形状 8192×768 | 0/6291456 | 1.95e-6 | PASS | — |

8 步连续传播（稳定衰减 0.25、裁剪 ±8）：手写与 TileLang 逐位一致，vs FP64 relL2=5.90e-6。
回归：`test_p0` 25/25、`test_model_gates`（`[GATE-AGE] OK`、`[GATE-AST] OK`、SXW v2 113/113）。

**边界风险（单独汇报）**：当 `den_floor=1e-6` 且 `Q≈-50`（分母贴近 1e-6、1/den≈1e6）时，`bwd_opt` 的 `__frcp_rn` 与 `bwd_base` 的除法在梯度上放大到 3.77% relL2。正常训练 `min_den≈0.05–0.3`，不触发；按默认开启规则保留 `bwd_opt`，记录该极端边界。

---

## E5-2 BLAPO 参数组诊断与优化器数值测试

工具：`e5_blapo_synth_test.cpp`（合成数值）与 `e5_blapo_group_diag.cpp`（真实模型 7 组）。

### 优化器数值（合成 6 组）

- **Δw_BLAPO vs CPU reference**（20 步 LargeINE）：6 组 `max_abs ≤ 1.30e-8`、`relL2 ≤ 6.88e-8`，PASS。
- **组隔离**：仅将 gid=2 的 LR 置 0，其余 5 组逐位不变、gid=2 全量变化，PASS（无串组）。
- **BF16 shadow refresh**：`refresh_bf16_shadows == f2bf(w_f32)` 0/4096 不一致，PASS；时序正确（先 `opt.step()` 再 refresh）。
- **BF16 量化吞掉小更新**（合成）：0.061%–0.650% 元素 `|Δw| < 0.5 ULP(w)`。
- **状态恢复**：`import_state` 后逐数组导出比对全部 0 差异；同一 live optimizer 自导入后继续 13 步逐位一致（`self` PASS）；重建 optimizer 后无导入 25 步与单次连续 25 步逐位一致（`ctrl` PASS）。

### 真实模型 7 组诊断（`ckpt_step17500`，B=8，2 chunks，真实训练数据，2 步平均）

| 组 | 参数数 | numel | grad_L2 | dw_L2 | dw/\|w\| | BF16 吞掉 | BLAPO gid |
|---|---:|---:|---:|---:|---:|---:|---|
| Embedding | 2 | 49,152,000 | 7.58 | 7.48e-1 | 2.70e-3 | 27.97% | 0 |
| Rational_SXPL (`rat_*`) | 64 | 39,664 | 5.98 | 5.58e-2 | 7.92e-4 | 43.11% | 4 |
| AGE | 8 | 394,242 | 2.03e-3 | 3.48e-2 | 2.17e-3 | 33.73% | 1,4 |
| AST | 28 | 358,352 | **0** | **0** | 0 | 50.00% | 1,4 |
| State_Anchor | 64 | 27,236,688 | 6.82e-1 | 5.65e-2 | 2.14e-4 | 49.30% | 1,4 |
| SLP_Output | 22 | 8,203,776 | 1.04e+1 | 1.62e-1 | 9.59e-4 | 30.70% | 3,4 |
| Other_Aux | 38 | 4,207,952 | 1.93e+1 | 1.66e-1 | 1.38e-3 | 34.66% | 2,4,5 |

关键结论：
1. **AST 组在 LM-only 下梯度与更新全零**，与 P4/P5 及 E2 证据链一致；E2 D-AST 的 score-function 梯度量级仅 ~1e-5，不足以驱动拓扑学习。
2. **AGE 梯度极小（2.03e-3）但相对更新 2.17e-3**，BLAPO 自适应尺度确实放大了 AGE 更新，未被 BF16 吞掉；问题在信用分配质量，不在优化器步长。
3. **7 组未对应 7 个独立 BLAPO gid**（gid 1/4 混用 AGE/AST/State/Rational，gid 3 含 SLP，gid 2/5 含 event_enc）。主方案建议的 7 组独立超参管理尚未落实；在修好梯度通路前不应直接调 LR。
4. **真实权重 BF16 吞掉比例 28%–49%**，显著高于合成测试；小尺度 rational 参数（half_ulp≈4.5e-4）最易受影响。

### 已修复与已确认限制

- 修复：将 BLAPO `d_coef_`（每 block 2 float）与 `d_S_partial_`（G×W）纳入 `StateSnapshot` 导出/导入，并扩展 N2 `BLAPOV2` 磁盘序列化（`tools/common/sxpl_tool_common.hpp`），旧 v2 文件无扩展字段时补零并打印兼容提示。
- **限制（单独汇报）**：跨进程/重建 optimizer 的 `import_state` 仍非逐位一致（13 步后 `max_abs=1.1485e-2`），而 `self`-import 与重建无导入均逐位一致，说明 `blapo_ffi.dll` 内部存在 wrapper 未导出的状态。N2/N3/N4 保证状态字段完整恢复与近似轨迹，不保证跨进程逐位重放。
- **诊断工具异常（待查）**：`e5_blapo_group_diag` 中 `train_step` 的 `out.loss_lm` 读数 0、top1=0，但同一输入 `eval_loss` 为 6.535、top1=0.109，且 LM=0 对照使所有梯度归零（证明梯度确实来自 LM CE）。该异常只影响该工具的 loss 汇总显示，不影响梯度/更新统计，也不影响 `sxpl_train` 已验证的日志路径；后续需单独排查 `read_losses` 打包读取。

---

## E5-3 精确状态边界与选择性精确反向（Selective Exact BP）

工具：`e5_state_boundary_audit.cpp`（每配置独立进程，因 `SXPL_BANK_BPTT`/`SXPL_BANK_G2` 为首次调用缓存；B=8，4 chunks，seg ∈ {1,2,4}，bank ∈ {0,1}）。梯度以 `seg=1, bank=0`（全长精确 BPTT）为参考。

| 配置 | 全梯度 cosine | 全梯度 relL2 | `v_split` grad L2 | peak_outer act/grad | peak_inner act/grad |
|---|---:|---:|---:|---:|---:|
| seg=1 bank=0（精确全长） | 1.000000 | 0 | ~1e-3 | 50/76 MB | 172/401 MB |
| seg=2 bank=0（截断） | 0.936361 | 0.392249 | 0 | 89/147 MB | 345/401 MB |
| seg=2 bank=1（选择性 bank tape） | 0.936361 | 0.392249 | 8.7e-4 | 89/147 MB | 345/401 MB |
| seg=4 bank=0（截断） | 0.810430 | 0.766563 | 1.07e-3 | 167/288 MB | 690/401 MB |
| seg=4 bank=1（选择性 bank tape） | 0.810430 | 0.766563 | 1.07e-3 | 167/288 MB | 690/401 MB |

结论：
- T-BPTT 截断确实造成显著梯度损失：seg=2 丢 39%、seg=4 丢 77% 的梯度范数一致性。
- 现有 B4 `SXPL_BANK_BPTT=1` 只保留 G3 双 bank 状态链，能恢复被 seg=2 截断的 `v_split` 跨段梯度（0→8.7e-4）且不增加 arena 峰值，是**最小可行的选择性精确反向**；但不改变全梯度方向，也不覆盖 `pos/z/active_idx` 桥接链。
- 因此主方案"逐步替换截断 BPTT"尚未完成：下一步应把 `pos/z` 轻量状态链纳入选择性 tape，再评估是否扩展到 active_idx/anchor，而不要直接把 16 chunk 全连成完整图。

---

## E5-4 Kernel Fusion 单单元 A/B

工具：复用 `e5_state_boundary_audit.exe`（`SXPL_LAUNCH_COUNT=1`，seg=2，bank=0），逐个关闭默认开启单元测 kernel/GEMM launch 与 step 时间。驱动与数据：`scratch_lt/e5_state_boundary/e5_fusion_ab.py`、`.json`、`.out`。

| 消融 | Δkernels | ΔGEMMs | Δstep_ms（单轮） | 判定 |
|---|---:|---:|---:|---|
| base | 1639 | 717 | 0 | — |
| `SXPL_AST_BLOCKED_V3=0` | 0 | 0 | +22.8 | v3 正收益，保留默认 ON |
| `SXPL_AST_BLOCKED=0` | 0 | 0 | +21.8 | blocked SpMM 正收益，保留默认 ON |
| `SXPL_DAST=0` | -32 | 0 | +27.1 | D-AST 保留默认 ON（速度差在噪声内，架构必需） |
| `SXPL_DAR=0` | **-146** | **-74** | -27.6 | DAR 成本明确，保留默认 ON（AGE 梯度闭环必需） |
| `SXPL_EVENT_CARRY=0` | -6 | 0 | -32.5 | N5 边界 CE 改善，保留默认 ON |
| `SXPL_TILELANG_RAT=0` | 0 | 0 | -33.6 | 见下 |
| `SXPL_TILELANG=0` | 0 | 0 | -29.4 | 见下 |
| `SXPL_RAT_BWD_OPT=0` | 0 | 0 | -19.4 | 见下 |
| `SXPL_GEMM_SOL=0` | 0 | 0 | -9.6 | 见下 |
| `SXPL_STABLE_MODE=0` | +10 | 0 | -8.4 | 见下 |

**数据质量说明**：上表为单轮测量，step 时间受 GPU 时钟/缓存波动影响约 ±20 ms；kernel/GEMM launch 数为确定性精确值。多轮中位数复测驱动因沙箱安全策略拦截未能完成，因此时间差仅作定性参考，不能视为严格性能结论。此前专项基准（rocBLAS 解表 -31.3%、rational bwd opt 9–12%、TileLang 专项）与本次单轮方向相反，需在安全策略允许后以中位数复测定案。

按既定"默认开启极小正收益"规则，以上单元维持默认 ON；E4 CFD 因留出泛化失败维持默认 OFF；N9 `full_context` 因副作用维持默认 OFF。

---

## 总体判定与下一步

- **已闭合**：E5-1 数值统一（逐位一致）、E5-2 优化器数值与 7 组诊断（含 coef/S_partial 状态扩展）、E5-3 精确状态边界审计与选择性精确反向验证、E5-4 单单元 launch/时间 A/B。
- **负面/限制项**：BLAPO DLL 内部状态不可跨进程逐位恢复；AST 组 LM-only 梯度全零；seg=2/4 截断丢失 39%/77% 梯度一致性，bank tape 仅恢复局部状态链；`e5_blapo_group_diag` 的 `train_step` loss 汇总显示异常待查；E5-4 时间 A/B 需中位数复测。
- **下一步（E6 之前）**：补齐 `pos/z` 轻量状态链的选择性精确反向并做同样审计；排查 `read_losses` 显示异常；完成 E5-4 多轮中位数复测。随后才能进入 E6 整合版训练与 `Seed1-R-Continue` / `Seed1-R-FromScratch` 公平对照。
