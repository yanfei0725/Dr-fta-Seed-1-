# DRAFTA Seed1-R / CSMPS R0：冻结基线与全量诊断报告

- 日期：2027-01-02
- 方案依据：`scratch_lt/seed1r_csmps_plan.txt`《我建议把这次工作正式定义为 DRAFTA Seed1-R：能力恢复与机制修复计划》
- 范围：**严格只读**。不更新权重、不调用 BLAPO / 优化器 / `refresh_bf16_shadows`、不修改模型架构与训练配置、不启动长程训练。
- 基准权重：`runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw`（SXW v1，113 个参数张量，44,796,337 参数，`step=17500`）
- 全参数 FP32 主权重位哈希：`7181428486261327058`；全部 7 个 R0 工具进程前后逐位一致，`READONLY_OK`。
- 工具：`tools/pos_audit/r0_frozen_audit.cpp`（`meta/grad/gen/mem/vram/vram_small`）、`e1_route_stats.cpp`、`e2_ast_stats.cpp`、`p5_causal_routing.cpp`
- 原始数据：`scratch_lt/r0_{meta,grad,gen,mem,vram,vram_small,causal,e1_route,e2_ast}.json`

---

## 0. 冻结基线清单

| 项 | 冻结值 |
|---|---|
| Checkpoint | `ckpt_step17500.sxw`（只读基准）；BLAPO State `ckpt_step17500.blapo`（仅记录，不恢复、不更新） |
| Tokenizer | `tokenizer/sxpl_bpe.txt`，FNV-1a `7969610617854613213` |
| 训练/验证数据版本 | `data/schedule_train_dlg25.tsv` `10871390133116504505`；`data/schedule_val.tsv` `12100137522539529611` |
| 架构常量 | `V=24000`、`token_width=1024`、`state_width=768`、`n_base=512`、`active_nodes=128`、`k_geom=8`、`k_struct=4`、`chunk_size=32`、`prop_iters=4`、`max_context=2048` |
| 默认开关 | `SXPL_EVENT_CARRY=1`、`SXPL_DAR=1`、`SXPL_DAST=1`、`SXPL_STABLE_MODE=1`、`SXPL_TILELANG=1`、`SXPL_TILELANG_RAT=1`、`SXPL_RAT_BWD_OPT=1`、`SXPL_AST_BLOCKED=1`、`SXPL_GEMM_SOL=1`、`SXPL_BANK_BPTT=0`、`SXPL_REP_SCOPE=generated_only` |
| 训练配置 | `B=64, n_chunks=16, L_seq=512, seg_chunks=2, eff_tok/step=32768`（主 run 日志一致） |
| BuildHash | 由 `scripts/build.ps1` 的 `Hash-Text` 管理（编译器/flags/ROCm 7.2/全部头/BLAPO DLL SHA256）；本轮 `audit` target 全量重编译 R0 工具后通过 |

---

## 1. R0 探针结果

### 1.1 AGE 梯度、选择分布、节点覆盖率

| 指标 | 冻结基线 |
|---|---|
| `w_age1` / `w_age2` 梯度（LM 目标） | `2.067e-3` / `1.174e-3`（E1 DAR 通道有效） |
| `w_age1` / `w_age2` 梯度（FACT 目标） | `4.117e-3` / `2.429e-3` |
| AGE 路由分布熵 | `6.2381`（理论最大 `ln 512 = 6.2383`，几乎完全均匀） |
| Top-A 概率质量 | `0.2565`（均匀基线 `128/512 = 0.2500`） |
| 高于均匀概率的节点覆盖率 | `252/512` |
| 事实 A/B 替换前后路由分布最大 L1 | `0.000000`（1 个与 6 个 chunk 探针均为 0） |
| Top-5 节点 | `71, 8, 34, 68, 110`，A/B 完全相同 |

**结论**：AGE 打分网络**有梯度**（E1 DAR 有效），但路由分布接近均匀、对事实替换零敏感。梯度方向与任务事实无关。

### 1.2 AST 候选边、边权、梯度

| 指标 | 冻结基线 |
|---|---|
| `w_es` / `w_xq` 梯度（LM 目标） | `9.588e-6` / `1.211e-5` |
| `w_es` / `w_xq` 梯度（FACT 目标） | `4.894e-5` / `5.144e-5` |
| `w_ef_rel` 梯度（LM / FACT） | `3.792e-5` / `2.707e-4` |
| 事实 A/B 边索引差异 | `0/4608` |
| 事实 A/B 边权 L2 差 | `0.0000` |
| 反事实边注入 logits L2 | `0.000`（当前拓扑下注入无效） |
| 答案 logit 差 `delta_A` / `delta_B` | `1.7656` / `1.7344`（两者均偏向「北京」） |

**结论**：AST 拓扑打分参数有微弱梯度，但事实替换不改变候选边与边权；边路由未承载事实条件信息。

### 1.3 事实 A/B 反事实 logits 与隐藏状态（181 token，6 chunk）

| chunk | `H_rel` | `H_nz` | `Z_rel` | `F_rel` | `act_diff` |
|---|---:|---:|---:|---:|---:|
| 1–5（事实进入前） | 0 | 0 | 0 | 0 | 0 |
| 6（事实进入并提交后） | `0.007639` | `89,173` | `0.002147` | `0.011373` | **0/128** |

- baseline 答案位置 `logit(北京)-logit(上海)`：A=`1.63672`，B=`1.62695`；两者都选「北京」，A/B 差仅 `0.00977`。
- `E2_routing`：人为替换 `act_idx` 使 logits L2 变化 `161.37`（cos `0.9527`），`delta` 变为 `0.789062` —— 证明路由本身因果控制力强，但**未被事实驱动**。
- `E3_patch_B_into_A` / `A_into_B`：所有状态注入后 logits L2 变化 `0`。

**结论**：事实差异只进入 Event Encoder / H / F / Z 数值，不进入 AGE 活动节点；对答案决策无有效贡献。与 P4/P5 结论一致，且在 N5 Event Carry 默认开启后仍成立。

### 1.4 不同目标的梯度余弦矩阵

`B=8, n_chunks=2, seg_chunks=2`，真实训练 bucket `L0_C0_S1`；采样全参数梯度约 250K 维。

| | LM | FACT | AST | AGE_ROUTE_ONLY | MEMORY_REC | STABLE_OVERFLOW |
|---|---:|---:|---:|---:|---:|---:|
| **LM** | +1.0000 | +0.2217 | -0.0503 | 0.0000 | +0.4930 | -0.0001 |
| **FACT** | +0.2217 | +1.0000 | +0.0072 | 0.0000 | +0.1803 | -0.0001 |
| **AST** | -0.0503 | +0.0072 | +1.0000 | 0.0000 | -0.0118 | +0.0001 |
| **AGE_ROUTE_ONLY** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **MEMORY_REC** | +0.4930 | +0.1803 | -0.0118 | 0.0000 | +1.0000 | -0.0001 |
| **STABLE_OVERFLOW** | -0.0001 | -0.0001 | +0.0001 | 0.0000 | -0.0001 | +1.0000 |

关键发现：
1. **LM 与 FACT 梯度余弦仅 +0.2217**：通用语言建模与事实目标监督已经部分方向偏离，不是简单权重不平衡。
2. **LM 与 AST 关系监督余弦 -0.0503**：轻度真实冲突；AST 与 FACT 近乎正交（+0.0072）。
3. **LM 与 MEMORY_REC +0.4930**：方向基本一致，存在中等程度共享。
4. **AGE_ROUTE_ONLY 全零梯度（重要实现发现）**：E1 DAR 的 `L_route` 虽被计算（`loss_route=-0.00019`），但 `route_root` 只挂载在 inner tape 的 `ctl->rRoute` 上；当 `loss_roots` 为空（无 LM/AST/rec/cons/stable/cfd 主根）时 `train_step` 不执行反向。因此路由辅助损失**没有独立梯度路径**，必须依附于至少一个主损失根。R1 设计 SoftTopK AGE 时必须给出独立可反传代理。
5. **STABLE_OVERFLOW 近零**：`stable_rmax=200` 下当前状态范数约 19–20，overflow-only 项未激活（符合 E3 设计）。

核心参数梯度（按目标，LM/FACT/AST/AGE_ONLY/MEM_REC/STABLE）：

| 参数 | LM | FACT | AST | AGE_ONLY | MEM_REC |
|---|---:|---:|---:|---:|---:|
| `w_age1` | 2.067e-3 | 4.117e-3 | 0 | 0 | 2.990e-3 |
| `w_age2` | 1.174e-3 | 2.429e-3 | 0 | 0 | 1.794e-3 |
| `w_es` | 9.588e-6 | 4.894e-5 | 0 | 0 | 2.778e-5 |
| `w_xq` | 1.211e-5 | 5.144e-5 | 0 | 0 | 3.113e-5 |
| `w_slp_out` | 5.507e+0 | 2.701e+1 | 0 | 0 | 2.313e+1 |

AGE/AST 路由参数梯度比输出投影小 3–6 个数量级；按 CSMPS D 节分类，属于「梯度非零但有效学习信号极弱」，不能只靠调权重解决。

### 1.5 生成熵、重复率、状态范数

4 个提示 × Greedy / Sampling(T=0.8, top_k=40) × 64 新 token：

| 模式 | 平均熵 | top1 概率 | 4-gram 重复率 | distinct-1 | H 范数均值 |
|---|---:|---:|---:|---:|---:|
| Greedy（4 提示） | 0.0003–0.0005 | 1.0000 | **0.9836** | **0.0156** | 19.42–20.11 |
| Sampling（4 提示） | 0.0003–0.0005 | 1.0000 | **0.9836** | **0.0156** | 19.42–20.11 |

**结论**：生成分布已完全坍缩为单点（top1≈1.0，64 步仅约 1 个 unique token）。Sampling 与 Greedy 全部逐项相同，说明不是采样参数问题，而是训练后的输出分布退化；符合 CSMPS 方案 E 节所指的低熵循环。

### 1.6 记忆检索：512 / 1K / 2K / 4K 距离

针：`小明住在北京。`（开头）→ 真实噪声填充 → 查询 `问：小明住在哪里？\n答案：`（末尾）；测末位置 `P(北京)` 与 `北京` 排名。

| 距离 | `P(北京)` | `P(上海)` | top1 token | `北京` 排名 |
|---:|---:|---:|---:|---:|
| 512 | 0.000596 | 0.000069 | 3 | 5434 |
| 1024 | 0.001245 | 0.000031 | 4989 | 5434 |
| 2048 | 0.000013 | 0.000007 | 5724 | 5434 |
| 4096 | 0.000077 | 0.000043 | 3585 | 5434 |

**结论**：四个长度全部无法检索；`P(北京)` 在 1e-5–1e-3 量级、排名 5434/24000。即使 512 token 内也失败，说明问题不是长程衰减，而是记忆写入/检索机制缺失。

### 1.7 显存：Train / Validation 峰值与小 Arena 回归

| 场景 | 配置 | 峰值 GPU 占用 | 指标 |
|---|---|---:|---|
| Train | `B=64, n_chunks=16, seg=2` | **13.520 GB**（与主 run 日志 13.53GB 一致） | `loss_lm=6.40500` |
| Validation（训练 Arena） | `B=16, n_chunks=16` | 13.520 GB（复用已分配 Arena） | `loss_lm=6.44044, top1=0.1035` |
| Validation（独立小 Arena） | `B=16, n_chunks=16`, Arena `2.43GB` | **4.719 GB**，无 OOM | `loss_lm=6.44044, top1=0.1035`（逐位等价） |

Arena 实测峰值：`peak_outer_act=751,145,472`、`peak_outer_grad=1,236,141,568`、`peak_inner_act=2,895,488,000`、`peak_inner_grad=3,370,203,648` bytes。方案 G 的「Train/Validation Arena 分离 + 小 Arena 无 OOM + 指标等价」在 C++ 层已验证；`model_train` 的验证路径仍需后续单独接入该分离 Arena（预存观察项）。

---

## 2. R0 冻结结论与 R1 入口条件

**已确认事实**：
1. 事实差异进入 Event Encoder / H / F / Z，但完全不进入 AGE、AST、Anchor 决策；事实 A/B 对答案无有效影响。
2. AGE、AST 打分参数虽有非零梯度，但量级比输出头小 3–6 个数量级，且路由分布接近均匀、事实 A/B 变化为 0。
3. 生成分布完全坍缩（top1≈1.0、rep4=0.9836），Greedy 与 Sampling 一致。
4. 512–4096 token 记忆检索全部失败，排名 5434。
5. LM/FACT 梯度余弦 +0.2217、LM/AST -0.0503，存在真实目标偏离与轻度冲突；AGE 路由辅助损失无独立反向根。
6. 显存 Train 13.52GB、独立小 Arena Validation 4.72GB 且指标逐位等价。

**未证实假设（不在 R0 下结论）**：
- SoftTopK 代理能否让 AGE 获得事实驱动的稀疏路由（R1 验证）；
- 候选边连续权重 + 反事实监督能否让事实改变答案（R1/R2 验证）；
- PCGrad 是否必要（需 R2 在配对反事实数据上重测梯度夹角后再决定）。

**R1 入口（按方案第五部分，单变量推进）**：
1. 先做 **R1-AGE**：在现有候选集合上引入 SoftTopK 可微代理 + 预算/覆盖弱约束 + 独立可反传路由根；硬 Top-A 稀疏执行不变。验证 AGE 路由随事实 A/B 改变、不出现单节点垄断、LM 不明显退化。
2. 再做 **R1-AST**：候选边连续关系权重，验证边权随事实改变与因果边界正确。
3. 最后 AGE + AST 联合。**R2 反事实条件预测** 是真正关键路径；在 R2 通过前不进入长程训练、不扩容、不同时打开七项损失。

停止条件沿用方案第六部分：CE 下降但反事实准确率不升、梯度变大但路由不变、状态差异变大但答案不改善、Needle 只在训练模板通过、验证集改善但隐藏集退化——任一出现即暂停。
