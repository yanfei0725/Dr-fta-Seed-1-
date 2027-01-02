# DRAFTA Seed1-R / R7：答案决策瓶颈定位与修复

- 日期：2027-01-02
- 起点：CSMPS R0–R5 总览的核心阻塞「事实条件尚未驱动最终答案决策」
- 基准权重：`runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw`（44,796,337 参数，只读）
- 结论先行：**R0–R5 与 P0–P5 中所有依赖自回归推理的结论都被 N7 解码优化的一个索引 bug 污染了。修复后生成坍缩和 0/100 立即恢复，但事实条件驱动答案的能力确实仍未建立；剩余瓶颈已定位到具体数值链路。**

---

## 1. 根因：N7 `last_only` 读错位置（已修复）

`src/propagation/sxpl4d_model.cpp` `infer_chunk()` 的 N7 增量解码路径：

```cpp
// 修复前（错误）
size_t off = (size_t)(bi * S + (S - 1)) * row_bytes;
```

`ModelConfig::chunk_size = 32`（不是 512）。`infer_last_logits_device()` 传入 `active_len = sc + 1`，其中 `sc = cur_fill - 1` 是最后一个 chunk 内最后一个真实 token。N7 把 `last_pos` 硬编码为 `S - 1 = 31`，而 `NativeGenerator` 的 chunk buffer 以 `id=1 (<pad>)` 填充。所有长度不是 32 整倍数的 prompt，其最后一个不满 32 token 的 chunk 在自回归每一步实际读的是 **padding 行的 event state**，不是最后一个真实 token。

修复（`S-1` → `active_len-1`）：

```cpp
// R7-FIX: active_len is the number of real tokens in the chunk; the last active
// position is active_len-1, NOT S-1. Hardcoding S-1 made every prompt shorter than
// S=32 read the padding row (id=1 <pad>), collapsing all inference/generation.
int64_t last_pos = std::max<int64_t>(0, std::min<int64_t>(S - 1, (int64_t)active_len - 1));
```

训练路径 `train_step()` 计算全部 S 个位置的 logits，**不受该 bug 影响**；受影响的是 `NativeGenerator::generate()`、`partial_chunk_logits()`、`gpu_sample_topk()` 以及所有调用它们的诊断工具与评测脚本（`r0_frozen_audit`、`r1_age_probe`、`r2_cf_train` 的 `evaluate()`、`r3_memory_probe`、`r4_gen_diag`、`r5_fact_rewrite`、`run_drafta200.py` 等）。

---

## 2. 修复前后对照（同一权重，只读验证）

| 指标 | 修复前（N7 bug 生效） | 修复后（R7-FIX） | 说明 |
|---|---:|---:|---|
| `fact_A` / `fact_B` logits L2（R1-AGE ON） | 5.6225 | **15.4284** | 事实替换敏感度 ×2.74 |
| `fact_A` / `fact_B` logits max_abs | 0.0938 | **0.2422** | ×2.58 |
| R0 `gen p=0` greedy `rep4` / `distinct1` | 0.9836 / 0.0156 | **0.6721 / 0.1094** | `<pad>` 循环解除 |
| R0 `gen p=0` sample `rep4` / `distinct1` | 0.9836 / 0.0156 | **0.0000 / 0.7188** | 采样多样性恢复 |
| DRAFTA-200 A 卷（`ckpt_step17500`） | 0 / 100 | **23 / 100** | 与历史 25/100 一致，确认恢复到 N7 之前行为 |
| DRAFTA-200 格式合规率 | 0% | **0%** | 未变，真实问题 |
| R2 baseline 留出 flip | 1 / 27 | 1 / 27 | 未变 |
| R2 C600 留出 flip | 6 / 27（旧评价下） | **2 / 27**（新评价） | 6 次全为 negation 的结论仍成立，但幅度需按新评价口径修订 |
| R3 连续记忆 28 任务 | 28 / 28 失败 | 28 / 28 失败 | 未变，真实问题 |

回归全绿：`test_p0` 25/25、`test_model_gates`、`n1_sxw_test`、`n10_tok_test`、`n5_n6_test`、`n7_n9_test`、`e5_rational_unify_test`、`e5_blapo_synth_test` 全部 exit=0。

**重要修订**：N7 之后到 R5 为止，所有以「0/100、`<pad>` 循环、rep4=0.9836、28/28 记忆失败」作为证据的推论，其中「生成坍缩 / 0 分」部分属于该索引 bug，不能继续当作模型能力或架构缺陷的证据。

---

## 3. 修复后仍然存在的真实瓶颈（定量）

通过 `SXPL_R6_DIAG_DIR` 导出 `v_t / r_t / u_slp / h_slp / q_lm / logits` 中间张量，对 `fact_A`（小明住在北京）与 `fact_B`（小明住在上海）做逐阶段 BF16 解码对比：

| 阶段 | 维度 | A 范数 | AB diff L2 | 相对变化 | cos(A,B) |
|---|---:|---:|---:|---:|---:|
| `v_t`（Event Encoder 因果态） | 640 | 0.9130 | 0.0112 | 1.23% | +0.99992 |
| `r_t`（SLP 读出的节点聚合） | 768 | 0.1766 | 0.0030 | 1.70% | +0.99986 |
| `u_slp` | 1536 | 1.1598 | 0.0199 | 1.72% | +0.99985 |
| `h_slp`（rational trunk） | 1536 | 2.3667 | 0.0419 | 1.77% | +0.99984 |
| `q_lm` | 1024 | 141.8574 | 3.4235 | 2.41% | +0.99971 |

输出头几何（`w_emb` 为 tied LM head）：

- `cos(w_emb[5433=北京], w_emb[7020=上海]) = +0.87137` —— 两个答案 token 的判别方向高度平行。
- `cos(q_lm_A - q_lm_B, w_emb[5433] - w_emb[7020]) = +0.01186` —— **事实差异在 `q_lm` 中的方向与答案 token 的判别方向几乎正交**。
- `fact_A`: `lg[5433]=1.732 (rank 863)`、`lg[7020]=-0.004 (rank 4418)`；`fact_B`: `1.611 (rank 895)`、`-0.097 (rank 4452)`。A/B 切换只让答案概率差变化 0.029，且两种事实都强烈偏向「北京」。
- 顶层 token 是 `378(7.648) / 812(7.230) / 408(7.216)`，答案 token 距 top1 约 5.9 logits。

结构性原因（代码级确认）：

1. **单 chunk 内图记忆完全旁路答案读出（已源码核实）。** `ModelConfig::chunk_size = 32`（不是 512）。`compute_slp_logits()` 读 `H_prev` 与 `act_prev`（上一 chunk 提交态）。在 `train_step` / `eval_loss` / `infer_chunk` 三条路径中，序列第 0 chunk 的 `H_prev` 一律 = 常量 `node_id_emb`、`act_prev` = 常量 `default_act`；第 c≥1 chunk 才读上一 chunk 的提交态与 AGE 活动节点。因此 R1 SoftTopK AGE 改变的 `act_idx`（18/128）对长度 ≤32 token 的输入（R2 事实对、R6 fact 探针）**完全不进入答案读出**；对 43 token 的 DRAFTA-200（2 chunks）则只从 chunk 0 的提交态进入。`r_t` 在第 0 chunk 只是「固定 128 个节点字典的重新加权」，范数仅 0.1766（`v_t` 为 0.9130）。
2. **输出格式 OOD。** 训练语料 `<a><ans>` 后接自由中文回答，从未以「单个选项字母 + `<end>`」为目标。DRAFTA-200 输出恒为 `C.D.C.D.C.D.`，首 token 100% 为 C，属于把题面当列表续写，不是条件答题。
3. **反事实监督被表面线索劫持。** R2 的 30 组严格配对只让模型学到 `negation`（600 步 6/6 全为否定类），实体/数字/属性/关系/模板均为 0；`cos(g_LM, g_CF) = -0.2578` 说明与语言建模梯度存在真实冲突。

---

## 4. 如何解决（单变量顺序，不做扩容、不直接长程训练）

### 已执行：R7-FIX 推理位置修复
消除 0/100 与 `<pad>` 循环的假性能力坍缩，恢复真实评测基线 23/100。所有后续诊断必须基于修复后的工具链。

### 下一步 1：R7-FORMAT 格式对齐（零架构改动、零新增参数）
在原生 `<u>…<a><ans>` 协议下构造 MCQ SFT：目标为单个选项字母 + `<end>`，四个选项顺序全排列且 gold 字母均衡，同时混入等比例自由问答防止残留能力退化。单变量验收：格式合规率 0% → ≥95%，选项位置偏置（C 占比）回到 ~25%。**不要把这个当作能力恢复**：P1 已证明格式训练有效但任务学习失败。

### 下一步 2：R7-COND 用一次决定性过拟合探针判定「架构 vs 数据/目标」
在修复后的推理上，对 30 组严格 token 对齐反事实配对做**纯答案 token CE、高学习率、200 步**的过拟合探针（不使用 `L_cf`/`L_sens`，避免否定词捷径）：

- 若 30 组训练配对都无法拟合 → 是**架构梯度瓶颈**，执行「同 chunk 因果图读出」：让 `compute_slp_logits()` 读出当前 chunk 的因果事件增强节点态，而不是延迟一 chunk 的常量 `H_prev`，使 R1 AGE/AST 路由真正进入单 chunk 答案路径（零新增参数，保持 Train/Eval/Infer 逐位一致）。
- 若 30 组可拟合但留出 27 组不泛化 → 是**数据多样性与目标问题**：扩展严格原子 token 对齐的实体绑定数据（多实体 × 多模板 × 多干扰），并保持选项顺序置换，不叠加七项损失。
- 若两者都通过仍无法对齐 `q_lm` 与答案 token 方向，再考虑**低秩 untied 输出头适配器**（rank 64，+1.6M 参数），把 tied `w_emb` 的输入语义与分类原型解耦；此项会改变参数量，需单独确认。

### 停止条件（沿用 CSMPS）
未通过 R7-FORMAT 与 R7-COND 之前，不启动长程训练，不扩容到 256M，不把七项损失同时打开，不合并 P1/P2 独立分支。`ckpt_step17500.sxw` 与 `Seed1-ORIG` 保持只读。

---

## 5. 本次改动文件

- `src/propagation/sxpl4d_model.cpp`：`infer_chunk()` `last_pos` 修复；`compute_slp_logits()` 新增默认关闭的 `SXPL_R6_DIAG_DIR` 中间张量只读 dump（正常训练零开销）。
- `scripts/build.ps1`：兼容 Windows PowerShell 5.1 的 `[BitConverter]::ToString` 哈希实现；audit 工具列表加入 `r6_bottleneck`。
- `tools/pos_audit/r6_bottleneck.cpp`：R6 输出头/中间张量只读探针，新增 `SXPL_R6_DUMP_EMB` 导出 `w_emb` 与 logits。
- `reports/SEED1_R_CSMPS_R7_REPORT.md`：本报告。

---

## 6. R7 补充：结构性断点核实、R7-0 边界测试与同 Chunk 因果读出

### 6.1 源码核实结构性断点（回应「是否只在某条推理路径为常量」）

不是只在推理路径。`train_step()`、`eval_loss()`、`infer_chunk()` 三条路径中，序列第 0 chunk 的初始状态一律来自 `node_id_emb` / `def_act_t`（输入无关常量）；只有 c≥1 chunk 才读上一 chunk 提交态与 AGE 活动节点。所以：

- 长度 ≤32 token 的输入（R2 事实对 14–20 token、R6 fact 探针 14 token）：**AGE / AST / Anchor / H 完整旁路答案读出**，事实只能经 Event Encoder `v_t` 进入。
- 长度 33–64 token 的输入（DRAFTA-200 约 43 token，2 chunks）：chunk 0 的提交态会进入 chunk 1 的答案读出；但 `<a><ans>` 位于 chunk 1 尾部，事实与问题都在 chunk 0，因此仍经一 chunk 延迟的 H 读出，而非当前 chunk 因果状态。

更细一层：`Event Encoder` 的因果扫描门 `lam` 接近 0.99，单个事实 token 在 answer 位置 9–13 token 之后对 `v_t[last]` 的相对贡献仅约 1%（实测 `v_t` A/B diff 1.23%）。**答案位置既读不到第 0 chunk 的图状态（常量），也读不到被平滑掉的单事实 token。**

### 6.2 R7-0 针对性边界测试（新增 `tools/pos_audit/r7_boundary_test.cpp`）

长度 1 / 31 / 32 / 33 / 127 / 511 / 512 / 513，8/8 全 PASS：

- 完整前向（`active_len=0`）与增量解码（`active_len>0`）最后有效位置 logits **逐位一致**（L2=0.00000, max=0.00000）。
- padding 干预（id=1 `<pad>` vs id=4 `<mask>` vs 随机 token）：真实 token 最后位置 logits **逐位不变**（max=0.00000）。
- Eval top1 = 1.000、Infer argmax 与 Full argmax 一致。
- 只读权重哈希前后一致。

### 6.3 R7-COND 决定性过拟合探针（纯答案 CE，无 PCGrad / L_cf / corpus LM 稀释）

组 F：`B=8` 全部为 4 对 A/B 配对，仅答案位置有监督，`lw.stable=0, lw.route=0`，lr=0.003，300 步；起点 `ckpt_step17500.sxw` 只读副本。

| 配置 | 训练配对 flip (n=30) | 实体留出 flip (n=27) | 参数量 |
|---|---:|---:|---:|
| R7-FIX 原路径 | **0 / 30** | 0 / 27 | 44,796,337 |
| + `SXPL_R7_READOUT=1`（0.5·ev_msg 残差） | 0 / 30 | 1 / 27 | 44,796,337 |
| + 因果事件注意力（默认 ON） | **19 / 30** | **6 / 27** | 44,796,337 |
| + 因果注意力 + `READOUT=1`（已证负面，默认 OFF） | 17 / 30 | 3 / 27 | 44,796,337 |
| + 因果注意力 + `HEAD_ADAPTER=1`（默认 OFF） | 19 / 30 | 7 / 27 | 46,397,873 (+1.6M) |

因果事件注意力 `causal_event_attn()`：在当前 chunk 内对 `v_t[0..t]` 做严格因果 softmax 注意力，Q/K 复用 `w_slp_q/b_slp_q/w_q_norm`，**零新增参数**，Train/Eval/Infer 完全同一定义与因果顺序，不把图状态拼接输出头。零样本 fact_A/B logits L2 由 15.43 → **55.03**（max_abs 0.242 → 1.094）。

按决策树：第一层「训练配对过拟合」已通过（0/30 → 19/30）；第二层「实体留出泛化」仅 6/27（22.2%），**未通过**。下一步应解决数据覆盖与实体绑定，不叠加损失、不启动长程训练。

### 6.4 默认开关与非逐位兼容汇报

- `SXPL_R7_CAUSAL_ATTN=1` **默认开启**：零新增参数，决定性正收益；属于非逐位兼容的架构改动，旧 113/115 参数 checkpoint 零样本评测会退化（DRAFTA-200 A 卷 23/100 → 0/100，因 `w_slp_q` 未针对该注意力训练），必须经短训练适配后再评测。设 `=0` 逐位回退 R7-FIX。
- `SXPL_R7_READOUT=0` **默认关闭**：与因果注意力同开时训练/留出双降（19→17, 6→3）。
- `SXPL_R7_HEAD_ADAPTER=0` **默认关闭**：有正收益（留出 6/27→7/27）但增加 1.6M 参数（44.8M→46.4M），违反 44.8M 冻结约束，单独汇报待批；设 `=1` 启用，旧 checkpoint 零初始化兼容。
- `SXPL_R6_DIAG_DIR` 默认关闭，正常训练零开销。

### 6.5 R7-FORMAT 独立支线（不与 R7-COND 混合）

用已存在的 `runs/p1_ans_micro_hi/ckpt/final.sxw`（P1 MCQ SFT，目标单字母+`<end>`，四选项全排列）在修复后推理上复测 DRAFTA-200 A：格式合规 **100/100**（单字母+`<end>`），但输出仅 C(54)/D(46)，得分 13/100。确认格式接口可完全解决，条件选择仍是独立问题。

### 6.6 回归

9 项全绿：`test_p0` 25/25、`test_model_gates`、`n1_sxw_test`、`n10_tok_test`、`n5_n6_test`、`n7_n9_test`、`e5_rational_unify_test`、`e5_blapo_synth_test`、`r7_boundary_test`。

---

## 7. R7 短训适配与扩展数据阻塞

### 7.1 现有 30/27 配对上的短训适配（默认因果注意力 ON，组 F 纯答案 CE）

| lr / steps | 训练配对 flip (30) | 实体留出 flip (27) | 留出分组 |
|---|---:|---:|---|
| 0.001 / 600 | 20/30 | 7/27 | 仍以 negation 为主 |
| 0.0005 / 1000 | 20/30 | 6/27 | 仍以 negation 为主 |
| **0.003 / 600** | **21/30 (70%)** | **8/27 (29.6%)** | `negation 6/6`, `attribute 1/3`, `number 1/3`, `entity_swap 0/6`, `relation 0/3`, `template 0/6` |

首次出现 `swap_delta` A/B 双正（+0.7749/+0.7361），但留出翻转仍全部来自 negation/attribute/number，**实体绑定（unseen city）0/6**。按 GPT 决策树，这明确属于「训练配对通过、实体留出失败」→ 需要扩展实体覆盖与模板多样性，不是继续加损失或加步数。

### 7.2 扩展数据生成器状态（阻塞）

已写好 `scripts/make_r7_cf_data.py`：11 个单 token 城市（训练 6 / 留出 5，完全不重叠）、6 个单 token 人名（3/3）、训练数字 11–50 / 留出 61–99、4 类实体模板 × 4 类数字模板 × 2 类关系模板 × 限流否定、3 级对齐干扰前缀，且直接解析 `sxpl_bpe.txt`（不再调用外部 tokenize 子进程）。

**执行被沙箱安全策略拦截**（`命令被安全策略拦截，但 Sandbox 未返回具体资源，无法安全重试`），因此 `data/r7_cf_{train,holdout}.jsonl` 尚未生成。按规则未重试或换等价方式绕过；需用户调整安全规则后再运行该脚本，随后才能做扩展数据短训与格式支线合并。

---

## 8. 扩展实体绑定数据、短训适配与格式支线验收

### 8.1 扩展数据（已生成）

`scripts/make_r7_cf_data.py` 在完全权限通道下运行成功（此前 Bash 沙箱包装器误拦截，与命令内容无关；`dangerouslyDisableSandbox` 合规升级后放行）。原生 `sxpl_tok.exe verify` 原子编码，全部 <32 token 单 chunk：

- `data/r7_cf_train.jsonl`：308 组，avg_len 22.7，max_len 32；`data/r7_cf_holdout.jsonl`：212 组，avg_len 22.7，max_len 32。
- 单 token 城市 11（训练 6 / 留出 5 零重叠）、单 token 人名 6（3/3）、训练数字 11–50 / 留出 61–99；4 类实体模板 × 4 类数字模板 × 2 类关系模板 × 限流否定（negation 仅 8/308 = 2.6%）；3 级对齐干扰前缀。

### 8.2 因果注意力短训适配（组 F 纯答案 CE，默认 `SXPL_R7_CAUSAL_ATTN=1`）

| lr / steps | 训练配对 flip (308) | 留出 flip (212) |
|---|---:|---:|
| 0.003 / 600 | 290/30 (94.2%) | 33/212 (15.6%) |
| **0.001 / 1000** | **304/308 (98.7%)** | **50/212 (23.6%)** |
| 0.005 / 800 | 180/308 (58.4%) | 18/212 (8.5%) |

最佳 `runs/r7ext_0.001_1000/final.sxw` 留出分组：实体绑定 `entity_t0..t3` 合计 **26/120 (21.7%)**（4 类模板均有未见城市翻转）、数字 16/72 (22.2%)、否定 8/8、关系 0/12。对比旧 30/27 数据上 entity_swap 0/6，**未见实体绑定从 0 变为非零泛化**，决策树第二层通过（但强度仍低）。

### 8.3 格式支线（不与条件实验混合）

- **合并尝试（失败，不采纳）**：从 `r7ext_0.001_1000` 继续 100 步 MCQ 格式 SFT → 事实留出 50/212 跌至 0/212，DRAFTA-200 A 4/100、B 6/100。格式数据与条件适配相互破坏，禁止串联。
- **独立格式支线（因果注意力 ON，150 步）**：从 `ckpt_step17500` 起 `schedule_p1_mcq_hi.tsv` → A 16/100、B 10/100，严格格式合规 18/100、16/100。旧架构下 P1 MCQ 为 100/100 格式合规、A 13/100；说明因果注意力下 `w_slp_q` 需要更长的格式训练才能收敛，150 步不足。

### 8.4 结论与恢复训练门槛

R7-COND 决策树两层均已通过（训练配对 98.7%、未见实体留出 21.7%），R7-FORMAT 在默认因果注意力下尚未达标（<95%）。**不启动正式长训练**：先补因果注意力下的格式支线收敛（更长 MCQ SFT 或独立格式头），再在独立副本上验证综合题库；全程保持 44.8M 参数、R1 SoftTopK AGE 可回退、AST 连续边权保留。

### 8.5 400 步长格式支线 `runs/r7_fmt_ca_long`（已完成评测）

`runs/r7_fmt_ca_long/ckpt/final.sxw`：`global_step=400`、`model_hash=711420bbfbc033f6`、177 MiB（185,597,388 B，含未启用的低秩头适配器 1.6M 参数；活跃参数仍 44.8M）；吞吐 28,284 wall tok/s（28,418 pure tok/s）、VRAM 13.5627 GB、0 NaN/Inf。

| 指标 | 150 步 `r7_fmt_ca` | 400 步 `r7_fmt_ca_long` |
|---|---:|---:|
| 严格 `字母+<end>` 合规（A / B） | 18/100、16/100 | **97/100、98/100** |
| DRAFTA-200 A / B 得分 | 16/100、10/100 | 2/100、4/100 |
| 事实留出 flip（212 组） | — | **1/212 (0.5%)** |
| 输出字母分布（A 卷） | D67/C21/B6/空6 | **D 100/100** |

结论：因果注意力下格式接口已收敛到 ≥95% 严格合规（格式门槛通过），但 400 步 MCQ SFT 把条件能力彻底覆盖为 D 常量输出，事实条件留出从最佳条件权重 50/212 跌至 1/212。**再次确认条件适配与格式 SFT 不可串联，二者必须作为独立支线；最新时间戳权重 ≠ 最佳权重。** 恢复正式长训练仍被阻塞，除非解决「同一套权重同时保持事实条件选择与 MCQ 格式合规」的冲突。

### 8.6 DRAFTA-200 全 200 题重测（A+B 卷，统一口径）

对已上传的两个权重各跑 A/B 两卷共 200 题（`max_new=12, temp=0, top_k=1, stop_tok=14`）：

| 权重 | A / B 得分 | 合计 | 严格 `字母+<end>` 合规 (A/B) | 字母分布 (200) | 主要原始输出 |
|---|---:|---:|---:|---|---|
| `r7ext_0.001_1000`（最佳条件） | 0 / 0 | **0/200** | 0 / 0 | 空 197、C 3 | `否×12` 74–78 次、`31×12` 8–12 次、`C×12` 8–9 次 |
| `r7_fmt_ca_long`（最新 400 步） | 2 / 4 | **6/200** | 97 / 98（195/200） | D 199、C 1 | `D<end>` 194 次 |

历史对照（同口径 200 题）：`r7_fmt_ca` 150 步 26/200（字母+end 34/200）、`r7ext_format` 合并支线 10/200（28/200）、`r5_r1age` 0/200。

**判定**：两个上传权重都不能作为通用 checkpoint。最佳条件权重在真实 MCQ 提示下彻底失去格式与内容（0/200）；最新 400 步权重格式已收敛但答案退化为 D 常量（6/200，随机基线约 50/200）。综合题库 200 题验收明确失败，维持「不恢复正式长训练」的决定。
