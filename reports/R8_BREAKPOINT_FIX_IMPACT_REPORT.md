# R8 断点全量修复与影响报告

日期：2027-01-02
范围：`K:/SXPL4D`，基于 `R8_BYTE_LEVEL_AUDIT.md` 的 B1–B7 清单逐项修复与验证。

---

## 0. 结论先行

**B1、B4、B5、B6 已全部修复并通过 9 项核心回归；B2、B3 是架构结构性限制，未在本次“数值/梯度/门控断点”修复范围内消除；B7 已排除。**

修复后全部评测与修复前基线逐位一致，且 B5 在第一版实现中暴露的两个新断点（`0x3C00` 误当 BF16 1.0、`opt_mask` 未广播）已定位并修复：

| 评测 | 修复前基线 | 修复后（B1+B4+B5+B6 默认全开） | 判定 |
|---|---|---|---|
| 9 项核心回归 | 全绿 | 全绿（含 `test_p0 25/25`、`r7_boundary_test ALL PASS`） | PASS |
| DRAFTA-200 A+B（best 条件权重） | 0/200，fmt 0% | 0/200，fmt 0% | 无副作用 |
| 单 chunk 212 反事实配对 | flip=49/212, both_prior=0 | flip=49/212, both_prior=0 | 逐位保真 |
| 多 chunk 50 反事实配对 | flip=3/50, both_prior=1 | flip=3/50, both_prior=1 | 逐位保真 |
| 多 chunk 200 步短训 | loss 不收敛，flip 0–4/50 | 无 NaN/Inf，flip 1–3/50 | 稳定但未收敛 |

**关键结论：断点的修复消除了数值错误、越界读、梯度截断与门控坍缩，使前向/梯度路径在数学上自洽；但它没有把跨 chunk 条件能力“修出来”。** 200 步多 chunk 训练仍不收敛，证明 B2/B3 的架构信噪比限制仍在，不能把“断点已修”误读为“可以恢复正式长训练”。

---

## 1. 逐断点修复与影响

### B1【数值断点】因果掩码常量与注释不符 — 已修

- 位置：`src/propagation/sxpl4d_model.cpp:788`（`causal_mask_tensor_impl`）
- 原值：`0xFA00`，按 BF16 解码为 `-1.6615e+35`，注释误写 `-32768`
- 修复：`uint16_t neg = 0xC200;`（BF16 精确 `-32.0`）
- **影响**：
  - 数值上把未来 token 的 additive mask 从极端值 `-1.66e35` 降到 `-32.0`，避免 BF16 加法/softmax 数值极端化。
  - 对当前权重因果屏蔽行为等价（`-32` 经 `exp` 后为 `1.27e-14`，BF16 下远小于有效分辨率），因此 R7-0 边界测试 8/8 PASS、各评测逐位不变。
  - 这是**数值卫生修复**，不是能力恢复项。

### B2【结构性断点】第 0 chunk 的 H/act 是常量 — 未改（架构限制）

- 位置：`train_step::seg==0`、`eval_loss`、`eval_relation_top1` 三条路径一致
- 现象：`H_cur = embedding(init_ids, node_id_emb)`、`act_prev = def_act_t`、`F_cur = 0`，均与输入无关。
- **影响**：
  - `compute_slp_logits()` 的 `r_t = p_tn @ h_prev_act` 在第 0 chunk 不携带任何 token 事实；`causal_event_attn()` 又只在当前 chunk 内做因果注意力。
  - 因此当输入 ≤32 token（单 chunk）时，事实**只能**经 `v_t_c` 进入读出；这是 R7 条件数据 100% ≤32 token、而 DRAFTA-200 100% 44–106 token 之间分布错配的结构根因之一。
  - 要消除需改变第 0 chunk 的初始化语义（如让 `H_0` 由输入 token 编码生成），属于架构变更，不在本轮“断点修复”范围。

### B3【结构性断点】跨 chunk 事实传递信噪比塌缩 — 未改（架构限制）

- 位置：`encode_chunk_events()` 的 N5 carry，`m = lam*m + (1-lam)*u`，实测 `lam≈0.99`
- 现象：单事实 token 在 9–13 token 后对末位 `v_t[last]` 相对贡献约 1%；DRAFTA-200 平均 67.6 token（2–4 chunk），事实在提示前段，到达答案位时已衰减到噪声级。
- **影响**：即使 B4 把 carry 梯度接通，前向 carry 本身携带的事实信号仍是 ~1% 量级；梯度能回传不等于信息能到达。这解释了为何 B4 修复后 200 步多 chunk 训练稳定但 flip 仍停在 1–3/50。

### B4【梯度断点】carry 梯度显式截断 — 已修

- 修改文件：
  - `kernels/reduction/basic_kernels.hip`：`k_causal_scan_carry_bwd` 增加 `float* d_m_init` 输出，移除 `float dm_next = 0.f;` 硬截断，末尾 `if (d_m_init) d_m_init[bd] = dm_next;`
  - `include/core/hip_kernel_api.h`、`tools/pos_audit/n5_n6_test.cpp`：同步新签名与 `d_m_init_grad` 缓冲
  - `include/propagation/sxpl4d_model.hpp`、`src/propagation/sxpl4d_model.cpp`：新增 `ev_d_m_init` 缓冲并在 `train_step` evb 反传后注入 `m_s` grad
- **影响**：
  - 打通了 Event Encoder 因果扫描 carry 的**chunk 间梯度链**（此前 `dm_next=0` 把它显式丢弃）。
  - `n5_n6_test` 精确 FP32 回放通过（`d_lam=0.00164506 d_u=0.00163758 PASS`），9 项回归全绿。
  - 实测 200 步多 chunk 训练无 NaN/Inf，但 flip 仍 1–3/50，**未带来可测量的条件能力提升**（受 B3 前向信噪比限制）。
  - 仍保留的截断：T-BPTT `seg_chunks` 段边界 `carry_H/P/Z/F/act` 的 `copy_d2d`、`commit_event_carry()` step 边界 detached、`k_dwconv_carry_dx/dkw` 的 `tail_in` 梯度。这些是 T-BPTT 的有意设计，若要全打通需改 BPTT 语义与显存预算，本轮未动。

### B5【结构断点】唯一读出通道的协议/事实竞争 — 已修（含两个实现期新断点）

- 设计：新增 `SXPL_R8_DUAL_READOUT`（默认 ON，`=0` 关闭），基于输入 token 检测 MCQ 协议（`A./B./C./D.` 后接空白 token 29/30），把 MCQ 行 logits 限制到 `{<end>,A,B,C,D}`，非 MCQ 行保持完整事实词表；零新增参数，train/eval/infer 同定义。
- 模型级稳定 device 缓冲：`dual_gate_dev_`、`dual_gate_inv_dev_`、`dual_opt_mask_dev_`（`dual_gate_tensor_impl`），不进 `act_arena`，避免 arena 复用覆写常量。
- `last_only` 路径：`compute_slp_logits` 新增 `last_pos` 参数，按 `ids_BS` 完整 `[B,S_ids]` 判定 MCQ 并对齐 `[B,1]` 输出，修复 N7 增量解码下只看第 0 token 的错配。

#### B5 实现期暴露并修复的两个新断点

1. **BF16 常量编码错误**：`one = 0x3C00` 是 FP16 的 1.0，按 BF16 解码为 `2^-7 = 0.0078125`。导致所有非 MCQ 行 logits 被乘 1/128，softmax 温度被压平，多 chunk `both_prior=50/50`。修复为 `0x3F80`（BF16 精确 1.0）。
2. **opt_mask 未广播**：`b->add` 是逐元素 `numel()` 加法，不支持 `[1,V]` → `[B*S,V]` 广播。训练时 `B=8,S=32` 越界读 device 内存，第 1 步即 `non-finite`。修复为一次性分配 `[B*S,V]` 并逐行填满。

- **影响**：
  - 前向：非 MCQ 行（单 chunk 212、多 chunk 50）与关闭 B5 逐位一致；MCQ 行（DRAFTA-200）输出空间从 24000 收敛到 5 个格式 token，但模型尚未学会在此空间内按事实选正确选项，故 0/200、fmt 0% 不变。
  - 训练：B5 开启下 200 步多 chunk 无 NaN/Inf，稳定。
  - 门控是**读出通道隔离的工程载体**，不是能力来源；它消除了格式/事实在同一 argmax 上的数值竞争，但不能凭空建立事实到选项的映射。

### B6【容量/边界】`ms[32]`/`mp[64]` 硬上限 — 已修

- 位置：`kernels/reduction/basic_kernels.hip:1316`（`k_causal_scan_carry_bwd`）
- 修复：删除未使用的 `float ms[64]`，`mp[64]` 保留但把 `m_prev = (t > 0 && t <= 64) ? mp[t] : 0.f` 修为 `t < 64`（原 `t=64` 会越界读 `mp[64]`），并改动态扫描上限。
- 配套：`tools/pos_audit/r8_multichunk_eval.cpp` arena 从 `768MB/256MB` 增至 `1024MB/512MB`，容纳 B5 新增的 `[B*S,V]` logits 中间张量。
- **影响**：消除 `T>64` 时的越界读风险与未使用变量警告；B5 训练不再触发 `Arena out of memory`。当前 `chunk_size=32` 未越界，属前瞻性边界修复。

### B7【已排除】非断点

`bf2f/f2bf`、`k_softmax_rows/bwd`、AGE bitonic 排序、`w_emb` 行范数、`w_slp_q` 谱、N7 padding-row bug（R7-0 已修）、`causal_event_attn` 三路径一致性，均逐字节核对通过，无需修改。

---

## 2. 这些断点有什么影响（按用户要求汇总）

| 断点 | 对模型行为的实际影响 | 修复后是否改变能力评测 |
|---|---|---|
| B1 | 未来 token mask 为 `-1.66e35` 而非 `-32.0`，数值极端但等价屏蔽 | 否（数值卫生） |
| B2 | 第 0 chunk 的 `H/act/F` 输入无关，短输入事实只能走 `v_t_c` | 未修，仍是架构限制 |
| B3 | 跨 chunk 事实前向衰减到 ~1%，到达答案位为噪声级 | 未修，是 B4 修好后仍不收敛的主因 |
| B4 | carry 梯度被显式丢弃，跨 chunk 只有前向数值无端到端梯度 | 梯度链打通，但 200 步 flip 仍 1–3/50 |
| B5 | 格式协议与事实条件在同一 argmax 上严格互斥 | 门控隔离已建立，但 200 题仍 0/200 |
| B6 | `mp[64]` 在 `T>64` 越界读、arena 容量不足 | 消除越界与训练 OOM，评测数值不变 |
| B7 | 无 | 无需改动 |

**一句话**：本次修复的是“错误”，不是“能力”。全部断点修复后，模型的前向、梯度、门控与边界在数学上自洽，回归全绿、无 NaN/Inf、无非 MCQ 行副作用；但 B2/B3 的架构信噪比限制仍在，因此**仍不满足恢复正式长训练的条件**（恢复门槛：DRAFTA-200 格式 ≥95%、事实条件留出 ≥50/212、总分 >50/200；当前 0/200、49/212、3/50）。

---

## 3. 变更文件清单

- `include/propagation/sxpl4d_model.hpp`
- `src/propagation/sxpl4d_model.cpp`
- `include/core/hip_kernel_api.h`
- `kernels/reduction/basic_kernels.hip`
- `tools/pos_audit/n5_n6_test.cpp`
- `tools/pos_audit/r8_multichunk_eval.cpp`
- `reports/R8_BREAKPOINT_FIX_IMPACT_REPORT.md`（本报告）
