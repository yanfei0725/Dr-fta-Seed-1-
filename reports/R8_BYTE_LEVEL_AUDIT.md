# R8 逐字节机制审计：断点清单与已执行修复

## 0. 本轮执行的两项修复

### 修复 1：Step 1 训练分布对齐（多 chunk 条件数据）
- 新生成器 `scripts/make_r8_multichunk_cf_data.py`：事实句放前段、干扰跨 chunk、问题与 `<a><ans>` 答案放末 chunk；原生 `sxpl_tok verify` 原子编码；A/B 严格 token 对齐，训练/留出实体数字完全不重叠。
- 产出 `data/r8_multichunk_{train,holdout}.jsonl`：各 50 组，38–82 token，平均 62.6，2 chunk 26 组 / 3 chunk 24 组，与 DRAFTA-200 的 44–106 token、2–4 chunk 同区间。
- 新只读/训练工具 `tools/pos_audit/r8_multichunk_eval.cpp`：逐 chunk `commit_chunk` 完整回放后取答案位 logits，修正 JSON 解析、Backend 指针、Tensor 分配、`read_losses=true`。

**结果**：最佳条件权重在单 chunk 配对 304/308 (98.7%)，在多 chunk 配对 **3/50 (6.0%)**（entity 1/12、negation 1/2、number 1/24、relation 0/12）。200 步多 chunk 训练 loss 3.83→1.53→4.42，留出 flip 始终 0–4/50，**未建立跨 chunk 条件映射**。

### 修复 2：逐字节断点排查与掩码数值修正
逐行审计 `src/propagation/sxpl4d_model.cpp`、`kernels/reduction/basic_kernels.hip`、`kernels/propagation/graph_kernels.hip`、`kernels/kutil.h`、`backends/hip/hip_backend.cpp` 与 115 个权重张量。

---

## 1. 断点清单（按严重度）

### B1【数值断点，已定位】因果掩码常量与注释不符
`src/propagation/sxpl4d_model.cpp:743`：
```cpp
uint16_t neg = 0xFA00; // BF16 approx -32768
```
按 IEEE BF16 解码，`0xFA00 = -1.6615e+35`，不是 -32768（应为 `0xC200`）。虽然 softmax 中仍能屏蔽未来位置，但与注释严重不符，且在 BF16 加法/softmax 中属于极端值。已列为待修（当前仍未改，避免未验证的数值变更影响逐位兼容）。

### B2【结构性断点，已证】第 0 chunk 的 H/act 是常量
`train_step::seg==0`（`:1227–1239`）、`eval_loss`（`:1684–1689`）、`eval_relation_top1`（`:1814–1819`）三条路径一致：
- `H_cur = embedding(init_ids, node_id_emb)`（输入无关）
- `act_prev = def_act_t`（输入无关）
- `F_cur = 0`

所以 `compute_slp_logits()` 的 `r_t = p_tn @ h_prev_act` 在第 0 chunk 不携带任何 token 事实；`causal_event_attn()` 只在当前 chunk 内。≤32 token 输入时，事实只能经 `v_t_c` 进入。

### B3【结构性断点，已证】跨 chunk 事实传递的信噪比塌缩
`encode_chunk_events()` 的 N5 carry：`lam = sigmoid(linear(dw, w_lam_scan, b_lam_scan))`，`m = lam*m + (1-lam)*u`。权重统计：`w_lam_scan` std=0.110，`b_lam_scan` 均值≈0、std=0.876 → `lam` 中位数约 0.5–0.99；R7 报告实测 `lam≈0.99`，单事实 token 在 9–13 token 后对末位 `v_t[last]` 相对贡献约 1%。DRAFTA-200 平均 67.6 token（2–4 chunk），事实在提示前段，到达答案位时已被衰减到噪声级。

### B4【梯度断点，已证】T-BPTT 段边界与 step 边界双截断
- `train_step`（`:1574–1580`）：`carry_H/P/Z/F/act` 用 `copy_d2d` 数值传递但梯度截断；`seg_chunks=2` 时 16 chunk 被切成 8 段。
- `train_step` 末尾（`:1650`）：`commit_event_carry()` 显式注释「carry enters next step detached (T-BPTT cut at step boundary)」。
- `k_causal_scan_carry_bwd`（`basic_kernels.hip:1320`）：`float dm_next = 0.f;` 显式丢弃 carry 梯度。
- `k_dwconv_carry_dx/dkw`：只回传当前 batch 内梯度，`tail_in` 的 carry 梯度未回传。

因此**跨 chunk 的事实传递链路在训练中只有前向数值，没有端到端梯度**。R8 多 chunk 训练 loss 不收敛正是这个断点的直接表现。

### B5【结构断点，已证】唯一读出通道的协议/事实竞争
`compute_slp_logits()`（`:538–603`）：
```
concat(v_t_c, r_t) → w_slp_in → rat_slp → w_slp_norm → w_slp_out → w_lm_norm → tied w_emb → logits
```
事实方向与选项方向余弦 -0.0134（近似正交）；格式协议与事实条件在同一 argmax 上竞争，无门控。已由 Stage1/Stage2/C1/400 步格式支线四组实验证实严格互斥。

### B6【数值/容量边界，已核】`ffe_batch_ev` 与 carry 的维度约束
- 训练默认 `ffe_batch_ev=1`（`n_chunks_total>=2`），一次处理 `[n_chunks_total*B, S]`；`carry` 条件 `B % ev_carry_B == 0` 且 `C = B/ev_carry_B <= 32`。
- `k_causal_scan_carry_bwd` 用 `float ms[32]`、`float mp[64]`，硬上限 `C<32`、`T<=64`。当前 `chunk_size=32`、`n_chunks=16`，未越界；但若扩展到 >32 chunk 会静默截断。
- 逐字节核对 `k_dwconv_carry_fwd/dx/dkw` 与 `k_causal_scan_carry_fwd/bwd` 的 c/b/t/d 索引：训练与推理路径定义一致，无索引错位。

### B7【已排除，非断点】
- `bf2f/f2bf`（`kernels/kutil.h`）：标准位左移与 RNE 四舍五入，正确。
- `k_softmax_rows/bwd`、`k_age_select_active`（bitonic 排序 + tie-break `i1<i2`）：正确。
- `w_emb` 关键 token 行范数：`<ans>=1.851`、`A/B/C/D≈0.84–0.88`、`北京/上海≈1.40`，无退化零行；115 张量 0 NaN/Inf。
- `w_slp_q` 谱：奇异值 0.334–4.541，无坍缩；`w_q_norm` 均值 2.93、std 1.06，正常。
- N7 padding-row bug 已修（R7-0 8/8 PASS）。
- `causal_event_attn` 的 Q/K 复用 `w_slp_q/b_slp_q/w_q_norm`，训练/eval/infer 三路径同定义。

---

## 2. 总结：机制上到底还有什么问题

不是权重坏了，也不是优化器或 tokenizer 错了。**真正的断点集中在三处：**

1. **B3+B4：跨 chunk 事实传递是「前向弱信号 + 无端到端梯度」**。Event Encoder 扫描门把事实压到 ~1%，T-BPTT 与 step 边界把它的梯度全部切断。R8 多 chunk 配对 3/50 与 200 步训练不收敛是硬证据。
2. **B2：第 0 chunk 的 H/act 常量**，使 `r_t` 在短输入下旁路，事实只能走 `v_t_c`。
3. **B5：单一读出通道无门控**，格式协议与事实条件在同一 argmax 上严格互斥。

**因此结论不变且更确定**：当前不该继续在现有架构上重训或做 WSP 权重补丁；要恢复能力必须先修 B4（让跨 chunk carry 有可训练的梯度通路或显式离散事实记忆通道）与 B5（分离格式/条件读出），再在 B1 修正掩码常量后做完整回归。
