# DRAFTA CARM-X + HGM-X 架构升级报告

日期：2027-01-02
依据：`思考了 11s(1).docx`（CARM-X 因果可寻址关系记忆）与 `思考了 14s.docx`（HGM-X 统一状态传播与混合生成）
基线：`r7ext_0.001_1000/final.sxw`（115 张量，44,796,337 参数）+ R8 B1/B4/B5/B6 修复（commit `f54aae3`）

---

## 0. 现在模型的核心卡点是什么

不是单一断点，而是 **「事实条件信号 → 答案决策」全链路强度不足**，按证据强度排序：

| 层级 | 证据 | 说明 |
|---|---|---|
| **① 单 chunk 条件读出就弱（首要卡点）** | 212 组反事实配对 flip=49/212（23%），目标 token 概率 `p_gold=0.0378` | 即使事实与答案在同一 chunk、无需跨 chunk 传递，模型也未建立稳定的「事实→答案」映射 |
| **② 答案方向与事实表示近正交** | `d_fact = w_emb[北京]-w_emb[上海]` 与 `w_emb[D]-w_emb[C]` cos = -0.0134；DRAFTA-200 fmt 0% | 事实信号无法自然映射到 A/B/C/D 选项；B5 双通道门控只隔离了输出空间，没有建立映射 |
| **③ 读路由受旧活动节点集合限制（C0）** | `compute_slp_logits` 原来对 `h_prev_act = gather_distinct(H_prev_outer, act_idx_prev)` 检索，只有 A=128 个节点，H 有 N=512 个 | 当前查询只能在上一个 chunk 决定的 128 个节点里找答案，另外 384 个节点的事实不可读 |
| **④ 跨 chunk 前向信噪比塌缩（B3）** | Event Encoder `lam≈0.99`，单事实 token 9–13 token 后相对贡献约 1% | 把 23% 的单 chunk 条件能力进一步压到多 chunk 4–6% |
| **⑤ 跨 chunk 梯度截断（B4，已修）** | `dm_next=0`、T-BPTT 段边界 | 已修复，但梯度接通 ≠ 信息到达（受 ④ 限制） |

**结论**：需要同时升级「可寻址记忆读写路径」（CARM-X）与「答案路径直连」（C4），而不是继续在旧架构上零散打补丁或做权重补丁。

---

## 1. 方案一 CARM-X 执行进度（约 70%，代码全落地）

### C0 读写路由审计 ✅
确认 `act_idx_prev` 限制读取候选集为 A=128/N=512；训练、eval、infer 三路径一致。

### C1 独立 Read Router ✅ 默认 ON
`SXPL_CARM_READ_ROUTER`（默认 1）：`compute_slp_logits` 的 `k_n`/`p_tn`/`r_t` 改在全 N=512 节点 `H_prev_outer` 上检索，复用 `w_slp_k/b_slp_k`，**零新增参数**，严格因果（只读 `H_{c-1}`）。
A/B 实测：单 chunk `ansA 112→118`，多 chunk `okA 21→26`，无副作用。

### C2 Episodic Memory M={K,V} ✅ 默认 ON
模型级持久缓冲 `carm_K [B,64,D_q]`、`carm_V [B,64,Ds]`，跨 chunk 保留、每步重置、严格「先读 `M_{c-1}` 预测，后写 `M_c`」，接入 train/eval/forward_logits_only/infer_chunk 四条路径。
- 内容寻址写入：sharp softmax 选槽，保留不相关旧事实（抗覆盖）
- A/B 实测：在 `SXPL_CARM_GAIN=1` 下对答案 logits 有真实因果影响（多 chunk `okA 26→24, okB 24→27, both_prior 2→1, entity 0/12→1/12`）；200 题 0/200 → 1/200（微小正收益）
- 200 步多 chunk 短训：flip 仍 1–2/50（零参数复用投影不足以让跨 chunk 条件可学习 → 需 C3/C4 可学习投影）

### C3 多头关系检索 + C4 Rational/答案路径直连 🔧 代码已落地，待 GPU 恢复验证
按允许新增参数，新增 **8 个参数张量（492,896 参数，在方案 450K–950K 预算内）**：

| 参数 | 形状 | 参数量 | 作用 |
|---|---|---|---|
| `w_carm_q`, `b_carm_q` | `[256,768]`, `[256]` | 196,864 | CARM 专用读 Query |
| `w_carm_k`, `b_carm_k` | `[256,768]`, `[256]` | 196,864 | CARM 专用写 Key（内容寻址） |
| `w_carm_v_a` | `[64,768]` | 49,152 | low-rank Value 编码 |
| `w_carm_v_b` | `[768,64]` | 49,152 | low-rank Value 解码 |
| `w_carm_head` | `[4,256]` | 1,024 | 4 路关系检索头偏置（Entity/Attribute/Relation/Context） |
| `w_carm_gate` | `[768]` | 768 | 答案路径融合门（零初始化） |

- `w_carm_gate` 零初始化 → 旧 checkpoint 加载后前向逐位保真；训练后逐步打开
- `include/core/sxw.hpp` 白名单支持旧 115 张量 checkpoint 缺失 CARM 参数
- 活跃参数：44,796,337 → **45,289,233**
- 检索结果经 `r_t` 进入 `concat(v_t_c, r_t) → w_slp_in → RatSLP → w_slp_out → tied w_emb → logits`，直达答案决策，不是只更新内部状态

**验证状态**：编译通过；首次 GPU 评测出现 `p_gold=nan`，随后 ROCm 独显（RX 7900 XT, device 1）命令流挂起，导致后续所有 HIP 程序超时。正在等待 GPU 上下文恢复后重跑。

### C5 全路径一致性 ✅ 代码层完成
`train_step` / `eval_loss` / `forward_logits_only` / `infer_chunk` 统一使用 `event_readout()` + `carm_read()` + `carm_write_chunk()`，严格因果顺序一致。

### C6 长程评测 ⏳ 数据/脚本已就绪，待 GPU 恢复
- `scripts/make_carm_c6_data.py` → `data/carm_c6_{train,holdout}.jsonl`（各 16 组：1/2/4/8 chunk × entity/number/bind_temp/bind_press）
- `scripts/carm_c6_eval.py`：一键设置 CARM 开关并跑评测

---

## 2. 方案二 HGM-X 执行进度（约 25%）

### 已完成
- 核实 DRAFTA 无固定 KV Cache，优化目标重定义为「上下文传播成本 / 中间激活 / 并行生成能力 / 状态容量保真」
- 确认现有状态：H/pos/z 流形、G3 F 快慢双 Bank、N5 Event Carry、SLP 活动节点检索
- **E1 最小可验证版已落地**：`event_readout()` 统一入口 + `hgmx_diffusive_refine()`（`SXPL_HGMX_STATE_DIFF=1` 开启，默认 OFF 待 A/B），对当前 chunk 事件状态做 2 轮并行因果残差修正，零新增参数、严格因果、训练/eval/infer 同定义；`SXPL_HGMX_DIFF_ALPHA` 控制强度（默认 0.25）

### 待执行（按方案优先级）
- E1 完整版：SSD / Gated DeltaNet-2 矩阵化状态传播（擦除/写入解耦）
- E2：AR + Block Diffusion 联合目标
- E3：Self-Speculation（扩散并行预测多候选 + AR 验证）
- E4：HGM-X 自适应生成协调器与状态扩散完整集成

---

## 3. 参数与开关汇总

| 开关 | 默认 | 含义 |
|---|---|---|
| `SXPL_CARM_READ_ROUTER` | 1 | C1 全 N 节点独立读路由 |
| `SXPL_CARM_MEM` | 1 | C2/C3/C4 Episodic Memory |
| `SXPL_R8_DUAL_READOUT` | 1 | B5 MCQ 双通道门控 |
| `SXPL_R7_CAUSAL_ATTN` | 1 | 同 chunk 因果事件注意力 |
| `SXPL_HGMX_STATE_DIFF` | 0 | HGM-X E1 块内并行状态修正（待 A/B） |
| `SXPL_HGMX_DIFF_ALPHA` | 0.25 | E1 修正强度 |

---

## 4. GPU 挂起说明与恢复后验证清单

**现象**：C3/C4 首次评测输出 `p_gold=nan/nan` 后，`hipInfo` 正常但任何 HIP 程序（含未改动的 `test_p0.exe`）在 `hipMalloc` 后的首个 kernel 提交处超时挂起；`hipDeviceReset` 非 HIP API，Windows 热键重置被安全策略拦截。

**恢复方式（已更新）**：机器本身正常，无需重启系统。已定位为 device 1（RX 7900 XT）命令流挂起，device 0（核显 gfx1036）完全正常。通过 `SXPL_HIP_DEVICE=0` + `SXPL_GFX_ARCH=gfx1036` 重编绕过；10 个硬编码选独显的测试也已统一遵循 `SXPL_HIP_DEVICE`。详见 `THREE_ARCH_FINAL_DELIVERY_REPORT.md`。

**恢复后立即执行**：
1. `./build/test_p0.exe` 确认 GPU 正常
2. `SXPL_CARM_MEM=0` 与 `=1` 跑 212 单 chunk + 50 多 chunk + 200 题 A/B，确认 C3/C4 零门控逐位保真、开启后无 NaN
3. `python scripts/carm_c6_eval.py --ckpt <sxw> --tag c3c4` 跑 1/2/4/8 chunk 长程评测
4. `SXPL_HGMX_STATE_DIFF=1` 跑 E1 A/B
5. 9 项核心回归全量复跑，确认无破坏
