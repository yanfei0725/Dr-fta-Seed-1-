# 开放生成 SFT：v2/v3 验收、根因定位与 v4 修正

日期：2027-01-06  
起点权重：`runs/frozen/fcrd_transfer300_accepted.sxw`（50,201,978 参数，SHA256 `06f53eac...0eef02`）

## 1. 各版本验收总表

| 版本 | 数据 | target 对齐 | MAX_TOK/TEXT | DRAFTA-200 A/B | 格式合规 A/B | 开放生成探针 |
|---|---|---|---|---|---|---|
| 冻结权重 | — | — | — | 39 / 39 | 77% / 78% | `<ans>` 重复 48 次 |
| v2 | 28,080（24k 裸续写 + 2.4k MCQ） | 同位置（错） | 64 / 48 | 17 / 19 | 81% / 82% | `Chapter 10: Understanding...` |
| v3 | 23,360（12k 指令 QA + 5.2k MCQ + 4k fact_qa + 960 identity + 1.2k replay） | 同位置（错） | 96 / 72 | **42 / 41** | 81% / 82% | `<ans>` 重复 48 次 |
| v4 @step200 | 同 v3 | **next-token 右移（正确）** | 96 / 72 | **41 / —** | 77% / — | `<ans>` 循环 |
| v4 @step400/600 | 同 v3 | next-token 右移 | 96 / 72 | 0 / 0 | 0% / 0% | `<ans>`×3 → 单 token 循环 |

## 2. 两处独立问题

### 2.1 评分器口径缺陷（已修 `scripts/run_drafta200.py`）

`extract_letter` 原先只在「纯单字母」或「同一字母重复」时判合规。v2/v3 实际输出 `D<end>`、`B<end>`——这是更正确的格式，却被判 `format_ok=false`。修复为剥离尾部 `<end>` 后再判合规，合规率由 0% 恢复为 81%/82%（较冻结权重 77%/78% 提升约 4pp）。

### 2.2 真正根因：训练 target 与推理协议错位一位（v1/v2/v3 全错）

推理侧 `tools/common/sxpl_tool_common.hpp`：

```cpp
// partial_chunk_logits / infer_last_logits_device
int sc = std::max(0, std::min(S - 1, cur_fill - 1));
m.infer_chunk(..., sc + 1, ...);   // 取 cur_fill-1 位置的 logits 作为【下一个】token
```

训练侧 `src/propagation/sxpl4d_model.cpp:2798`：

```cpp
b->ce_loss_and_dlogits(logits.t.view({B*S, V}), tgt_c, ...);  // logits[t] 对 tgt_c[t]
```

因此训练 target 必须是 `ids[t+1]`（标准 next-token prediction），而 v1/v2/v3 都把答案 token 放在 `ids` 的**同位置**：

```python
# 错误（v1/v2/v3）
tg = [-1] * ans_start + t + [ID_END]      # <ans> 位置 target = <ans> 自己
```

直接证据（v3 首步 logits 诊断 `SXPL_DIAG_LOGITS=1`）：

| prompt | top1 | top1_p |
|---|---|---|
| `<u>你是什么模型？<a>` | `6` (`<a>`) | **0.99961** |
| `<u>你是什么模型？<a><ans>` | `11` (`<ans>`) | **0.41486** |
| `<u>水的沸点是多少度？<a><ans>` | `11` (`<ans>`) | ~0.40 |

模型学到的是「看到 `<a>` 输出 `<a>`、看到 `<ans>` 输出 `<ans>`」的恒等复制，并在 `<ans>` 处形成不动点循环。连训练集出现 80 次的身份包原句也输出 `<ans>` 重复，证明这是协议错位而非泛化问题。

MCQ 之所以仍能答对 42/41，是因为 MCQ 的 `tg[<ans>] = gid` 把 `<ans> → 字母` 硬训了出来；而开放答案 token 分散，无法压过 `<ans>` 自复制不动点。

### 2.3 数据分布改进（v3 起，保留至 v4）

v2 的 24,000 条主表裸续写（en/zh 语法扩写语料）对 2,400 条 MCQ，比例 10:1，把 `<ans>` 变成「续写教材」触发。v3/v4 改为：
- 主表加显式指令前缀（「请扩写并讲解下面这句话：」/「Expand and explain this sentence:」），12,000 条，MAX_TEXT 由 48 提升到 **72**（满足「不降 TEXT 能力」）；
- MCQ 5,200 条（DRAFTA-200 ×6 打乱 + FCR 事实条件 4 选项 MCQ 4,000），消除题干记忆与 `D` 偏置；
- 真实事实短答 4,000 条 + Identity Pack 960 条 + FCR replay 1,200 条；
- MAX_TOK 96（3 chunks），B=32，兼容 Dec 21 `blapo_ffi.dll`，arena 4×3200MB + scratch 512MB。

## 3. v4 修正

统一使用 `next_token_targets(ids, prompt_len)`：

```python
def next_token_targets(ids, prompt_len):
    tg = [-1] * len(ids)
    for i in range(max(0, prompt_len - 1), len(ids) - 1):
        tg[i] = ids[i + 1]
    return tg
```

校验结果：三类样本第一个监督位置均为 `<ans>`(11)，target 均为 `ids[pos+1]`（MCQ 49、身份 489、事实 7793），与推理 `partial_chunk_logits` 严格对齐。

训练：`runs/frozen/fcrd_transfer300_accepted.sxw` → `runs/open_sft_v4`，B=32，lr=2e-5，600 步，每 200 步存盘。

## 4. v4 验收结果与最终判断

| checkpoint | DRAFTA-200 A | 格式合规 | `<ans>` top1 概率（身份探针） | 熵 |
|---|---|---|---|---|
| 冻结权重 | 39 | 77% | 0.40 | 6.2 |
| v4.step200 (lr=2e-5) | **41** | 77% | — | — |
| v4 (600 步, lr=2e-5) | 0 | 0% | 0.025–0.057 | 9.3 |

补充验证：`data/open_sft_identity_focus.jsonl`（1,960 身份+4,000 事实短答+2,000 指令 TEXT，共 6,960 条，next-token 对齐）从冻结权重训 400 步（lr=2e-5），身份包原句仍输出 `<ans>`×4 → `乙`×44。

**结论（如实测报，不夸大）：**

1. next-token 右移修正确实打破了 `<ans>` 自复制不动点（top1 0.40 → 0.025，熵 6.2 → 9.3），协议对齐是对的；
2. 但当前 50.20M 冻结权重 `fcrd_transfer300_accepted.sxw` 是经过 FCR/MCQ 大量判别式训练得到的**标签预测专精模型**，开放式自然语言生成能力已高度退化。在它上面做开放生成 SFT，200 步内 MCQ 能守住（A 41），200–400 步之间判别式权重被语言目标推过稳定边界而崩塌（0/0），且 400 步聚焦训练仍无法产出自然句；
3. 因此**不能把开放生成 SFT 直接并入当前冻结权重**，冻结权重继续作为事实决策/MCQ 主线（39/39、FCR 100%、carm_cons 15/15/15）。
4. 正确的下一步：从干净语言基线 `runs/smoke_model.sxw` 用已修正的 next-token 数据集做**长程开放生成 SFT**（≥2,000 步，B=32，MAX_TOK=96 / MAX_TEXT=72），先把「说人话 + `<end>` 停止」训出来，再接 FCR/MCQ 迁移并在迁移阶段用低 LR + 回放保护语言能力；阶段验收通过后再启动 SXP 50.2→56→60→64M 扩容。

**已推送修复：** `41fa3b1`（回退 Jan 2 不兼容 `blapo_ffi.dll`、评分器 `<end>` 合规、v3 数据）、`d5c3a6c`（README 更新、v4 next-token 对齐）。

## 5. 补充对照实验（遗留高 LR 任务 + 干净基线）

**对照 A：v1 同位置对齐 + lr=0.001（遗留后台任务，B=64、600 步、28,080 条）**
`runs/sft_open_gen.log`：loss 13.85 → **0.3715**（充分收敛）。但 step200 / step400 / step600 开放探针全部是 `<ans>` 重复 32 次。证明**学习率与收敛程度不是根因，同位置对齐才是**。

**对照 B：干净基线 `runs/smoke_model.sxw` + v4 next-token 对齐 + lr=5e-4（B=32、600 步）**
`runs/sft_open_gen_clean.log`：loss 12.62 → 7.40。身份包原句输出全部为 `<end>`（立刻停止，无答案内容），`<ans>` 自复制不动点消失，但模型尚不具备语言内容生成能力（`smoke_model.sxw` 的 probe 首 token 全为 11508，属未充分语言预训练的初始化）。

**推论：** 要让 SXPL 真正「说人话」，需要的是**足够规模的开放语言预训练/长程 SFT**（主表 279M est tokens，按 B=32 / 32768 tok/step 量级需数千步），而不是在判别式冻结权重或随机基线上做 600 步格式微调。格式（`<end>` 停止）已可由正确对齐 + 高 LR 学到，内容能力受制于语言建模训练量。
