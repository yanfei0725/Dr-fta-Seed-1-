# 开放生成 SFT：v2/v3 验收、根因定位与 v4 修正

日期：2027-01-06  
起点权重：`runs/frozen/fcrd_transfer300_accepted.sxw`（50,201,978 参数，SHA256 `06f53eac...0eef02`）

## 1. 各版本验收总表

| 版本 | 数据 | target 对齐 | MAX_TOK/TEXT | DRAFTA-200 A/B | 格式合规 A/B | 开放生成探针 |
|---|---|---|---|---|---|---|
| 冻结权重 | — | — | — | 39 / 39 | 77% / 78% | `<ans>` 重复 48 次 |
| v2 | 28,080（24k 裸续写 + 2.4k MCQ） | 同位置（错） | 64 / 48 | 17 / 19 | 81% / 82% | `Chapter 10: Understanding...` |
| v3 | 23,360（12k 指令 QA + 5.2k MCQ + 4k fact_qa + 960 identity + 1.2k replay） | 同位置（错） | 96 / 72 | **42 / 41** | 81% / 82% | `<ans>` 重复 48 次 |
| v4 | 同 v3 | **next-token 右移（正确）** | 96 / 72 | 待验收 | 待验收 | 待验收 |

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

## 4. 待验收

1. 开放生成探针（「水的沸点」「你是什么模型」）是否恢复自然句与 `<end>`；
2. DRAFTA-200 A/B 是否守住 ≥39 且合规 ≥77；
3. `fcrd_test`、`carm_cons` 是否不退化。
