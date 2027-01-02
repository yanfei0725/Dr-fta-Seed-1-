# 开放生成 SFT：v2 验收、根因诊断与 v3 修正

日期：2027-01-06  
起点权重：`runs/frozen/fcrd_transfer300_accepted.sxw`（50,201,978 参数，SHA256 `06f53eac...0eef02`）

## 1. v2 验收结果（600 步，B=64，MAX_TOK=64 / MAX_TEXT=48）

训练日志 `runs/sft_open_gen_v2.log`：step1 loss 15.7249 → step600 loss 6.4961，零 NaN。

开放生成探针（`scratch_lt/open_probe.jsonl`）：

| 问题 | v2 输出 |
|---|---|
| 水的沸点是多少度？ | `Chapter 10: Understandingstandingstanding S S S S ...` |
| 你是什么模型？ | `Chapter 10: Understanding 10-- C------...` |
| 你有多少个参数？ | `Chapter 10: Understanding 10: Understanding...Have you ever ever about a a a<end>` |
| 法国的首都是哪里？ | `Course Unit: Understandingit: Understandingstanding F F F ...` |

DRAFTA-200（原评分器口径）：A 17/100、B 19/100，合规 0.0%。

## 2. 两个被混淆的问题

### 2.1 评分器口径缺陷（已修 `scripts/run_drafta200.py`）

`extract_letter` 原先只在「纯单字母」或「同一字母重复」时判合规。v2 实际输出的是 `D<end>`、`B<end>`——**这是更正确的格式**（选项字母后立即停止），却被判 `format_ok=false`。

修复：先剥掉尾部 `<end>` 再判合规。重算后 v2 合规率为 **A 81.0% / B 82.0%**（比冻结权重 77%/78% 提升 4pp），说明 `<end>` 停止格式缺口确实补上了。

### 2.2 真实能力退化：数据分布与 prompt 语义错配

修正评分器后 v2 正确率仍是 A 17 / B 19，远低于冻结权重 39/39。开放生成也没有学会回答问题。根因有三条，均不是 target 对齐问题：

1. **主表不是问答数据**。442,515 条 PROMPT/TEXT 是「句子 → 扩写 + 语法讲解」（如 `小鸟飞翔。` → `小鸟在天空中飞翔。语法：主语是“小鸟”...`）。用 `<u>{PROMPT}<a><ans>{TEXT}` 包装后，模型学到「看到 `<ans>` 就续写教材」，而不是回答 `<u>问题<a><ans>`。
2. **配比严重失衡**：24,000 条 open_gen 对 2,400 条 MCQ（10:1），且英文教材语料压倒中文（主表 en 382K / zh 60K）。MCQ 能力被冲掉，输出过度集中在 `D`。
3. **MCQ 样本单一**：2,400 条来自同一批 200 题的 12 次选项打乱，题干完全重复，容易记住题干偏置。

此外 `MAX_TOK=64, MAX_TEXT=48` 是当时的临时折中，不满足用户「不要降低 TEXT 能力」的要求。

## 3. v3 修正方案（`scripts/make_open_sft.py`）

| 项目 | v2 | v3 |
|---|---|---|
| MAX_TOK / MAX_TEXT | 64 / 48 | **96 / 72**（提升 TEXT 能力） |
| open_gen | 24,000 裸续写 | 12,000 显式指令式扩写/讲解 QA |
| mcq_end | 2,400（200 题 ×12） | 5,200（200 题 ×6 + FCR 事实条件 MCQ 4,000） |
| fact_qa | 无 | 4,000 条真实事实短答 + `<end>` |
| identity | 480 | 960 |
| replay | 1,200 | 1,200 |
| 总计 | 28,080 | 23,360 |
| 训练起点 | 冻结权重 | **冻结权重**（不从 v2 退化权重续训） |
| B / 步数 | 64 / 600 | 32 / 600（每 200 步存） |

核心改动：
- 主表 prompt 加显式指令前缀（中文「请扩写并讲解下面这句话：」/ 英文「Expand and explain this sentence:」），把 `<ans>` 还原成回答槽而非续写触发；
- 从 `fcrd_train.jsonl` + `fcr_mix_train.jsonl` 派生事实条件 MCQ（4 选项均衡打乱）与自然语言事实短答，扩大题干与答案多样性；
- B=32 + 兼容 Dec 21 `blapo_ffi.dll` + arena 4×3200MB + scratch 512MB，避免 Jan 2 DLL 的 step2 崩溃。

## 4. 待验收项

v3 训练完成后依次验收：
1. 开放生成探针（「水的沸点是多少度？」「你是什么模型？」）是否恢复自然句与 `<end>`；
2. DRAFTA-200 A/B 正确率是否守住 ≥39 且合规 ≥77；
3. `fcrd_test`、`carm_cons` 是否不退化。
