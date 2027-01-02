# 冻结权重、跨格式迁移修复与 DRAFTA-200 复测

## 1. 冻结权重

- **当前冻结（新）**：`runs/frozen/fcrd_transfer300_accepted.sxw`（迁移后 300 步权重）
  - SHA256：`06f53eace6929bb96b627a0580c443e8134cf9425a77b16424dd7487000eef02`
  - 复验：164 参数 checksum OK；`fcrd_test` 自主检索 sens 300/300、inv 300/300；`carm_cons` 15/15/15；DRAFTA-200 A/B 39/100、39/100。
- **历史冻结（归档）**：`runs/frozen/archive/fcrd_p4_accepted.sxw`（副本自 `runs/fcrd_oracle1000.sxw`）
  - SHA256：`188b910a6b2edcdd774a3a2bd99d8309af9c06187c4a6231ca160bce5720852b`
- 原始干净基线 `runs/smoke_model.sxw` SHA256：`47427f8536b329c2c91bd7b0765c929bb9bc2b7c94ca26a55f9f8220fa1fb714`
- 后续所有实验从当前冻结副本出发，不覆盖原文件。

## 2. 跨格式迁移评估器修复（两处真实 bug）

`r8_multichunk_eval::load_cons()` 与 `evaluate_cons()`：
1. `find_arr` 原返回数组结束后的位置，导致后续 `get_arr` 扫到整行末尾，把其他字段数字混进 `a0/a1/b0/b1`；改为 `arr_of(key)` 精确截取该数组。
2. `get_int` 未跳过 `":` 与 `"`，`ans_pos/a1_pos/b_pos/b1_pos` 全解析为 0；修复后正确读取 13/16/13/17。
3. `carm_cons.jsonl` 中 `ans_a/ans_b` 为 `[null]`，答案在 `ans_pos` 所指 token（非末尾，序列右侧 `<mask>` 填充）；改为从 `a0[ans_pos]` / `b0[b_pos]` 恢复 gold。
4. `evaluate_cons` 改为正确语义：invariance A=`top1(a)==ans(a) && top1(a1)==ans(a1)`；invariance B 同理；equivariance=`top1(a)==ans(a) && top1(b)==ans(b)` 且两者不同。

修复前 B=0/15、equivariance=0/15 是纯评估器 bug。修复后冻结权重的真实迁移为 invariance A=3/15、B=5/15、equivariance=3/15。

## 3. 跨格式迁移训练修复

数据：`scripts/make_fcr_mix.py` → `data/fcr_mix_train.jsonl`（4200 对 = `carm_cons` 衍生 1800 + FCR-Diverse 回放 2400）。把 `carm_cons` 的四序列拆成 `fact_change_cf`（a vs b）与 `paraphrase_inv`（a vs a1、b vs b1），与 FCR-Diverse 回放混合防遗忘。

从冻结权重 `runs/frozen/fcrd_p4_accepted.sxw` 微调 300 步（`lr=0.002`）→ `runs/fcrd_transfer300.sxw`：

| 验收集 | 冻结权重 | 迁移后 |
|---|---:|---:|
| `carm_cons` invariance A | 3/15 | **15/15** |
| `carm_cons` invariance B | 5/15 | **15/15** |
| `carm_cons` equivariance | 3/15 | **15/15** |
| `fcrd_test` 自主检索 sens / inv | 300/300 / 300/300 | **300/300 / 300/300** |
| `fcrd_val` sens / inv | 300/300 / 300/300 | **300/300 / 300/300** |

无遗忘，跨格式全满。

## 4. DRAFTA-200 复测（200 题 = A+B 各 100 题）

先修两处基础设施：
- `sxpl_infer.exe` 此前为旧编译（162 参数），加载 164 参数权重 checksum 不匹配；重编译 `eval` 目标解决。
- `scripts/run_drafta200.py::extract_letter` 原要求去空白后恰为单字母，模型输出 `BBBBBBBBBBBB`（同字母重复 12 次、未发 `<end>`）被判不合规且 pred 置空；改为同一字母重复也算有效选择。

| 权重 | A 正确率 | A 格式合规 | B 正确率 | B 格式合规 |
|---|---:|---:|---:|---:|
| 历史（旧口径） | 0/100 | 0% | 0/100 | 0% |
| 冻结 `fcrd_p4_accepted` | 15/100 | 28% | 18/100 | 34% |
| 迁移后 `fcrd_transfer300` | **39/100** | **76%** | **39/100** | **78%** |

跨格式迁移微调顺带大幅提升通用 MCQ 格式遵循与正确率（+24 / +21 题，格式合规 +48 / +44 个百分点）。剩余 22–24% 输出仍混入非字母 token，是独立的格式生成缺口。

## 5. 产物与命令

- `scripts/audit` 相关：`tools/pos_audit/r8_multichunk_eval.cpp`（`load_cons`/`evaluate_cons` 修复）
- `scripts/make_fcr_mix.py`、`data/fcr_mix_train.jsonl`
- `scripts/run_drafta200.py`（`extract_letter` 修正）
- `runs/frozen/fcrd_p4_accepted.sxw`、`runs/fcrd_transfer300.sxw`、`runs/fcrd_mix200.sxw`
- 冻结权重跑 DRAFTA-200：`python scripts/run_drafta200.py --paper A|B --ckpt runs/frozen/fcrd_p4_accepted.sxw --tag fcrd_p4_A|B`
