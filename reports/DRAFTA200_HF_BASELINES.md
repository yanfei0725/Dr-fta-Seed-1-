# DRAFTA-200 对照基线：GPT-2 / SmolLM2-135M-Instruct vs SXPL

全部使用同一套题目（`DRAFTA-200-QUESTIONS.jsonl`，A+B 各 100 题，全中文）、同一 ANSWER-KEY、同一 `extract_letter` 口径（单字母或同一字母重复视为有效选择）、贪心解码 `max_new=12`。

| 模型 | 参数 | 模式 | 正确 / 200 | 准确率 | 格式合规 | A / B |
|---|---:|---|---:|---:|---:|---|
| GPT-2 | 124.44M | raw（与 SXPL 同模板） | 25 | 12.5% | 0% | 13 / 12 |
| SmolLM2-135M-Instruct | 134.52M | raw | 40 | 20.0% | 0% | 20 / 20 |
| SmolLM2-135M-Instruct | 134.52M | chat template | 39 | 19.5% | 0% | 20 / 19 |
| SXPL 历史冻结 `fcrd_p4_accepted` | 50.20M | 原生 | 33 | 16.5% | 31% | 15 / 18 |
| **SXPL 当前冻结 `fcrd_transfer300_accepted`** | **50.20M** | 原生 | **78** | **39.0%** | **77%** | 39 / 39 |

## 结论

1. GPT-2 12.5% 低于随机基线（25%），原因是英文模型对中文 A/B/C/D 输出分布有偏，且格式合规 0%（输出含非字母 token）。
2. SmolLM2-135M-Instruct 20.0%（raw）/ 19.5%（chat），接近随机，同样格式合规 0%——135M 规模对全中文 MCQ 的指令遵循能力很弱；chat template 无额外收益。
3. SXPL 用约 40% 的参数量（50.20M vs 124–135M），在当前冻结权重下达到 **39.0%**、格式合规 **77%**，是同量级 HF 模型的约 2 倍，且格式遵循明显领先。
4. 仍有 23% 的格式缺口（输出混入非字母 token），是下一步可独立优化的方向。

## 产物

- `scripts/run_hf_drafta200.py`（`--mode raw|chat`）
- `scratch_lt/drafta200/score_gpt2_raw.json`
- `scratch_lt/drafta200/score_HuggingFaceTB_SmolLM2-135M-Instruct_{raw,chat}.json`
- `runs/hf_{gpt2_raw,smollm_raw,smollm_chat}.log`
