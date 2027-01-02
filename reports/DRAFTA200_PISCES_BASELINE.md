# Pisces-1231-preview 在 DRAFTA-200 上的对照评测

## 1. 加载问题与修复

`Arain119/Pisces`（139.92M，LlamaForCausalLM，21 层 / hidden 768 / vocab 6400）的 `config.json` 未设置 `tie_word_embeddings: true`，而权重包不含 `lm_head.weight`。直接用 `AutoModelForCausalLM.from_pretrained` 会随机初始化 `lm_head`，输出全乱码、得分 0/200。

加 `--tie-embeddings`（显式 `cfg.tie_word_embeddings=True`，使 `lm_head` 绑定 `embed_tokens`）后输出恢复正常中文，与 README「可严格加载至 LlamaForCausalLM」一致。

## 2. 评测结果（与 SXPL 同 200 题、同 ANSWER-KEY）

| 模型 | 参数 | 口径 | 正确 / 200 | 准确率 | 格式合规 |
|---|---:|---|---:|---:|---:|
| Pisces | 139.92M | raw + strict letter (max_new=12) | 34 | 17.0% | 0% |
| Pisces | 139.92M | chat + strict letter (max_new=12) | 30 | 15.0% | 0% |
| Pisces | 139.92M | raw + text extraction (max_new=48) | 33 | 16.5% | 58.0% |
| Pisces | 139.92M | chat + text extraction (max_new=48) | 32 | 16.0% | 78.5% |
| GPT-2 | 124.44M | raw + strict letter | 25 | 12.5% | 0% |
| SmolLM2-135M-Instruct | 134.52M | raw + strict letter | 40 | 20.0% | 0% |
| SmolLM2-135M-Instruct | 134.52M | chat + strict letter | 39 | 19.5% | 0% |
| **SXPL 当前冻结** | **50.20M** | 原生 | **78** | **39.0%** | **77%** |

## 3. 行为观察

Pisces 的中英双语对话流畅度确实好于 GPT-2 / SmolLM2（能输出通顺中文，如「北半球，太阳从东方升起，从西方落下」），但在 MCQ 选项决策上未体现出优势：即使放宽到自然语言答案抽取、给足 48 token，仍只有 16.0–16.5%，接近随机（25%）。典型失败是复述选项或套话（「好的，我已经将选项A和B、C、D…」），而非选出正确字母。

SXPL 以约 36% 的参数量（50.20M vs 139.92M）达到 **39.0%**，是 Pisces 的约 2.4 倍，且格式合规 77%。

## 4. 产物

- `scripts/run_hf_drafta200.py`（新增 `--tie-embeddings`、`--letter-from-text`）
- `scratch_lt/drafta200/score_Arain119_Pisces_{raw,chat}.json`
- `runs/hf_pisces_{raw,chat,raw_tied,chat_tied,raw_text,chat_text}.log`
