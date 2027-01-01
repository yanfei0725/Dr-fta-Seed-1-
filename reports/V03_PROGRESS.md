# SXPL-4D 第二轮推进（v0.2 → 10亿训练）

时间：2027-01-01（接 `V02_PROGRESS.md`）

---

## 1. B 吞吐扫描（joint stage，3 步实测）

| 配置 | tokens/step | 稳态 tok/s | 显存 |
|---|---|---|---|
| B=64, n_chunks=16 | 32,768 | **26,241** | 8.60GB（req 6.12GB / budget 16.50GB） |
| B=128, n_chunks=16 | 65,536 | 25,796 | req 11.94GB（可跑） |
| B=256, n_chunks=8 | — | **失败**：req 23.58GB > budget 16.50GB（free 19.35GB） |

结论：吞吐受计算限制，不随 B 提升（B=128 反而略低）；B=256 显存不够。→ **10 亿训练用 B=64**。

---

## 2. P1-3 长程检索分级验收（64→256→512→1024→2048）

- 新建评测集生成器 `scripts/build_p13_needle_graded.py` →
  `data/structured_gen/p13_needle_graded_prompts.jsonl`（5 档长度 × 3 深度(25/50/75%) × 2 = **30 prompts**，每档 6 条；密码每 prompt 内只出现一次）。
- 新建评分 `scripts/score_p13_needle_graded.py`（strict 完整口令命中 / digit 仅数字命中，按长度×深度分桶）。
- 对 v0.2 候选检查点 `runs/v02/v02_candidate/ckpt/final.sxw` 跑 `sxpl_infer.exe mode=batch_jsonl`（avg prefill 53.2ms，decode 3.01ms/tok，30 条 5.1s）：

| 长度档 | n | strict 口令命中 | 仅数字命中 |
|---|---|---|---|
| 64 | 6 | 0/6 (0%) | 0/6 (0%) |
| 256 | 6 | 0/6 (0%) | 0/6 (0%) |
| 512 | 6 | 0/6 (0%) | 0/6 (0%) |
| 1024 | 6 | 0/6 (0%) | 0/6 (0%) |
| 2048 | 6 | 0/6 (0%) | 0/6 (0%) |

- **tag 格式 prompt**（`<u>…<a><ans>`，与训练结构化 OOD 格式一致）同样全 0/6。
- 输出是退化符号/数字循环（`1：\n1. \n1. \n2` / `以“为“”…`），与 P0-3 熵坍缩一致。
- 与历史一致（Gate C 记录：P2/P3/P5 在 2K needle 均 0.00%）→ **P1-3 目前 FAIL（能力未形成，不是评测 bug）**。
- 产物：`runs/v02/p13_needle_v02cand.pred.jsonl`、`p13_needle_v02cand.score.json`、`p13_needle_v02cand_tagfmt.*`。

---

## 3. P0-3 推理侧缓解（env 开关，默认关）

代码：`tools/common/sxpl_tool_common.hpp`（`NativeGenerator` 增 `apply_rep_penalty` / `clamp_state_norm` / `rep_penalty_env` / `rep_window_env`）；`tools/model_infer/model_infer.cpp`（diag 采样循环同步应用）。

- `SXPL_REP_PENALTY=<p>` + `SXPL_REP_WINDOW=64`：CTRL 式重复惩罚（正 logit 除以 p，负 logit 乘 p），作用于**实际参与 argmax 的 logits**。
- `SXPL_STATE_NORM_CAP=<cap>`：每个 chunk commit 之后若 H_s 的 L2 范数超 cap 则等比缩回（H_s 为 [N, Ds] bf16）。

对 v0.2 候选的 diag 结果（4 prompts × 256 greedy，`runs/v02/gen_diag/`）：

| 配置 | 熵@last16 | top1_p@last16 | p_repeat@last16 | 末态范数(4 prompts) | CJK | 符号 |
|---|---|---|---|---|---|---|
| 基线（无干预） | 4.70 | 0.324 | 0.487 | 23.0–25.6（参考 21.87） | 0.71 | 0.29 |
| rep=1.15 | 6.63 | 0.085 | 0.326 | **21.9–22.3** | 0.57 | 0.30 |
| rep=1.25 | 7.36 | 0.027 | **0.244** | 22.0–22.3 | 0.72 | 0.25 |
| rep=1.35 | 7.19 | 0.039 | 0.264 | — | 0.71 | 0.24 |
| state cap=22.0 | 4.75 | 0.338 | 0.473 | 22.0（被强制） | 0.71 | 0.29 |
| rep=1.15 + cap=22.0 | 6.59 | 0.090 | 0.315 | 22.0 | 0.57 | 0.30 |

- **repetition penalty 同时改善复读+熵坍缩，并让状态范数不再漂移（21.9–22.3 贴住真实文本 21.87）**。
- state cap 单独几乎无效（只是把范数钉死）。
- 文本仍不流畅（rep115 样例：“…我想他说：‘你就说过自己到此次的去…’”），属**解码期缓解、非架构根治**。
- 注意：rep penalty 下 diag 的 TF-logit 一致性检查会出现非零 diff（TF 路径不加惩罚，预期行为，不是实现 bug）。

---

## 4. 10 亿 Token 训练已启动（后台，2027-01-01）

- 目录：`K:\SXPL4D\runs\v03_train1B\`（`train.log`、`train_log.jsonl`、`val_log.jsonl`、`ckpt/`）
- 配置：init = `runs/v02/v02_candidate/ckpt/final.sxw`；B=64 n_chunks=16 seg=1；**joint 全 60 桶**；allow_cons=1 cons_rows=16；**ast_every=8**；lr=0.003 cosine min_lr_ratio=0.2 warmup=10；**lr_ast=0.01**；seed=20261214；val_every=2000（val_batches=20）；ckpt_every=4000；**max_steps=30518（= 1.0B token）**；log_every=50。
- 启动后实测：step 51 时 25.3K tok/s、1.67M token、wall 66s → 预计 **~11 小时**完成（1e9 / 25300 ≈ 39.5k 秒）。PID 7936（sxpl_train.exe）。
- 监控：`Get-Content K:\SXPL4D\runs\v03_train1B\train_log.jsonl -Tail 5`；val 曲线看 `val_log.jsonl`。
- 训练运行中**不要重编 `sxpl_train.exe`**（文件被占用），也不并发跑 GPU 评测。

---

## 5. 仍未完成（诚实清单）

- **G1 曲率感知 AST / G2 Delta Rule / Fast-Slow state**：未实现（需要改模型图+重训；10 亿训练期间不宜动）。
- **P1-3**：评测集与评分体系已建成（`scripts/build_p13_needle_graded.py` + `score_p13_needle_graded.py`），当前成绩 0/6（FAIL），能力需靠训练或架构改进形成。
- **P0-3 根治**：仅完成解码期 rep penalty 缓解（p_repeat 0.49→0.24，状态范数 21.9–22.3）；训练期/架构级修复未做。
- 10 亿训练在后台运行，~11h 后查 `val_log.jsonl` / `ckpt/final.sxw`，并据此做新的 gen_diag（带 `SXPL_REP_PENALTY`）。
