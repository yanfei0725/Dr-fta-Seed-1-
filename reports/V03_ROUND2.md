# SXPL-4D 第三轮：速度优化落地 + G2 Delta 门控热启动 + 1B 训练重启（2027-01-01）

## 0. 关键动作
- 为释放 GPU：**暂停了 1B 训练**（当时 step 701 ≈ 23M token = 2.3%，未存 ckpt）。
- 落地 ① rational_bwd 并行度、⑥ val 走 eval_loss、**G2 Delta 门控（热启动）**。
- `test_p0.exe` **19/19 PASS**；已用新代码重启 1B 训练（从 v02_candidate 重新热启动）。

## 1. ① `k_rational_bwd` 并行度（已改，实测有效）
`kernels/rational/rational_kernels.hip`：原 `grid=(ceil(C/256), 16)`（C=768 只有 48 blocks < 1/CU）。
现改为按总 block ≈512 自动切 M：`yb=clamp(ceil(512/xb),16,256)`，再 `min(yb, M)`。

| 指标 | 改前 | 改后 |
|---|---|---|
| 稳态 step_ms | 1244–1252 | **1228–1238** |
| bwd_ms | 880–883 | **859–865** |
| 吞吐 | 26.24K tok/s | **26.6K tok/s (+1.7%)** |
| 空闲 chunk inner_bwd | 52.8 ms | **46.7–48.9 ms** |
| node-prof sync-sum | 60.9 ms | **55.8 ms** |

## 2. ⑥ val 改走 `eval_loss`（无 backward）
`tools/model_train/model_train.cpp`：`micro_step` 新增 `eval_only` 参数；`run_val` 传 `eval_only=true` → 调 `sx->eval_loss`（而非 `train_step`）。
验证：与改前 val 数值一致（val_lm_ce 6.0955 vs 6.0956；ast_top1 0.9487/ast_bal 0.9300 相同）；val 不再污染梯度。

## 3. G2 Delta 门控（热启动架构改动，已上线）
`src/propagation/sxpl4d_model.cpp`：
- `build_params` 新增 `w_delta [768,768]`（gid=1）+ `b_delta [768]`（gid=4）→ 参数 44.203M → **44.794M**。
- `init_weights`：`w_delta=0`、`b_delta=+6` → `beta=sigmoid(6)=0.9975` → **热启动 `h_new≈h_k`，与原行为一致**（val_lm_ce 6.0955 vs 无门控 6.0955）。
- `build_inner_chunk` 状态写入改为：
  - `beta = sigmoid(linear(h_k, w_delta, b_delta))` [B*A,768]
  - `h_old = reshape(h_act0, [B*A,768])`
  - `h_new = h_old + beta ⊙ (h_k − h_old)` → `scatter_set_distinct(Hv_in, active_idx, h_new)`
- 开关：`SXPL_DELTA_GATE=0` 可关回旧行为。
- 代价：约 **+30 ms/step（约 +1.3%）**（多一个 8192×768×768 dense linear 的 fwd/bwd）。实测带门控稳态 1245–1265 ms、25.8–26.0K tok/s；不带 1229ms / 26.6K。
- 冒烟：step1 lm=3.7392（无门控 3.7394），无 NaN；val 一致。

## 4. 1B 训练已用新代码重启
- 目录：`K:\SXPL4D\runs\v03_train1B_run2\`（`train.log`、`train_log.jsonl`、`val_log.jsonl`、`ckpt/`）
- **PID 5288**；配置同前：init=v02_candidate（44.203M 权重 + 新 w_delta/b_delta 随机见上）；B=64 n_chunks=16；joint 全桶；allow_cons=1 cons_rows=16；ast_every=8；lr=0.003 cosine min 0.2 warmup 10；lr_ast=0.01；seed=20261214；val_every=2000 val_batches=20；ckpt_every=4000；**max_steps=30518 = 1.0B token**。
- 启动实测：step 51，25.875K tok/s，step_ms 1265（fwd 370 / bwd 885）。
- 监控：`Get-Content K:\SXPL4D\runs\v03_train1B_run2\train_log.jsonl -Tail 3`。

## 5. 未完成项（下一轮）
- ② hipBLASLt GEMM 后端替换（尚未动；需封装 + P0 对拍）。
- ③ 小节点融合 / HIP Graph（未动）。
- ④ ast_agg_bwd 剩余 ~9.75ms（未动；已否方案不重试）。
- ⑤ Event Encoder 跨 chunk batching（未动）。
- **G1 曲率感知 AST**、**G3 Fast/Slow state**（未实现）。
- P0-3 根治 / P1-3（未动；1B 训练完后可带 `SXPL_REP_PENALTY=1.25` 重测 diag）。
- G2 Delta 门控目前只做了热启动一致性验证，**效果（长期）要等 1B 训练 val 曲线**；若 1B 跑坏/无提升，可设 `SXPL_DELTA_GATE=0` 回退。

## 6. 改动文件清单
- `kernels/rational/rational_kernels.hip`（rational_bwd grid）
- `src/propagation/sxpl4d_model.cpp`（w_delta/b_delta 参数、init_weights、delta 门控）
- `tools/model_train/model_train.cpp`（micro_step eval_only、run_val）
- 构建产物：`build/sxpl_train.exe`、`build/test_p0.exe` 已重编（19/19 PASS）
