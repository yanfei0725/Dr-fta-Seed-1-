# SXPL-4D v0.2 推进进度报告（2027-01-01，更新版）

对应文档：`docs/next_steps_doc_1_extracted.txt`（v0.2 修复路线）、`docs/next_steps_doc_2_extracted.txt`（架构/速度方向）。
本轮推进范围：**文档 1 的 P0-1/2（E0 修复 + 实验验证）、P0-3（生成诊断）、P1-2（反向 profiling + kernel 优化 A/B）、P1-1（结构任务专属 LR 组 + 长程结构训练）**，并产出了 **v0.2 候选检查点**。文档 2 的 G 系列架构方向（曲率感知 AST / Delta Rule / Fast-Slow state 等）尚未开始；20 亿 Token 正式扩训未启动。

---

## 0. 当前状态速览（本轮结束）

| 项目 | 状态 |
|---|---|
| E0 `use_cons` 吞 AST 监督修复 | ✅ 完成并验证 |
| P0-3 生成诊断 | ✅ 完成（TF vs AR 完全一致；定位熵坍缩+状态漂移） |
| P1-2 反向 profiling + 优化 | ✅ 完成：实锤 1 项有效 kernel 优化（+7.3% 吞吐），3 项 A/B 负结果并已回退 |
| P1-1 AST 专属 LR 组 + 长程训练 | ✅ 完成：AST balanced 0.14 → **0.96**；LM CE 恢复到 **6.047**（优于 P2 6.2166） |
| v0.2 候选检查点 | ✅ `runs/v02/v02_candidate/ckpt/final.sxw` |
| P1-3 长程检索（64→2048） | ⬜ 未做 |
| 20 亿 Token 扩训 | ⬜ 未开始（需 ~21h+ GPU 时间） |

---

## 1. E0：`use_cons` 吞掉 AST 监督的根因修复（P0-1/2）✅

**根因（已证实）**：旧代码在 `use_cons` 开启时把整批替换为 cons 配对并传 `nullptr` AST 标签 → 整批 AST 标签全 -1。

**修复**：
- `tools/model_train/model_train.cpp`：CONS 只占 `cons_rows`（默认 B/4=16，即 k=8 对：行 `[0,k)` 配 `[B/2, B/2+k)`），其余行正常填充（**保留 AST 标签**）；新增 CLI `cons_rows`、`lw_lm/lw_ast/lw_cons/lw_recover/lw_stable` 覆盖、`only_c` 桶过滤、`ast_every` 任务调度（每 N 步强制轮转 c==6 桶）；`MicroStats` 记录 `cnt_lm/cnt_ast/cnt_rec/cons_pairs_used`。
- `include/propagation/sxpl4d_model.hpp` + `src/propagation/sxpl4d_model.cpp`：`StepInputs` 新增 `int cons_pairs`；`P_half` 改用 `in.cons_pairs`；`lw.ast>0 || lw.recover>0` 时每步刷新 `cached_n_*`。
- 梯度审计：`loss_ast>0`；`w_rel_head` gRMS=4.04e-4、`b_rel_head`=3.0e-2。
- 负发现：`w_age1/b_age1` 梯度为 0（AGE 打分分支死参数）；`add_vec_p/add_small_p` 原同在 gid=4，`lr_norm=0.02` 会连带放大全部 bias/norm。

### E0 受控实验（`runs/v02/`，起点 P2 final.sxw）

| 实验 | 配置 | 步数/Token | 关键结果 |
|---|---|---|---|
| `e0_ast_only_60` | only_c=6, lw lm1 ast0.2 | 60 步 / 1.97M | val AST top1 0.298→0.487，但 **balanced 仅 0.1516（majority 0.5571）** → 多数类塌缩；loss_ast 1.954→1.926 |
| `e0_ast_cons_split_150` | joint, allow_cons=1, cons_rows=16 | 150 步 / 4.92M | val_lm_ce 6.4668→6.2201（LM 没坏）；AST top1 0.147、bal 0.096；150 步里 c6 只抽中 7 步（`log_every=5` 看不到 `cnt_ast`，须 log_every=1） |
| `e0_ast_hiLRnorm_60` | lr_norm=0.02 | 60 步 | loss_ast 1.924→1.726，但 val_lm_ce 恶化 6.65；ast_bal 0.141 |
| `e0_ast_sched3_90` | ast_every=3, cons_rows=16, joint | 90 步 / 2.95M | 33 个 AST 监督步（cnt_ast 563–3104、cons_pairs=8、loss_cons≈0.0009）；loss_ast 1.951→~1.92；bal 0.086–0.117；val_lm_ce 6.44→6.26 |

**结论**：AST 标签/梯度通路已修通且与 CONS 共存；但 AST 头在默认共享 lr 下几乎学不动 → 需要 P1-1 的专属参数组 LR。
**数据分布**：训练 c6 类别 {0:44.8%,1:16.8%,2:5.8%,3:15.4%,4:5.4%,5:8.2%,6:3.6%}，边际熵 1.5954；val 首个 c6 桶 `L0_C6_S1` 类0=52.3%，majority 0.5571，随机 balanced 0.143。

---

## 2. P0-3：生成诊断（mode=diag）✅

新增 `sxpl_infer.exe mode=diag`（逐 step top1_p/top5/entropy/p_eos/p_repeat/logit min-max；chunk 状态 norm/mean/std/maxabs/delta_l2/delta_rel/cos_prev；TF chunk 重算 vs AR 逐 token 对比；参考真实文本状态统计）；`scripts/analyze_gen_diag.py` 做汇总。
- **TF vs AR：logits 与 state max_diff 全为 0.000e+00，cos=1** → chunk 边界与状态提交实现一致，排除实现级漂移 bug。
- P2：熵 7.42→3.29、top1_p 0.093→0.508、**p_repeat→0.657**、CJK 0.19、符号 0.67；状态范数从真实文本 21.85 漂到 22.9–24.9（+5~14%）、delta_rel 0.05→0.10、cos_prev≈0.995（趋近不动点）。
- P3：熵 7.56→5.50、p_repeat→0.404、CJK 0.68；状态范数 23.0–25.1。

---

## 3. P1-2：反向 profiling 与 kernel 优化 A/B ✅

### 3.1 工具与更正
- `SXPL_AGG_TIMING`（`ast_agg_bwd` 6 阶段同步计时，先同步再计时）、`SXPL_AGG_NODE_TIMING`（节点 lambda 分段）、`SXPL_NODE_PROF_SKIP=N`（跳过前 N 个 chunk 抓稳态）。
- **更正**：早前 “stage1 31.6ms / 节点 39.25ms” 是计时伪影（把进入函数前异步排队与首块冷启动算进 stage1）。训练 chunk 内 `ast_agg_bwd` 稳态实为 14.24ms（首调 41.4ms）。
- 每步 112 次 `ast_agg_bwd` = **16 次训练 chunk**（E=294912, B=64 → 单 chunk inner_bwd ≈53ms，16×53≈848ms ≈ bwd 955ms 的大头）+ **96 次训练结束后 `[VAL]` 的反向调用**（E=73728，4.33ms/次；val 也走 train_step）。

### 3.2 稳态剖析（训练 chunk）
- 逐节点：最大节点 idx 36 `[8192,2304]` = `ast_agg_var` 反向 **13.45ms**（占 chunk ~25%）；其次 `[294912,7]/[294912,64]/[294912,1]` 2.1–2.7ms，多个 `[8192,2048]` ~2ms（122 节点，top20 合计 40.6ms / sync-sum 60.9ms）。
- `ast_agg_bwd` 6 阶段（训练 chunk 稳态，旧路径）：

| stage | 耗时 (ms) → 优化后 |
|---|---|
| 1_linear_dgrad | 0.82（旧 rocBLAS；融合 kernel 实测 1.61，已回退） |
| 2_compute_KV | 3.08 |
| 3_dw_edge_VM | 1.69 |
| 4_linear_fwd_dwrel | 1.48 |
| **5_wgrad_ddrel** | **5.27 → 1.49** ✅ |
| 6_dh_exact | 1.80 |
| **合计** | **14.24 → 10.37** |

### 3.3 A/B 结果（全部 P0 19/19 数值对拍通过）
1. **❌ 负结果：`k_ast_M_edge` 融合 7 维点积 kernel**（替换 stage1 rocBLAS）：训练 chunk stage1 0.82 → 1.61ms（慢约 2 倍）→ **默认回退 rocBLAS**，kernel 保留，`SXPL_AGG_NEW_DGRAD=1` 可开启。
2. **✅ 正结果：`k_ast_ddrel` split-K 原子累加 kernel**（替换 stage5 `linear_wgrad_accum` F32-out wgrad，BF16 输入 FP32 atomic 累加到 dd_rel）：**5.27 → 1.49ms**（-3.78ms/chunk），`dd_rel` 对拍 0.000786 与改前一致。**20 步整步实测：step 1338→1247ms，24.46K → 26.24K tok/s（+7.3%）**。
3. **❌ 负结果：`k_ast_kv_dwedge_dwrel` 三合一融合 kernel**（compute_KV+dw_edge_VM+linear_fwd_dwrel，省去 V_edge 906MB 物化）：实测 **6.66 vs 旧三 kernel 6.25ms（+0.5ms/chunk）**——294,912 个 per-edge block 各自做 8 次 block reduce 的开销抵消了省掉的流量 → **默认回退旧路径**，融合版保留，`SXPL_AGG_FUSED_KV=1` 可开启。

### 3.4 修改的源码文件
`tools/model_train/model_train.cpp`、`src/propagation/sxpl4d_model.cpp`、`include/propagation/sxpl4d_model.hpp`、`tools/common/sxpl_tool_common.hpp`、`tools/model_infer/model_infer.cpp`、`tools/model_eval/model_eval.cpp`、`backends/hip/hip_backend.cpp`、`kernels/propagation/graph_kernels.hip`、`include/core/hip_kernel_api.h`、`include/training/model_autograd.hpp`、`include/optim/blapo.hpp`。
`test_p0.exe` 19/19 PASS；`build/sxpl_train.exe`、`sxpl_eval.exe`、`sxpl_infer.exe` 均重链。（eval/infer 重链后未重新跑它们的功能，仅构建成功。）

---

## 4. P1-1：结构能力训练 —— AST 专属 LR 组 + 长程 AST 训练 ✅

### 4.1 改动
- `BlapoGroupConfig::ast_head()`（第 6 组 gid=5，block_min=1024）；`sxpl_tool_common.hpp` 的 groups 列表加入该组（BLAPO 支持 G≤8）。
- `sxpl4d_model.cpp`：`add_vec_p/add_small_p` 增加可选 `gid` 参数；**`w_rel_head [7,C_ev]` / `b_rel_head [7]` 改挂 gid=5**（原在 gid=4 与所有 bias/norm 共用）。
- `model_train.cpp`：`make_lr_vec` 增第 6 项；新增 CLI **`lr_ast`**（默认 = base_lr）；train_log JSONL 增 `lr_ast` 字段；`task_status.json` 的 `lr` 数组扩为 6 元。
- `scripts/run_p11_experiments.py`：P1-1 实验脚本。

### 4.2 实验结果（起点 P2 final.sxw，seed 20261214，B=64 n_chunks=16；only_c=6，lw lm1.0 ast0.2 stable0.1，lr=0.003，warmup=10 cosine min 0.2，val=20 batches，val_every=50）

| 实验 | 步数 | loss_ast | val ast_top1 | **val ast_bal** | val_lm_ce |
|---|---|---|---|---|---|
| `p11_lrast02_300` (lr_ast=0.02) | 300 | 1.954→1.042 | 0.8042 | **0.6274** | 6.82 |
| `p11_lrast005_300` (lr_ast=0.05) | 300 | 1.954→0.711 | 0.9580 | **0.9610** | 6.84 |
| `p11_joint_recover_250`（从 rast005 出发，全 60 桶 `stage_lw=joint`，`ast_every=4`，`allow_cons=1 cons_rows=16`，`lr_ast=0.01`，lr=0.003，250 步 = 8.19M token） | 250 | — | **0.9464** | **0.9653** | **6.1395** |
| `p11_joint_cont_250`（接上，`ast_every=6`，250 步 = 8.19M token） | 250 | — | **0.9347** | **0.9594** | **6.0472** |

> `p11_lrast02` 逐 val 点：step50 bal 0.140 → 100 0.145 → 150 0.193 → 200 0.325 → 250 0.532 → 300 0.627（线性上升）。
> `p11_lrast005`：step50 0.152 → 100 0.366 → 150 0.806 → 200 0.896 → 250 0.920 → 300 0.961（接近饱和）。
> 仅 only_c=6 训练时 LM CE 升高到 6.82–6.84（只喂结构桶的预期副作用）；joint 恢复 250 步即降到 6.1395、再 250 步到 6.0472（**均优于 P2 基线 6.2166**）。
> `val_top1`（LM）：P2 基线 0.1305 → recover 0.1516 → cont 0.1509。

### 4.3 生成诊断对比（4 prompts × 256 greedy，`runs/v02/gen_diag/`）

| ckpt | entropy@last16 | top1_p@last16 | p_repeat@last16 | CJK 比 | 符号比 | 末态范数（4 prompts） |
|---|---|---|---|---|---|---|
| P2 | 3.29 | 0.51 | 0.66 | 0.19 | 0.67 | 22.9 / 24.9 / 24.8 / 23.5 |
| P3 | 5.50 | 0.28 | 0.40 | 0.68 | 0.32 | 25.1 / 23.0 / 24.4 / 24.7 |
| v02cand（recover） | 3.77 | 0.39 | 0.57 | 0.50 | 0.38 | 23.7 / 24.2 / 23.2 / 23.0 |
| **v02cand2（cont=最终候选）** | **4.70** | **0.32** | **0.49** | **0.71** | **0.29** | 25.6 / 23.6 / 23.0 / 24.7 |

> TF vs AR 仍全部 max_diff=0（cos=1）。生成指标全面好于 P2；复读率仍 0.49（P3 为 0.40）、状态范数仍偏高（真实文本参考 21.87）→ P0-3 的“不再复读”尚未完全达标，结构侧已达标。

### 4.4 v0.2 候选检查点
- 路径：**`K:\SXPL4D\runs\v02\v02_candidate\ckpt\final.sxw`**（= `p11_joint_cont_250/ckpt/final.sxw` 的拷贝，176,818,884 bytes）
- 来源链：P2 final.sxw → `p11_lrast005_300`（only_c=6，lr_ast=0.05，300 步，8.19M tok）→ `p11_joint_recover_250`（joint，250 步，8.19M tok）→ `p11_joint_cont_250`（joint，250 步，8.19M tok）
- 指标（val，20 batches）：`val_lm_ce=6.0472`、`val_top1=0.1509`、`ast_top1=0.9347`、`ast_bal=0.9594`。

---

## 5. 未完成 / 下一步（按优先级）

1. **继续 joint 训练**：cur 每 250 步（~5.3 min）val_lm_ce 仍稳定下降（6.14→6.05）；可继续从 `v02_candidate` 跑更长（目标 2 亿/20 亿 Token 需 ~21h+ GPU 时间，本轮未启动）。建议 `ast_every=8` 左右、`lr_ast=0.005~0.01` 维持 AST 能力。
2. **P0-3 → 生成质量**：复读（0.49）与状态范数漂移（23–25 vs 21.9）未根治。基线对比：结构训练（本轮的 P1-1）让指标明显改善但仍不够；下一步可测试：推理期 repetition penalty（低成本）、训练期状态范数/漂移正则、以及文档 2 的 Delta Rule / Fast-Slow state / 曲率感知 AST（G1/G2 均未开始）。
3. **P1-3 长程检索**：64→1024→2048 分级验收未做。
4. **P1-2 继续**：`ast_agg_bwd` 剩余 10.37ms/chunk（compute_KV 3.08 / dh_exact 1.80 / dw_edge_VM 1.69 / linear_fwd_dwrel 1.48 / linear_dgrad 0.82）；per-edge fused 已证明不优（见 §3.3-3）；node 级其余热点还有 4 个 `[8192,2048]` ~2ms 节点等。
5. 20 亿 Token 正式扩训：待以上稳定后再启动。

---

## 6. 复现命令（PowerShell，PATH 含 ROCm）

```powershell
$env:PATH = 'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + $env:PATH
# P0 回归（19/19）
& K:\SXPL4D\build\test_p0.exe
# 阶段计时（单步，SXPL_AGG_TIMING=1 打印 6 阶段；SXPL_AGG_FUSED_KV=1 试融合；SXPL_AGG_NEW_DGRAD=1 试 k_ast_M_edge）
$env:SXPL_AGG_TIMING='1'
& K:\SXPL4D\build\sxpl_train.exe mode=train out_dir=K:\SXPL4D\runs\v02\probe B=64 a=1 n_chunks=16 seg_chunks=1 lr=0.003 min_lr_ratio=0.2 decay=cosine warmup_steps=1 max_steps=1 val_every=0 log_every=1 bucket_persist=1 allow_cons=0 init_sxw=K:\SXPL4D\runs\P2_sxpl_100M\ckpt\final.sxw ckpt_every=0 stage_lw=warmup
# 稳态逐节点剖析（跳过前 3 个 chunk）
$env:SXPL_NODE_PROF='1'; $env:SXPL_NODE_PROF_SKIP='3'; $env:SXPL_TIMING='1'
# P1-1 两臂
python K:\SXPL4D\scripts\run_p11_experiments.py p11_lrast02_300 p11_lrast005_300
# joint 恢复/续训（示例：从 v0.2 候选继续）
& K:\SXPL4D\build\sxpl_train.exe mode=train out_dir=K:\SXPL4D\runs\v02\cont B=64 a=1 n_chunks=16 seg_chunks=1 bucket_persist=1 stage_lw=joint lr=0.003 lr_ast=0.01 min_lr_ratio=0.2 decay=cosine warmup_steps=10 seed=20261214 val_batches=20 log_every=25 max_steps=250 val_every=50 ckpt_every=250 allow_cons=1 cons_rows=16 ast_every=6 init_sxw=K:\SXPL4D\runs\v02\v02_candidate\ckpt\final.sxw
# 生成诊断
& K:\SXPL4D\build\sxpl_infer.exe mode=diag model_kind=sxpl ckpt=K:\SXPL4D\runs\v02\v02_candidate\ckpt\final.sxw input_jsonl=K:\SXPL4D\data\continuation_prompts.jsonl limit=4 max_new=256 temp=0.0 top_k=1 out_json=K:\SXPL4D\runs\v02\gen_diag\diag_v02cand2_greedy.json
python K:\SXPL4D\scripts\analyze_gen_diag.py K:\SXPL4D\runs\v02\gen_diag\diag_v02cand2_greedy.json K:\SXPL4D\runs\v02\gen_diag\diag_v02cand2_greedy_summary.json
```

## 7. 本轮产物索引（`runs/v02/`）
- `v02_candidate/ckpt/final.sxw`（最终候选）
- `p11_lrast02_300/`、`p11_lrast005_300/`、`p11_joint_recover_250/`、`p11_joint_cont_250/`（训练日志 train_log.jsonl / val_log.jsonl / ckpt）
- `p11_summary.json`（两臂汇总）、`p11_smoke/`
- `gen_diag/diag_{P2,P3,v02cand,v02cand2}_greedy.json(+_summary.json)`
- `agg_timing_B64*.log`、`agg_node_timing.log`、`prof_node_steady.log`、`bridge_probe1.log`、`speed_after_kM20/`、`speed_after_ddrel20/`、`speed_after_fusedkv20/`
- `logs/p11_*.log`、`logs/p11_runner.stdout.log`、`logs/p11_joint_*.log`
- 脚本：`scripts/run_p11_experiments.py`、`scripts/analyze_gen_diag.py`、`scripts/run_e0_experiments.py`
