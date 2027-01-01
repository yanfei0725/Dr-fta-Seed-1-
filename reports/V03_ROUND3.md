# SXPL-4D v0.3 第三轮推进报告（2027-01-01）

## 0. 结论一览

| 项目 | 状态 | 关键数据 |
|---|---|---|
| ② hipBLASLt GEMM 后端 | 已实现并通过 P0（20/20），**实测更慢，默认切回 rocBLAS** | rocblas 1311.8ms vs hipBLASLt 1383.8ms / step（+5.5%） |
| G1 曲率感知 AST | **已实现上线**（热启动精确等价，P0 校验通过） | P0：`mean_abs_diff=0.001027`；代价 ≈ +2.4% 步时（~30ms） |
| A（梯度累积 a）扫描 | 已测，**无吞吐收益** | a=2：23.4K vs a=1：24.95K tok/s（真实值） |
| pure_tok/s 口径修正 | 已修 | 旧公式对 a>1 虚报 a 倍，现按 `a*acc_ms+blapo` 计 |
| ③ HIP Graph | 未做（社区数据证明收益 ≤1%） | gfx1100 每次 launch 3.15µs → graph 2.83µs（1.12×） |
| ④/⑤ ast_agg_bwd / Event Encoder 批处理 | 未做（见 §5） | — |
| G3 Fast/Slow state | 未做（需改 state 管线，见 §5） | — |
| P0-3 根治 / P1-3 复测 | 未做（待 5B 训练出结果后） | — |
| 5B 续训（run3） | **已启动** | 从 step4000 ckpt 续跑，step 4001→152588，25.25K tok/s |

---

## 1. G1 曲率感知 AST（已上线）

设计（最小侵入、可热启动）：
- 新 kernel `k_ast_edge_curv`（`kernels/propagation/graph_kernels.hip`）：按 (b,a) 一行一个 block，把 K=36 个邻居单位位置放 LDS，
  对每条边 e=(i→j) 计算离散聚类系数
  `c_e = 2 * #{m≠k : cos(j,m) >= cos(i,j)} / (K'-1) - 1`，`c_e ∈ [-1,1]`
  - `c_e > 0`：j 落在 i 的稠密三角簇内（冗余聚合）
  - `c_e < 0`：j 是孤立桥邻居（信息瓶颈，应加权）
- 注入方式：`ef_pre = linear(edge_feat, w_ef1, b_ef1) + linear(c_e, w_curv, None)`，`w_curv [64,1]` **零初始化**，
  曲率只走一条标量→64 通道的可学习门，不改 `edge_feat`（16 维）也不改 `w_ef1` 形状。
- 接口：`Backend::ast_edge_curv`（HipBackend 实现；CPU 后端未实现，有默认 throw）。
- 热启动等价性验证：`sxpl_infer mode=diag` 在 v02_candidate 上开/关曲率，除耗时外 **所有 logit/state 字段完全一致**（`identical` 仅时间字段不同）。
- P0 新增校验：`G1 ast_edge_curv HIP vs host reference | mean_abs_diff=0.001027`，`test_p0` **20/20 PASS**。
- 开关：`SXPL_CURV_AST=0` 关闭。

代价：曲线 kernel + 2 个瘦 GEMM + [E,64] 中间激活，实测 step 1311.8ms（含曲率） vs 1282ms（旧基线）≈ +2.4%。

## 2. ② hipBLASLt（已实现，未启用）

- `backends/hip/hip_backend.cpp`：新增 `lt_gemm()`（shape 缓存 plan、heuristic 选 algo、workspace 复用、strided batch 用
  `HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT/STRIDED_BATCH_OFFSET`），`gemm_bf16` / `bmm_bf16` 先尝试 hipBLASLt，失败按 shape 回退 rocBLAS。
- `scripts/build.ps1` 链接 `hipblaslt.lib`。
- 环境变量：`SXPL_GEMM=rocblas|auto|hipblaslt`（默认 `rocblas`）。
- 数值：P0 19→20 项全 PASS（hipBLASLt 路径对 bf16 输出与 f32 累加 dw 都正确）。
- 性能（同权重同配置 35 micro-step）：

| 配置 | step_ms | fwd | bwd | pure tok/s |
|---|---|---|---|---|
| rocblas, curv=1 | **1311.8** | 376.2 | 915.3 | **24947** |
| hipBLASLt(auto), curv=1 | 1383.8 | 416.0 | 957.0 | 23647 |
| hipBLASLt(auto), curv=0 | 1351.4 | 412.1 | 928.3 | 24213 |
| hipBLASLt(auto), curv=1, a=2 | 1399.9/微步 | 429.0 | 959.5 | 23404 |

→ **hipBLASLt 在本机 gfx1100 + 本模型形状上比 rocBLAS 慢约 4–5%**，回退为 rocBLAS。
（社区线索：rocBLAS 真正的问题在于 gfx1100 的 **solution table 选型**，可用 `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` 覆盖特定形状拿到 ~2.18×，
见 ROCm/rocm-libraries#10783——这是比换库更值得试的下一步，但需要针对本模型形状生成 override 表。）

## 3. A（梯度累积 a）对吞吐的影响

- 旧口径 bug：`pure_step_s = (acc_ms + blapo_ms)/1000`，而 `acc_ms` 已除以 `a_accum` → a=2 时 pure_tok/s 虚报 2 倍。
  已改为 `(a_accum*acc_ms + blapo_ms)/1000`（`tools/model_train/model_train.cpp`）。
- 真实测量：a=1 → 24.95K tok/s；a=2 → 23.4K tok/s（更慢，不是更快）。
- 原因：单步 32768 token 里 BLAPO 更新只占 ~1.9ms，a 翻倍省不下时间；而 a=2 只是让**有效 batch 翻倍**（65536/更新），
  吞吐不升，收益只剩"更大 batch 的梯度更稳"——需要单独对照实验，且 5B 预算下不值得现在切。
- 结论：**保持 a=1**。

## 4. 社区提速调研结论

1. **HIP Graph（③）不值得做**：TheRock issue #9241 / ROCm issue #6409 的实测，RX 7900 XTX (gfx1100) 每次 dispatch
   stream-loop 3.152µs、graph-replay 2.826µs（1.12×）；2000 launch/step 的全部开销约 6.3ms/step（0.5%），
   即使完全消掉也 <1%。所谓"102 个小节点 35.6ms"是真实 kernel 执行时间不是 launch 开销。
2. **rocBLAS solution override（值得下一步试）**：gfx1100 的 Tensile 表是 512 点合成网格，漏掉常见方形形状；
   bf16 NT 2048³ 用 `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` 换 `MT64x64x32 GLVWA8 WG[32,4,1]` 可从 548.5µs → 251.2µs（2.18×）。
   本模型的 bwd 大 GEMM 正好是 [8192,2304]×[2304,768] 这类方整形状，值得为本模型实际形状扫描 `rocblas_gemm_ex_get_solutions()`
   并选最优解（注意 issue 里提到 get_solutions 的 index 与 override 文件 index 编号不一致）。
3. **小 kernel 长尾不走 graph，走融合**：本轮未新增融合（此前 k_ast_M_edge / 三合一 kv_dwedge_dwrel 均已被证否）。
4. （检索到但与本机无关）llama.cpp 上 graph 对 decode 只有 +0.4%~1%；gfx1100 的 ROCm 7 动态加载/注册开销、Mesa RADV 对比等。

## 5. 未做项与原因

| 项 | 状态 | 原因 / 前置 |
|---|---|---|
| ③ HIP Graph | 不做 | 社区实测收益 ≤1%，实现/调试成本远大于收益 |
| ④ ast_agg_bwd 剩余 ~9.75ms | 未做 | 剩余大头 compute_KV(3.08) / dh_exact(1.80) / dw_edge_VM(1.69)；此前融合尝试均变慢，需要重新设计而非重试 |
| ⑤ Event Encoder 跨 chunk batching | 未做 | 需要把 outer_ag 编码变量做跨 chunk 批 GEMM + 切视图进 autograd，改动面大（需同时改 train/eval/infer 的图），本轮时间不足 |
| G3 Fast/Slow state | 未做 | 需要在 train_step / eval_loss / forward_logits_only / NativeGenerator / ckpt 全链路新增第 4 个 carry 状态张量，风险高；为不破坏 5B 续训，延期 |
| P0-3 根治（p_repeat 0.49、状态范数 23–25） | 未做 | 需训练期正则/架构改动 + diag 对照；5B 正在跑，改动需下个 ckpt 才能续 |
| P1-3 长程检索复测 | 未做 | 待 5B 训到一定步数后复测（现有 v02_candidate 为 0/6） |

## 6. 0.5B 续训（run3，已按用户更正改为 0.5B 预算）

> 更正（15:54）：先前把“5B”理解成 50 亿 token，误设 `max_steps=152588`（5B），跑了 ~6 分钟（300 步）后停止并归档到
> `runs\v03_train5B_wrong5B_aborted\`；现按 **0.5B token**（5 亿）重启，`max_steps=15259`（=0.5B / 32768），从同一 ckpt_step4000 续（权重未丢）。

- 目录：`K:\SXPL4D\runs\v03_train5B\`，PID 1452，启动 15:54:15。
- 续跑来源：`runs\v03_train1B_run2\ckpt\ckpt_step4000.sxw` + `ckpt_step4000.blapo`（权重与 BLAPO 状态都保留，不丢弃）。
- 参数：`start_step=4001 tokens_offset=131072000 max_steps=15259`（=0.5B token 总预算），
  B=64 a=1 n_chunks=16 seg_chunks=1，joint，lr=0.003（cosine，min 0.2；step4001 时 lr≈0.00262，末段降到 ~0.0006），lr_ast=0.01，ast_every=8，cons_rows=16，
  val_every=2000，ckpt_every=4000，seed=20261214。
- 本轮启用的网络改动：G2 Delta 门控（w_delta/b_delta）+ **G1 曲率感知 AST（w_curv，零初始化）**；GEMM 后端 = rocBLAS。
- 稳态：step 4051 时 **25.14K tok/s，step 1301.3ms（fwd 375.2 / bwd 915.8）**，VRAM 8.60GB。
- 预算 ETA：剩 ~11.2K 步 ≈ **4.05 小时**（约今天 20:00 完成）。
- 历史 val：step 2000：val_lm_ce 5.8456 / top1 0.1578 / ast_top1 0.9091 / ast_bal 0.9575；
  step 4000：val_lm_ce 5.9315 / top1 0.1483 / ast_top1 0.9161 / ast_bal 0.9116（LM 有回抬，ast_bal 下降，继续观察）。

## 7. 定时汇报

- 已创建本地定时任务「SXPL-4D 训练进度汇报」，每小时第 7 分钟触发（首次 2027-01-01 16:07），
  汇报 step/进度/tok-s/ETA/最近 val/ckpt/进程存活与报错尾行。
