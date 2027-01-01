# SXPL-4D 速度 / 吞吐再提升调查（2027-01-01，1B 训练进行中）

> 测量时 1B 训练（PID 7936）在跑，所以绝对耗时约被放大约 1.5×（单独时 chunk 内层 bwd 52.8ms，现在探针测到 ~77ms）。**看相对占比**。

## 0. 现状（`runs/v03_train1B/train_log.jsonl`，step 401）

| 项 | 数值 |
|---|---|
| step_ms | **1,300 ms**（32768 tok/step → **25.2K tok/s**） |
| fwd_ms | 378 ms（29%） |
| bwd_ms | 908 ms（70%） |
| blapo_ms | 2.0 ms（0.15%） |
| 其它（loader/zero_grad/sync） | ~12 ms（<1%） |
| 每 chunk（16 chunks/step） | fwd ≈23 ms，bwd ≈53 ms（单独）/ 77 ms（抢卡时） |
| GPU | RX 7900 XT（gfx1100，84 CU），ROCm 7.2；**本机没有装 rocprof** |
| 已测 | B=64 26.2K；B=128 25.8K（无增益）；B=256 OOM（23.6GB > 预算） |

## 1. 节点剖析（`SXPL_NODE_PROF=1, SKIP=3` 刚重测，ddrel kernel 之后）

sync-sum 87.3 ms / 122 节点（抢卡下；换算单独约 58 ms）。
Top 20（ms）：

| 排名 | 节点 | 形状 | 耗时 | 疑似对应 |
|---|---|---|---|---|
| 1 | idx 36 | [8192,2304] | 10.7 | `ast_agg_bwd` 整节点（ddrel 优化后从 13.45 降下来） |
| 2-6,9 | idx 30/32/34/29/33 | [294912,64]/[7]/[1]/[16]/[7] | 3.92/3.26/2.53/1.92/1.36 | ast 聚合中间量（E=B·A·K=294912） |
| 3-8 | idx 89/88/107/71/53/69/51/105 | [8192,2048] ×8 | 2.98+2.86+2.48+2.27+2.21+1.77+1.56+1.41 = **17.5** | sxA/sxB 2048 宽分支的 rational（fwd/bwd） |
| 10,11,13,15,17,18,19 | idx 19/[8192,768]×6 | [8192,32] 1.98；[8192,768] ×6 ≈ **9.9** | 主干 rat_sx / rat_oa（768 宽） |
| 其它 102 个节点 | 各种小 op | — | 合计 ≈35.6（均 0.35） | elementwise/norm/gather/… |

**结论：bwd 的耗时主要在三处**——① `ast_agg_bwd`（~10.7）；② rational 系 kernel（[8192,2048]+[8192,768] ≈27ms，抢卡数）；③ 102 个小节点的长尾 ≈35ms。

## 2. 候选优化（按 收益/成本 排序）

### ★1. `k_rational_bwd` 并行度太低（改 2 行 launch，最低成本）
`kernels/rational/rational_kernels.hip`：
- `grid = (ceil(C/256), min(16, M))`。C=2048 → 8×16 = **128 blocks**；**C=768 → 3×16 = 48 blocks**；C=512→32；C=256→16。7900XT 有 84 CU → 768/512/256 宽度时**连 1 block/CU 都不到**，延迟完全藏不住。
- 每个线程还要顺序 loop `M/16 = 512` 行，每行 3 个超越函数（rsqrt / exp·log(softplus) / sigmoid）+ 4 个除法；结尾每线程 12 个 `atomicAdd`。
- **方案**：`grid.y` 从 16 提到 64/128（M 切更细）；da/db 先在 block 内 shared 归约再每 block 一次 atomicAdd（现在是每线程 atomic）；dgamma/dshift 可改为 block 内归约后再 atomic。
- **预期**：rational 相关节点占 bwd 约 1/3，若带宽/占用率修好降 30–60%，**省 5–10 ms/chunk → 整步 +8–15% 吞吐**。
- 验证：改完跑 `test_p0`（19/19 对拍）+ `SXPL_NODE_PROF` 对比 [8192,2048]/[8192,768] 节点耗时。

### ★2. GEMM 后端：现在只用 rocBLAS，可换 hipBLASLt（中成本）
- `backends/hip/hip_backend.cpp` 的 `gemm_bf16` / `bmm_bf16` 全是 `rocblas_gemm_ex(..., rocblas_gemm_algo_standard, ...)`，**完全没走 hipBLASLt**（系统里 `hipblaslt.dll` 已装）。
- gfx1100 上 hipBLASLt 对 BF16 GEMM 通常比 rocBLAS Tensile 默认解快；且 hipBLASLt 支持**运行时自动 tuning**：`HIPBLASLT_TUNING_MODE=tune` + `HIPBLASLT_TUNING_CACHE_PATH=tuning.txt`（首次见 shape 时 benchmark 候选并把最优解写入 cache，之后 `cache` 模式复用）。
- **方案**：封装 `linear_fwd`/`linear_dgrad`/`linear_wgrad_accum` 的 hipBLASLt matmul，对拍 P0 数值；或先只对几个大 shape（[8192,2048,768] 等）启用。
- **预期**：GEMM 占 bwd 相当比例，若干 %–20% 取决于 rocBLAS 默认解在本机是否已经最优——需实测。
- 参考：hipBLASLt 文档 `HIPBLASLT_TUNING_MODE` / `HIPBLASLT_TUNING_CACHE_PATH` / `HIPBLASLT_TUNING_FILE`。

### ★3. 小节点长尾：elementwise 融合 + HIP Graph（中成本，可能大）
- 122 节点/chunk ×16 chunk ≈ 2000 次 kernel launch/step；102 个小节点合计 35.6 ms（抢卡）/ ~24 ms 单独 → 占单 chunk bwd 45%。
- 方向：(a) 把相邻 elementwise 链（add+scale+mul_rows+sigmoid 之类）合成多输入 kernel；(b) **HIP Graph capture** 整个 chunk 的 kernel 序列（每 chunk 形状完全固定），回放可消掉 launch overhead 与 CPU 侧调度。
- 先要确认长尾里多少是 launch overhead、多少是真计算（本机没有 rocprof，可以用 `SXPL_NODE_PROF` 的 sync-sum vs 实际 bwd 差值 ± kernel 剖析近似，或装 rocprof 再测）。

### ★4. `ast_agg_bwd` 剩余的 10.7 ms
- 已知 6 阶段（ddrel 优化后）：`compute_KV 3.08` / `dh_exact 1.80` / `dw_edge_VM 1.69` / `linear_fwd_dwrel 1.48` / `linear_dgrad 0.82`（+ddrel 1.49）= 合计 ~10.4 ms。
- 已经试过并否掉的两条：三合一（6.66 vs 6.25）、`k_ast_M_edge` 融合（1.61 vs 0.82）。
- 下一步可看 `compute_KV` 对应的 [294912,64] 3.9 ms：E=294912 个 per-edge 中间量的读写是否可 BF16 化/复用 buffer；`dh_exact` 的分块循环能否加大 ILP。

### ★5. 结构级：Event Encoder 跨 chunk batching（大方向，成本高）
- `encode_chunk_events` 只依赖该 chunk 的 token ids（不依赖 H 状态）→ 16 个 chunk 可一次并成 M=32768 的大 GEMM，提高 Tensor Core 利用率并摊薄 launch 开销。
- 先量：目前前向没有逐节点剖析，可在 fwd 里打时间戳估它占比再决定。
- 这也是文档 2 里 “Folded Block Layout（把共享关系的节点成块做批量 GEMM）” 的最近落地之一。

### ★6. 微项（几乎零成本）
- `val` 每次 20 batches 走 `train_step`（含 backward，20×1.3s=26s/次 ×16 次 ≈7 min/11h）；改成 `eval_loss`（无梯度）可减半 → 省 ~3 min（0.5%）。
- 每步 fwd/bwd/blapo 以外 ~12 ms：数据装载/zero_grad 可预取 overlap。
- 曾经失败的方案不要重试：`k_ast_M_edge`、fusion 三合一、B>64。

## 3. 建议执行顺序（1B 训练结束后）
1. rational_bwd 并行度（改 launch 2 行 + block 归约），P0 对拍 + node-prof 对比 → 快、可能大。
2. hipBLASLt 替换（先大 shape 试点，再全量）。
3. 小节点融合 / HIP Graph。
4. ast_agg 内部继续 + Event Encoder batched。
5. 每项都先 `test_p0.exe` 19/19 对拍再上训练。

## 4. 现在别做
- 1B 训练在跑（PID 7936，~11h），**不要重编 `sxpl_train.exe`**（文件被占用）、不要并发跑 GPU 大任务。
- 当前进度：step 401 / 30518，25.2K tok/s，fwd 378 / bwd 908 / blapo 2.0 ms。
