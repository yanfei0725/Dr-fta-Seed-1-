# SXPL-4D v0.3 第四轮报告（2027-01-01）

对象：`runs\v03_train5B\ckpt\final.sxw`（step 15259，0.5B 续训完成）。本轮：P0-3/P1-3 复测、G1 曲率融合 kernel、G3 Fast/Slow 双 bank 状态。

## 0. 结论一览

| 项目 | 状态 | 关键数据 |
|---|---|---|
| P0-3 生成诊断（带 SXPL_REP_PENALTY） | 已复测 | p_repeat@last16：base 0.4768 → rep1.25 **0.401**（最好）；1.35 反效果 0.4942；状态范数稳定，TF/AR maxdiff=0 |
| P1-3 分级 needle 复测 | **FAIL** | 4 组（plain/tagfmt × base/rep125）5 个长度档全部 0/6 strict、0/6 digit |
| G1 曲率融合 kernel | 已上线 | 残余代价降到 +6.6ms（+0.65%）；融合相对旧 linear+add 省 **−29.5ms/step**（+3.0% tok/s） |
| G3 Fast/Slow state | 已实现，**seg_chunks=1 下学不动** | seg1：γ 梯度恒 0（鞍点）；seg4：γ 有梯度；代价 +26.8ms(+2.7%) @seg4；VRAM 9.59→17.51GB |
| model_test | 通过 | 修正测试里 BLAPO 分组缺 ast_head 组后，exit=0，全链路默认开 G3+G1 |

## 1. P0-3 复测（mode=diag，4 prompts×256 greedy，temp=0 top_k=1）

| 配置 | p_repeat@last16 | entropy_last16 | CJK ratio |
|---|---|---|---|
| base | 0.4768 | 4.3445 | 0.7927 |
| rep 1.15 | 0.4466 | 5.05 | 0.764 |
| **rep 1.25** | **0.401** | 5.45 | 0.770 |
| rep 1.35 | 0.4942 | 4.74 | 0.761 |

- 参考状态范数均值 17.09（8 个参考 chunk min 16.01 / max 19.09），生成过程 chunk 范数 19.09→16.01 逐 chunk 收敛，**0.5B 后范数漂移消失**。
- base 的 TF 重算 vs AR 逐 token：logits/state maxdiff 全 0（cos=1）。
- 结论：rep=1.25 是最好点（相对 base 降 15.8%），但 0.477→0.401 只是缓解；rep≥1.35 反而伤熵、复读回弹。

## 2. P1-3 分级 needle 复测（30 prompts：5 长度×3 深度×2）

对 `scratch`/run 用 `mode=batch_jsonl` 跑 4 组（plain/tagfmt × base/rep125），`scripts\score_p13_needle_graded.py` 评分：

- 4 组 × 5 长度档 × 6 条：**strict 0/6、digit-only 0/6 全程**（合计 0/30）。
- 输出特征：64–1024 长度答非所问（输出训练记忆模板“公司董事长…”），2048 长度崩成乱码字符流。说明**长程检索能力尚未形成**，与答案格式（plain/tagfmt）或 rep penalty 无关 → 仍 FAIL。

## 3. G1 曲率融合（fused curv-add kernel）

- 新增 `k_curv_add_fwd/bwd`（`kernels\reduction\basic_kernels.hip`）：`out[e,d] = x[e,d] + curv[e]*w[d]`，bwd 直通 dout + f32 atomicAdd 累加 `dw_curv[d] += Σ_e curv[e]*dout[e,d]`；替换原 `linear(curv,[E,1],w_curv[64,1]) + add` 的瘦 GEMM。
- 接口链路：`hip_kernel_api.h` → `backend.hpp` 虚函数 → `HipBackend`/`CpuBackend` → `ModelAutograd::curv_add` → `sxpl4d_model.cpp`；开关 `SXPL_CURV_FUSE=0` 回退旧路径。
- P0 校验：`G1 curv_add fwd+bwd HIP vs float ref & CPU` 通过（relL2 0.000842 / 0 / 0）。
- 空卡 A/B（step 15260 起 7 步探针，稳态 15262–15266，3 轮交错中位，seg_chunks=1）：

| 配置（seg_chunks=1） | step_ms | fwd_ms | bwd_ms | tok/s |
|---|---|---|---|---|
| no-curv | 1016.14 | 333.30 | 670.02 | 32248 |
| **G1 fused（G3 off）** | **1022.75** | 335.72 | 675.05 | 32039 |
| G1 old（linear+add） | 1052.23 | 341.06 | 697.60 | 31142 |
| G3 on（默认） | 1055.10 | 344.19 | 697.06 | 31057 |

→ 融合省 −29.5ms/step（旧 1052.2 → 1022.8，+3.0% tok/s）；残余曲率代价 +6.6ms（+0.65%）原 +37.5ms（+3.8%）。

## 4. G3 Fast/Slow 双 bank 状态

**参数**（`build_params`，gid=4，`init_weights` 特判在 b_delta 分支后）：`v_split`(0)、`a_decay_slow`(−12)、`a_decay_fast`(−2.5)；110→113 个参数，44,794,033→**44,796,337**。旧 ckpt 缺这 3 个参数时保留 init 值。

**数学**：H=S+F；S_old=h_old−f_old；e=h_k−H_old；β=bf16(σ(pre))；γ=tanh(v_split)；β_s=β(1−γ)，β_f=βγ；λ=1−σ(a)；S_new=λ_s S_old+β_s e，F_new=λ_f F_old+β_f e，H_new=S_new+F_new。热启动 v_split=0 → F≡0, λ_s≈1 → 精确退化为 G2 delta_lerp（loss 差 <1e-3）。

**实现**：`k_dual_update_fwd/bwd`（打包 [2M,D] 输出；bwd 出 dS/dF/dhk/dpre bf16 + 3 个 f32 参数梯度）；CPU 版；`ModelAutograd::dual_update`；`sxpl4d_model.cpp` 接线（`InnerOut::F_next`、leaf 4 `Fv_in`、`BridgeCtl` rF/oF/pF、`train_step` carry_F、`eval_loss`/`forward_logits_only` F_hold、`infer_chunk`/`make_initial_state_tensors` F、`sxpl_tool_common`/`model_eval`/`model_infer` 同步更新）。

**校验**：P0 新测试（HIP vs float ref relL2 0.001672/0.003327/0；HIP vs CPU 0.000001）通过，**P0 25/25 PASS**；新 `sxpl_infer.exe mode=diag` 在 final.sxw 上 TF vs AR maxdiff = 0；`test_model_gates.exe` 通过（seg=4 全链路，exit=0）。

**性能与显存（空卡探针，稳态 15262–15266 均值）**：

| 配置 | step_ms | fwd | bwd | VRAM |
|---|---|---|---|---|
| seg1 no-curv | 1016.14 | 333.30 | 670.02 | 9.59 GB |
| seg1 G1 fused | 1022.75 | 335.72 | 675.05 | 9.59 GB |
| seg1 G3 on | 1055.10 | 344.19 | 697.06 | 9.59 GB |
| seg4 no-curv | 994.39 | 331.55 | 656.60 | 17.51 GB |
| seg4 G1 fused | 996.88 | 332.07 | 658.90 | 17.51 GB |
| seg4 G3 on | 1023.67 | 336.97 | 680.71 | 17.51 GB |

**关键发现（G3 在现训练配置学不动）**：
- 探针用 seg_chunks=1（T-BPTT 每 chunk 截断），跑 7 步后 `v_split` 从 0 只到 ~1e-17（0→std 1e-4 在 seg4 才有），`a_decay_slow/fast` 精确不动。
- 原因：seg1 时上一 chunk 的 F 经 carry 拷贝被 detach；单 chunk 内 h_new=S_new+F_new，γ 只把同一份 βe 在 S/F 间分摊、**∂h_new/∂γ ≡ 0** → 梯度恒 0；`a_decay_fast` 梯度 ∝ F_old=0 也为 0。且 σ(−12)=6e-6 → a_slow 也近乎冻结。即 **seg_chunks=1 下 G3 天然是鞍点，需 seg_chunks≥2（跨 chunk BPTT）才学得到**。
- seg_chunks=4 实测：`v_split` 7 步移动 std≈9.8e-5（max 3.87e-4），`a_decay_fast` 微动（std 1.1e-6），`w_delta` 变动升至 1.9e-5（G2 学得更多）→ 梯度确实流经 F。
- 意外收益：seg4（B=64）步时比 seg1 更快（G3 on：1023.7 vs 1049–1055ms），因为每 step segment 数 16→4，省 12 次 carry 拷贝/桥开销；代价 VRAM 9.59→17.51GB（+7.9GB，20GB 卡可吃下但余量约 2.5GB）。

**既有现象（顺带核对）**：final.sxw 中 `w_ef1` 在 step8000/12000/15259 三处**完全一致**（疑似 BLAPO 分组/冻结或梯度为零）；`w_delta` 量级 ~1e-7、`b_delta` 精确=6、`w_curv` ~2.7e-6 → G2 门控与曲率小向量参数在 0.5B 里几乎没学到东西（BLAPO 对这些小向量组有效步长极小）。seg4 下 `w_delta` 变化更大，说明 BPTT 深度也影响它们的梯度量级。

## 5. 下一步建议

1. 下一轮续训建议直接 `seg_chunks=4` + G3 on + G1 fused：既能学 G3，步时还更快（~1024ms/step，≈32000 tok/s）；显存 17.5GB，需空闲卡独占。
2. 可选：把 `a_decay_slow` 的 init 从 −12 调到约 −6（λ_s=0.9975，τ≈400 chunk），否则慢 bank 衰减参数在可预见的训练量里等于冻结。是否破坏“精确 G2 退化”的热启动语义：只影响 λ_s≈1 的等价（−6 时 λ_s=0.9975 仍非常接近 1，且 v_split=0 时 F≡0，热启动等价仍然成立）。
3. P1-3 仍是能力空白（0/30），需靠更多长上下文数据/更长训练预算，不是格式或 rep penalty 的问题。
