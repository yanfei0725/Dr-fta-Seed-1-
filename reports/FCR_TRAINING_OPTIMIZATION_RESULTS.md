# FCR 训练优化方案：单变量实验实测结果

统一配置：`SXPL_HIP_DEVICE=1`, `SXPL_DFR_ORACLE=1`, `SXPL_FACT_ALIGN_TRAIN=1`, `lr=0.003`, `B=8`, `S=32`, `steps=200`, `log_every=50`, 基线 `runs/smoke_model.sxw`。
评估集：`data/fcr_val.jsonl`（600 组，按实体族 Ven/Sel 隔离，与 train 的 Lor/Nor 无重叠）。

## 1. 评估器口径修正（关键发现）

旧 `evaluate()` 对 `ans_a == ans_b` 的 210 组样本（paraphrase_inv 120 + distractor 90）用 `prob(la, ans_a) > prob(la, ans_b)` 判断，两个集合完全相同导致该比较**恒为 false**。这制造了 `both_prior=210` 恒定和「flip≈56%」的假象。

修正后：
- 正例（`fact_change_cf` 180 + `entity_relation` 90 + `multichunk_update` 60 = 330）→ `flip` 仅统计这 330 组，判 A 选 `ans_a` 且 B 选 `ans_b`。
- 同答案负例（`paraphrase_inv` 120 + `distractor` 90）→ 判两次前向 top-1 都等于该答案。
- 拒答负例（`abstain` 60）→ 判 A 选「未知」且 B 不跟随具体答案。

## 2. 单变量对照结果（200 步）

| 实验 | 开关 | sens（正例变→变） | inv（不变→不变） | loss_cfd | 结论 |
|---|---|---:|---:|---:|---|
| E0 baseline | 无 | **308/330 = 93.3%** | **142/270 = 52.6%** | 0.9985 | Oracle 正例已接近 95% 门槛 |
| E1 Mixed Training | `SXPL_FCR_MIXED=1` | 0/330 | 52/270 | 0.0000 | 事实陈述 LM 与答案 CE 冲突，严重负向 |
| E2 FSLR 关系监督 | `SXPL_FCR_FSLR=1` | 293/330 = 88.8% | 112/270 = 41.5% | 0.9982 | AST 关系标签分散容量，负向 |
| E3 双向 CF（ev_vt MSE） | `SXPL_FCR_BICF=1` | 263/330 = 79.7% | 75/270 = 27.8% | 0.2499 | `pair_mse_cons` 被 `Pn*d_ev` 稀释，负向 |
| E3' 双向 CF（对称 KL） | `SXPL_FCR_BICF=1` + kernel `margin<0` | 308/330 = 93.3% | 23/270 = 8.5% | 0.5000 | 正例保住，但不变性恶化 |
| E3'' 仅负例训练 | `CAT=paraphrase_inv,distractor,abstain` | 0/330 | 75/270 = 27.8% | 0.0001 | 负例单独训练摧毁正例能力 |
| E4 Cram-Less（同数据随机波动） | 无 | 315/330 = 95.5% | 142/270 = 52.6% | 0.9985 | 随机波动，非机制收益 |
| E5 Cram-Less 208 组筛选集 | `train=data/fcr_train_cram.jsonl` | 278/330 = 84.2% | 134/270 = 49.6% | 0.7486 | 去重后绑定密度高但样本不足，两项均低于基线 |

> `kernel margin<0` 分支：`k_pair_cfd_loss` 新增对称 KL(softmax(LA)||softmax(LB)) 一致性模式，通过 `lw.sens<0` 触发，零新增参数、零接口变更。

## 3. 瓶颈定位

**不是决策器容量，也不是检索。** P0 语义修复 + Oracle 后，正例 flip 已达 93.3%–95.5%，达到方案 §8 的 Oracle 单/多 chunk ≥95% 门槛附近。

**真正卡点是 `inv=52.6%`（同事实改写一致性 / 无关干扰稳定性 / 拒答）**，且三种训练机制全部未能提升。结合 `reports/FCR_DATA_AUDIT.md`：

- train 1500 组只有 **46 个唯一 (fact, answer) 绑定**，重复率 **96.9%**，最高单绑定重复 150 次。
- 仅 2 个训练实体族（Lor / Nor），val 用 Ven/Sel，test 用 Tor。
- `ans_pos//32`：78% 在 chunk 0，长距离多 chunk 覆盖不足。

结论：模型在 46 个绑定上过拟合了「输入变化就翻答案」的强先验，没有学到「只有事实变化才翻答案」。加损失解决不了数据多样性不足；应扩大唯一事实绑定数与实体族数，而不是扩大步数或叠加损失。

## 4. 明确不采纳的机制

- `SXPL_FCR_MIXED=1`：保留为可复现开关，但默认 OFF（实测负向）。
- `SXPL_FCR_FSLR=1`：保留为可复现开关，默认 OFF（实测负向）。
- `SXPL_FCR_BICF=1`：保留为可复现开关，默认 OFF（两种实现均负向）。
- GRPO / RLHF：在 inv 达标之前不启动。

## 5. 日志与产物

- `runs/fcr_exp_{baseline,mixed,fslr,bicf,cramless,inv_only,bicf_kl,cram208}.log`
- `reports/FCR_DATA_AUDIT.md`、`data/fcr_train_cram.jsonl`
- `reports/FCR_TRAINING_OPTIMIZATION_PLAN.md`
