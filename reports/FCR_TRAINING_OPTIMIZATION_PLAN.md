# FCR 训练优化方案：可复现性判定、SXPL 兼容改写与实验预算

适用对象：SXPL-4D（`50,201,974` 参数，含 CARM-X / HGM-X / SXPL-UGD / DFR / FCR 修复）。
前置条件：FCR P0 语义审计已通过（`reports/FCR_P0_SEMANTIC_AUDIT.md`），`ctx_ids` 已改为真正的答案候选 `cand_ids`，单批过拟合 150 步 flip=16/16 证明决策器容量足够。

## 1. 六项研究的可复现性判定

| 研究 | 原论文条件 | 能否直接复现 | SXPL 兼容改写 |
|---|---|---|---|
| Mixed Training（事实训练 + 问答混合） | Transformer 全序列 next-token LM，AdamW | **不能直接复现**：SXPL 用 BLAPO + 分块事件读出 + 512 节点状态，没有 token 级 KV Cache，且损失入口是 `train_step` 的 chunk Targets | `SXPL_FCR_MIXED=1`：同一批 B=8 中前 4 行只做事实陈述 LM（预测事实前缀非特殊 token），后 4 行做答案 CE。复用现有 `targets_lm_i32`，零新增参数 |
| Counterfactual Sensitivity Regularization（双向） | 对同一问题两版事实做 logit 差正则，Transformer 隐状态可直接对齐 | **部分可复现**：`pair_cfd_loss` 已有答案位置 margin，但只覆盖「事实变→答案变」，没有「无关变→答案不变」 | `SXPL_FCR_BICF=1`：正例（`fact_change_cf`/`entity_relation`/`multichunk_update`）走 `cfd+sens`；负例（`paraphrase_inv`/`distractor`/`abstain`）走 `pair_mse_cons` 对事件读出 `ev_vt` 的一致性约束。每步只选一种 regime，避免两损失互相抵消 |
| Data Augmentation for Contextual Faithfulness | 复述/加噪/换序，一般配合大规模通用语料 | **不能直接复现**：SXPL tokenizer/词表 `V=24000` 固定，无通用语料预训练底座 | `scripts/make_fcr_dataset.py` 已生成 3000 组六类数据（含 paraphrase_inv / distractor / abstain / cross_zh2en / cross_en2zh），按实体族隔离；`scripts/audit_fcr_data.py` 做 Cram-Less 筛选与去重 |
| FSLR First-Step Logical Reasoning | 先输出实体/关系/属性链再回答，需思维链数据 | **不能直接复现**：SXPL 没有自回归 CoT 生成数据，且答案要求单 token | `SXPL_FCR_FSLR=1`：复用已有 7 类关系 AST 头 `targets_ast_i32`，在答案前一个 token 标关系类别，`lw.ast=0.2`，零新增参数。属于「首步关系监督」的 SXPL 兼容替代，不是完整 CoT |
| Cram Less to Fit More | 减少重复样本、提高事实覆盖率，通常配合大规模数据池 | **可直接复现审计方法，但不能直接复现数据规模**：当前 FCR 仅 5 个实体族、46 个唯一事实绑定 | `scripts/audit_fcr_data.py` 量化事实覆盖率、重复率、实体频率、chunk 位置分布；按 `(cat, fact, answer)` 类内去重生成 `data/fcr_train_cram.jsonl`（208 组），每类保留全部唯一绑定 |
| When More Supervision Hurts | 单变量消融，逐项加损失看泛化 | **可直接复现** | `SXPL_FCR_MIXED/FSLR/BICF/CAT` 每个开关独立，一次只开一个；`SXPL_FCR_EXP` 固化实验名；日志输出 `loss / cfd / cons / ast / fwd_ms / bwd_ms / flip / sens / inv` |

### 明确不做及理由
- **GRPO / RLHF**：必须在监督学习把 Oracle flip 推到 ≥95% 之后才有意义；当前 200 步 62.5%，先做监督与数据。
- **完整 CoT 生成**：SXPL 当前评估协议要求单 token 答案，且 chunk 内无块级因果链，引入 CoT 会改变评测口径。
- **AdamW 对照臂**：按用户约定默认 BLAPO/自研优化器，不额外加 AdamW 臂。

## 2. 实验矩阵与预算

统一配置：`SXPL_HIP_DEVICE=1`, `SXPL_DFR_ORACLE=1`, `SXPL_FACT_ALIGN_TRAIN=1`, `lr=0.003`, `B=8`, `S=32`, `steps=200`, `log_every=50`。
单步约 1.0–1.5s（含评估时更久），200 步约 4–6 分钟/组；RX 7900 XT 20GB，显存约 12.6GB。

| 实验 | 开关 | 数据 | 数据量 | 预计计算量 |
|---|---|---|---|---|
| E0 baseline | 无 | `fcr_train.jsonl` → `fcr_val.jsonl` | 1500 / 600 | 200 步 ≈ 5 min |
| E1 Mixed Training | `SXPL_FCR_MIXED=1` | 同上 | 1500 / 600 | 200 步 ≈ 5 min |
| E2 FSLR 关系监督 | `SXPL_FCR_FSLR=1` | 同上 | 1500 / 600 | 200 步 ≈ 5 min |
| E3 双向 CF | `SXPL_FCR_BICF=1` | 同上 | 1500 / 600 | 200 步 ≈ 5 min |
| E4 Cram Less | `SXPL_FCR_CAT=<正例>` 或 `train=fcr_train_cram.jsonl` | `fcr_train_cram.jsonl` | 208 / 600 | 200 步 ≈ 3 min |
| E5 非 Oracle 自主检索 | 不开 `SXPL_DFR_ORACLE` | `fcr_train.jsonl` | 1500 / 600 | 200 步 ≈ 5 min |

验收指标口径：`flip`（双向都答对）、`sens`（正例变→变）、`inv`（负例不变→不变）、`cons`（paraphrase invariance / equivariance）、`loss_lm/cfd/cons/ast`。

## 3. 当前数据瓶颈（Cram Less 审计结论）

`reports/FCR_DATA_AUDIT.md`：

- train 1500 组仅 **46 个唯一 (fact, answer) 绑定**，重复率 **96.9%**，单绑定最高重复 150 次。
- val 600 组 21 个唯一绑定，test 900 组 25 个唯一绑定，按实体族（Lor/Nor → Ven/Sel → Tor）隔离。
- `ans_pos//32`：train 78% 在 chunk 0，22% 在 chunk 1；长距离多 chunk 覆盖不足。
- 结论：当前瓶颈不是「训练步数不够」，是**有效事实绑定太少 + 模板重复过高**。扩大训练步数只会过拟合 46 个绑定。Cram-Less 筛选后每类保留全部唯一绑定，共 208 组，用于验证「同等计算下更高绑定密度」是否提升泛化。

## 4. 固化位置

- 训练工具：`tools/pos_audit/r8_multichunk_eval.cpp`（单变量开关、双向指标、分类筛选、日志）
- 数据审计与筛选：`scripts/audit_fcr_data.py` → `reports/FCR_DATA_AUDIT.md`、`data/fcr_train_cram.jsonl`
- 实验日志：`runs/fcr_exp_*.log`
- FCR 数据集：`scripts/make_fcr_dataset.py` → `data/fcr_{train,val,test}.jsonl`、`data/fcr_manifest.json`
- P0 语义审计：`tools/pos_audit/fcr_p0_audit.cpp`、`scripts/fcr_p0_pair.py`、`reports/FCR_P0_SEMANTIC_AUDIT.md`
