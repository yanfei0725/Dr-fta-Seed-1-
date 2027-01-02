# DRAFTA Seed1-R / CSMPS 执行总览

- 日期：2027-01-02
- 方案：《DRAFTA Seed1-R：能力恢复与机制修复计划（CSMPS）》
- 基线：`runs/v03_round5_b3_dlg25/ckpt/ckpt_step17500.sxw`（44,796,337 参数，只读）
- 执行顺序严格遵循方案：R0 冻结审计 → R1 AGE/AST 可学习性 → R2 反事实条件预测 → R3 记忆 → R4 生成 → R5 综合验收；单变量推进，未同时修改七个模块，未启动长程训练，未扩容。

| 阶段 | 核心结论 | 报告 |
|---|---|---|
| R0 | AGE 路由近均匀且事实 A/B 变化为 0；事实只进 Event/H/F/Z 不进路由；LM/FACT 梯度余弦 +0.2217；`AGE_ROUTE_ONLY` 无独立梯度；生成坍缩 `rep4=0.9836`；512–4K 记忆全失败；Train 13.52GB / 独立小 Arena Val 4.72GB 逐位等价 | `SEED1_R_CSMPS_R0_REPORT.md` |
| R1 | 事件条件 SoftTopK AGE（零新增参数，默认开启）建立独立路由梯度 `2.59e-4`；事实 A/B 改变 `act_idx` 18/128、AST 边 180/4608；100 步 A/B 验证 CE 5.2689 vs 5.2722、top1 0.2347 vs 0.2339；**答案仍未翻转** | `SEED1_R_CSMPS_R1_REPORT.md` |
| R2 | 严格 token 对齐 6 类反事实配对（30 训练 / 27 留出）；实现 `L_cf` + `L_sens` + 选择性 PCGrad；A–E 五组 150 步，C 组 flip 1/27→5/27；600 步加强后 6/27 **全部来自 negation**，实体/数字/属性/关系/模板仍为 0；**核心能力未通过，按停止条件暂停训练升级** | `SEED1_R_CSMPS_R2_REPORT.md` |
| R3 | 现有连续记忆 7 类 × 4 距离 28/28 全失败（top1 仅由位置决定）；独立离散事实记忆原型 28/28（未接入 autograd） | `SEED1_R_CSMPS_R3_R5_REPORT.md` |
| R4 | Greedy 与 Sampling 均 `<pad>` 循环，`rep4=0.9836`；未启动 Unlikelihood / Scheduled Sampling 训练 | 同上 |
| R5 | DRAFTA-200 A/B 卷 0/100；选项顺序扰动 0/40；历史同权重 0–25 分波动；工程验收通过、能力验收未通过 | 同上 |

## 保留的增量与默认开关

- `SXPL_SOFT_AGE=1`（默认开启，`=0` 逐位回退 R0）、`SXPL_AGE_EV_SCALE=0.5`、`SXPL_AGE_TAU=1.0`：事件条件 SoftTopK AGE + 独立路由反向根；零新增参数，SXW v1/v2 完全兼容。
- R2 `pair_cf_sens_loss`（`StepInputs.cfd_slots` + `LossWeights.sens`）：按配对答案 slot 的 `L_cf` 与 SLP 投影 `L_sens`；仅显式启用，默认关闭。
- 工具：`r0_frozen_audit`、`r1_age_probe`、`r2_cf_train`、`r3_memory_probe`；脚本：`make_r2_cf_data.py`、`r3_discrete_memory_proto.py`、`r4_gen_diag.py`、`r5_fact_rewrite.py`。
- 回归全绿：`test_p0` 25/25、`test_model_gates`、`n1_sxw_test`、`n10_tok_test`、`n5_n6_test`、`n7_n9_test`、`e5_rational_unify_test`、`e5_blapo_synth_test`。

## 阻塞项

**事实条件尚未驱动最终答案决策。** R1 打通了「事实 → AGE/AST 路由」通路，R2 证明下游答案投影仍未把事实映射为正确答案；反事实监督只学到显式否定词线索。按方案第六部分停止条件，暂停继续加训练量与扩容，待定位答案投影/输出头层面的信息瓶颈后再进入下一轮。
