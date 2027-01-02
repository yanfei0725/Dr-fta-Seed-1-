# DRAFTA Seed1-R E4：CFD 反事实条件依赖监督单变量验证报告

- 日期：2027-01-02
- 基线：`ckpt_step17500.sxw`（ORIG，只读）；E1 DAR、E2 D-AST、E3 条件稳定性默认开启且不变
- 改动范围：仅新增 `L_CFD` 反事实边距损失与合成反事实配对数据流；未改架构、状态更新、其他 Loss 项与优化器
- 开关：`cfd=1` 启用 CFD 损失；`cfd_data=1` 仅启用反事实配对批次；**默认关闭**（理由见下）

---

## 0. 结论

**架构验收通过，能力验收失败。E4 CFD 不作为默认开启项（单独汇报）。**

- 通过：`L_CFD` 前向/反向数值正确，训练中从 0.6639 降至 0（边距 2.0 满足），P0 25/25、Gate Test 通过，无 NaN/Inf；训练模板 top1 达 0.9297。
- 失败：在 96 组严格 token 级控制（同模板、同长度、仅事实城市 token 与答案 token 互换）的反事实配对上训练 300 步后，**留出人名/城市组合的条件预测准确率 0.500（随机水平）、log-margin 0.000**；P5 事实 A/B 探针仍 `delta_A = delta_B`（+0.125 vs +0.125）、`act_diff=0/128`。
- 说明：模型只学到了训练模板内的局部捷径，没有建立可迁移的事实→答案条件依赖。这与 P5 因果路由结论一致：事实进入 Event Encoder 与 H/F/Z，但不进入 AGE/Anchor/活动节点；同 Chunk 内 SLP 读取的是更新前 H 与因果 v_t，缺少能把任意事实稳定写入并跨位置检索的 ICM/GDS 机制。按蓝图第 11 节，需把 `Seed1-R-FromScratch` 列为正式候选，不能靠继续叠加监督项绕过结构缺陷。

---

## 1. 实现

### 1.1 损失

新增 HIP `k_pair_cfd_loss`（`kernels/reduction/basic_kernels.hip`）、CPU/Backend 接口与 `ModelAutograd::pair_cfd_loss`：

```
L_CFD = mean_p [ max(0, m - (logP(y_A|x,c_A) - logP(y_A|x,c_B)))
               + max(0, m - (logP(y_B|x,c_B) - logP(y_B|x,c_A))) ]
```

`m=2.0`，双向配对抵消固定答案偏好。梯度经 logits 注入输出投影与上游 SLP 全链；`StepInputs` 新增 `cfd_pairs/cfd_chunk/cfd_slot`，`LossWeights` 新增 `cfd`，`StepOutput` 新增 `loss_cfd`。

### 1.2 严格配对数据（`model_train.cpp:init_cfd`）

`cfd_pairs=96` 组，token 级构造保证 A/B 仅差事实城市 token 与答案 token：
- 10 个单 token 城市、10 个人名、4 类事实/问句模板、5 类中性填充段；
- 干扰人物城市在同一对中保持不变，避免“所有城市一起换”的捷径；
- 事实位置在上下文中随机分布（覆盖同 Chunk 短距与跨 Chunk 长距）；
- 答案 token 位于序列末位 `L-1`，与 `<a><ans>` 紧邻。

---

## 2. 单变量验证

### 2.1 300 步 A/B（与 E4 同数据，`cfd_data=1`，B=8, a=2, n_chunks=6, seg_chunks=2, lr=0.01）

| 变体 | step300 LM | top1 | `loss_cfd`（step1→300） | tok/s | P5 `delta_A / delta_B` | `act_diff` |
|---|---|---|---|---|---|---|
| `cfd=0`（对照） | 0.2259 | 0.9274 | 0.6639 → 0 | 17.75K | -0.125 / -0.125 | 0/128 |
| `cfd=1`（E4） | 0.2192 | 0.9297 | 0.6639 → 0 | 17.46K | +0.125 / +0.125 | 0/128 |

### 2.2 留出条件预测探针（`tools/pos_audit/e4_cfd_probe.cpp`，只读，前后全参数位哈希一致）

9 组留出人名×城市对，严格同模板反事实配对，度量 `logP(y_A|c_A) - logP(y_A|c_B)` 与 `logP(y_B|c_B) - logP(y_B|c_A)`：

| checkpoint | P5 `delta_A / delta_B` | 留出条件准确率 | 留出 log-margin 总和 |
|---|---|---|---|
| ORIG (`ckpt_step17500`) | +2.9062 / +2.8125 | 0.444 | +0.062 |
| E4 OFF (300 步 CFD 数据) | -0.125 / -0.125 | 0.500 | 0.000 |
| E4 ON (300 步 CFD 损失) | +0.125 / +0.125 | 0.500 | 0.000 |

CFD 损失在训练分布内把边距推到 2.0，但对未见实体完全没有迁移；同时 300 步纯 CFD 数据把 ORIG 原有的微弱「北京>上海」先验也洗掉了。

---

## 3. 决策与下一步

1. `L_CFD` 代码保留、默认关闭（`cfd=0`），不接入默认训练路径；因为它未带来可测的条件泛化收益，且增加约 6% step 时间（BLAPO 3.71ms vs 1.78ms）。
2. E1–E4 单变量证据闭合：AGE/AST 梯度闭环已建立，条件溢出稳定性已替换无条件压缩，但**条件预测失败是结构性瓶颈**，不是单一 Loss 或数据配比问题。
3. 按蓝图转入 E5（Kernel/BLAPO/反向传播优化）与补充方案 N1–N14（先修训练可靠性：确定性、SXW/BLAPO 状态完整性、DataLoader 恢复、原子检查点），再评估 `Seed1-R-FromScratch` 正式训练。
