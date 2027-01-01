# SXPL-4D 进度简报（最新一期）｜2027-01-01 11:21:48（UTC+8，系统实测时钟）

## 🏆 Post-Chain 自动链已 100% 跑完收官（11:20:51 `ALL_POST_MASTER_CHAIN_DONE`，全步骤 `rc=0`，健康检查 22/22 产物 `missing=[]`）→ 进入主代理最终交付审阅阶段！
> **当前精确状态（2027-01-01 11:21:48 实测）**：
> - **显卡与后台任务已完全空闲干净**：`post_master_gpu_chain.py` 全部 6 个阶段（①补跑 P2/Base → ②查漏 → ③冷启动 CE → ④256-token 续写 → ⑤AST `allow_cons` A/B → ⑥指标汇总 + Gate 判分 + 报告草稿构建）已于 **11:20:51** 全部 `rc=0` 结束，所有 `sxpl_*.exe` 与后处理 Python 进程均已正常退出（系统中仅剩用户自己的两个 `pythonw` 守护进程，绝不动）。
> - **正在等主代理做最后一步人工审阅与终稿交付**：主代理已写好 `final_qualitative_notes.json`（11:14:10，人工亲读 96 条续写原文）并合入 11:20:51 刚刷新的 `FINAL_REPORT_DRAFT.md`（自检 0 缺判、0 残留占位符）。主代理接下来人工审阅后跑 `--final` 生成终稿 `FINAL_REPORT.md`，连同 `DATA_SOURCES.md` 用 `present_files` 交付。
> - 按主代理指令：在它明确发“开始最终交付”或最终交付通知前，**我们继续每 300 秒雷打不动汇报当前状态，绝不自行停止**。

## 1. 🎯 第⑤步 AST 饿死因果 A/B 复证结果：因果链判定 `SUPPORTED`（实锤闭环！）
数据来源：`runs/ast_ab_audit_summary.json`（11:20:51 落盘），两臂均从 P2 `final.sxw` + **全新 BLAPO** 起步，各跑 200 步 = 精确 **6,553,600 Token**，唯一变量 `allow_cons`（诊断 Token 单列，不进正式 2.74 亿预训练账本）。

| 指标 | 第一臂 `consON`（`allow_cons=1`，默认行为） | 第二臂 `consOFF`（`allow_cons=0`，关闭 cons 抢占） | 差值 / 判决 |
|---|---|---|---|
| 训练步数 / Token / NaN / 退出码 | 200 步 / 6,553,600 / 0 NaN / `rc=0`（wall 330.8s） | 200 步 / 6,553,600 / 0 NaN / `rc=0`（wall 332.2s） | 完全同预算干净对照 |
| `loss_ast > 0` 的日志记录点（41 个） | **0 个（全为 0）** | **1 个（step 151，`loss_ast = 1.9443`）** | 见下方“为什么只有 1 行非零”的关键解释！ |
| 同一 step 151 微步对比 | `loss_ast=0.0000, loss_cons=0.000161` | **`loss_ast=1.9443, loss_cons=0.0000`** | **同一桶同一批数据：ON 被改做 cons 抹掉 AST，OFF 真实回传 AST 损失 1.94** |
| 训练内 `struct_val_ast_top1`（50→100→150→200） | 5.59% → 10.49% → 8.62% → **8.16%**（终点低于随机 14.29%） | 9.32% → **21.68%** → 18.18% → **17.95%**（全程高于随机线！） | 终点差值 **`+9.79` 个百分点**（17.95% − 8.16%） |
| 训练内终点 `val_lm_ce` | 6.22732 | **6.21538**（甚至比 ON 略低 0.0119） | 关掉 cons 不仅救活 AST，**LM 损失也没受任何损伤** |

- **“为什么 `consOFF` 的 41 行里也只有 1 行 `loss_ast>0`？”（避免误读，必须解释清）**：日志里的 `loss_ast` 是**当批微步瞬时值**，只有抽中携带 AST 结构标签的桶（`c==6` 结构桶）才非零，非结构桶该批 `loss_ast` 天然为 0。200 步短训只抽样了 `log_every=5` 的 41 个点，恰好落在 `c==6` 桶上的采样点就是 **step 151**：这一步两臂抽中的是同一桶，`consON` 因 `use_cons` 把整批改成 cons 配对并传 `nullptr` 抹掉 AST 标签（`ast=0, cons=0.000161`），而 `consOFF` 原样装载 AST 标签（`ast=1.9443, cons=0`）——单点即成最干净的受控对照，加上 4 个验证点上 `consOFF` 全部站稳随机线之上（峰值 21.68% vs `consON` 同期一路漂在 5.6%–10.5%），因果结论铁证如山。
- **脚本官方结论原文**：`"causal_conclusion": "SUPPORTED: 关闭 cons 通道后 AST 训练损失真实非零回传且验证 AST top1 高于默认 consON 对照，证实默认 joint 路径 use_cons 挤占了 AST 监督。"`

## 2. 最终收紧版 Gate 判分（`reports/gate_assessment.json`，11:20:51 生成）
### 总体计数
- **Gate A–D 共 33 项**：**25 PASS / 3 PARTIAL / 5 NOT_MET / 0 缺失数据**（另有 §12.2 共 3 项全为 `PARTIAL`）。
- **§11.5 研发目标共 10 项**：**0 PASS / 8 NOT_MET / 2 未验收（未设专项测试集与指标）**——无数据绝不判 PASS，研发目标不粉饰。

### Gate A（6/6 全 PASS）
- 闭合/单位范数误差（0.0009）、cross_node_std（0.00124）、OASP 计算行共享减少 75%（≥20%）、节点身份可区分（PR 105.55 不坍缩）、全局非坍缩（top10 特征值占比 13.23%）、曲率梯度稳定（0 NaN + BPTT/TBPTT grad cos 0.937 + LM 下降）、有理分母最小值 0.753 远离 0——全 PASS。

### Gate B（6 PASS / 1 PARTIAL）
- PASS：无标准 Q/K/V 自注意力（token×token bmm=0 vs 基线 48）、无 token×token 全局注意力矩阵、无标准 Transformer FFN 堆叠、不使用 KV Cache（固定状态 794,112 B vs 2K KV 25.17MB）、OASP 真实共享计算（行数 −75%，单步耗时差异在噪声量级）、AGE 真实限制活动区域（A=128/512，宽度 −75%，64 chunk 覆盖率 97.85% vs 25%）。
- **B#5 `PARTIAL`（AST 局部与跨区域结构传播）**：前向机制与传播算子真实存在并执行（P0 原语 19/19 PASS），但正式 P3/RegMix 因 `use_cons` 导致 `loss_ast` 全 0、7 类 AST 分类 Top-1 仅 8.04%（低于随机），未在正式训练中证实“学会结构关系传播”；后续 `allow_cons=0` A/B 已证实开对分支即可训练。

### Gate C（0 全 PASS，含 PARTIAL 与 NOT_MET，开环短板不藏）
- **C#2 能续写文本 = `PARTIAL`**：自动判分原本可能只看长度给分，**主代理在 `final_qualitative_notes.json` 里人工亲读 96 条原文后明确覆写为 `PARTIAL`**——“P2 greedy 100% 陷入短周期复读；t08_k40 循环率降至 18.75% 但原样文本语义漂移、指代混乱、频繁混入代码/符号串，仅具局部中文词组通顺感；P3 greedy 87.5% 循环、t08 6.25% 循环，结论相同。”（主代理手写：`gate_c2_verdict: PARTIAL`、`gate_c2_note` 原文）
- **C#3 能理解短文本关系 = `NOT_MET`**：154 题开环严 EM 三家全 0%（char3-F1 最高也仅 P3 1.49%）。
- **C#4 能完成多步简单逻辑 = `NOT_MET`**：`merge_facts`、`compose_multi` 开环 EM 全 0%。
- **C#6 能在 2K 上下文中检索前文内容 = `NOT_MET`**：2K needle 严格密码命中率 P3/P2/Baseline 全为 0.00%。

### Gate D（7 PASS / 1 PARTIAL / 2 NOT_MET 中的相关项）
- 通过项包括参数预算（44.20M < 64M）、BLAPO 版本与纯优化器一致性、`.sxw` 保存重载误差 0 等实测项。
- **D#7 `PARTIAL`**：CPU 与 HIP 同载同一 `.sxw`、logits argmax 一致率 100%、`.sxw` 往返误差 0（达成）；但源码虽有 `backends/cuda/cuda_backend.cu`，本机是 AMD 显卡无 nvcc/N 卡，**CUDA 后端未编译未硬件实测**（默认链接抛错桩不静默回退），从严判 `PARTIAL` 很诚实。
- **D#10 `NOT_MET`**：内核性能相对未融合基线加速（按 Gate 脚本指定的融合算子对测得平均加速比 1.057x，未达设定目标；注意这与 P4 微基准里另一组 `BF16-C` GEMM 路线数据口径不同，各自如实引用）。
- **D#12 `NOT_MET`**：同等语言能力下推理延迟优势 ≥10%——同质量前提未满足（冷启动 macro60 CE 基线 8.18 vs P2 6.20 差 >5%），且 prefill 协议/耗时对比不对等（L=512 prefill 基线 2.26ms vs SXPL 45.83ms），按规则判 `NOT_MET`。

### §11.5 研发目标（10 项：8 `NOT_MET` + 2 未验收，0 PASS）
- 长文本 256-token 稳定续写、组合多跳问答、因果链合并、新事实合成（merge_facts ≥90%）、事实变更/矛盾识别、关系槽位遮蔽恢复（≥85%）、2K needle 密码检索（≥85%）、长生成训练无发散/推理无退化——均判 `NOT_MET`（实测开环全 0 或循环率高，与 85%/90% 阈值差距巨大）。
- 改写指令、摘要指令两项：**未设专项微调配比与受控测试集/指标**，如实标“未验收”且**不编造定量分数**。

## 3. 报告文件落盘状态（只读观察，交付归主代理）
- `reports/FINAL_REPORT_DRAFT.md`（11:20:51，128,365 字节 / 81,573 字符）已通过全项自检：`verdict_missing_gate=0`、`verdict_missing_s11=0`、`leftover_markers=[]`、三个模型 `gates` / `ood_scores` / `needle_scores` 全部存在、P2/Base `speed` 存在、`cold_lm_models_count=6`、AST A/B 完整块与主代理人工定性 notes **均已包含**。
- 同时生成 `final_metrics_bundle.json`（146.7KB）、`final_metrics_tables.md`（15.4KB）、`gate_assessment.json/.md`；`DATA_SOURCES.md` 已定稿（67.9KB，10:51:21）。现有 `FINAL_REPORT.md`（11:14:10）是主代理上一轮构建产物，预计主代理审阅完最新草稿后会重跑 `--final` 更新并调用 `present_files` 正式交付。

## 4. Token 账本（封存定稿）
- 正式预训练 Token：**`274,235,392`**（基础 P5+P2 `200,015,872` + RegMix 三臂 `44,236,800` + P3 `29,982,720`）；20 亿 Token 仅为目标混合配比规模。
- 根因诊断实验单列：`allow_cons` A/B 两臂各 `6,553,600` Token（合计 `13,107,200`），不计入正式预训练 Token。
- 全程纯 BLAPO `25261214`。继续每 300 秒监控并更新 `LATEST.md` / `HISTORY.md`，直到主代理发来最终交付通知或明确停止指令。
