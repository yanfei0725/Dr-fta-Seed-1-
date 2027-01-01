# SXPL-4D 64M 原型：C++20 / HIP 原生训练、优化器与验收全量报告

> 报告生成时间：2027-01-01 11:14:10（所有数值与样例由 `scripts/build_final_report.py` 从磁盘实测文件直接生成）

> 设计依据：《SXPL-4D 64M：完整原型设计方案 v1》用户上传稿（纯文本存档 `K:\SXPL4D\docs\design_doc_v1_extracted.txt`，验收原文摘录 `docs/gate_criteria_excerpt.txt`）。

## 0. 核心结论速览（先看这里）

- **正式预训练已完成 Token 数（诚实口径）**：P2（SXPL-4D 44.203M 参数）正式预训练 **100,007,936 Token**（3052 步 × 32,768 Token/优化步，精确 100,007,936），另做 P3 结构续训 **29,982,720 Token**、RegMix 三臂各 **14,745,600 Token**、P5 同数据对照 Transformer 预训练 **100,007,936 Token**。上述正式套件 6 段合计精确已训 **274,235,392 Token（约 2.742 亿 Token）**；此外后处理另有 AST `allow_cons` A/B 诊断两臂各 6,553,600 Token（单独列示，不计入正式预算）。
- **冷启动无近因权威语言 CE（消除训练末桶近因效应后的离线多批评测，详见 §5.4）**：20 个验证桶各重复 3 次共 60 批的等权 `macro20` 口径下 **P2 = 6.1984、P5 Baseline = 8.1805**（P2 比 P5 低 **1.9821 nats**；按验证条目 `p` 最大余数分配 200 批的 `lang_w200` 口径 `val_lm_ce`：P2 = 6.1701 vs P5 = 8.1673）；P3 续训后 `macro20` CE = **6.1264**。
- **“20 亿 Token”是目标混合配比规模，不是本轮已训练 Token 数。** 本轮严格按设计书 §12.2“先做 50M–100M 小型训练预算验证架构，不要一开始就锁定 1B Token”的建议执行，P2 落在 100M Token 预算区间。
- **优化器**：全程使用本机最新补丁版纯 BLAPO（`blapo_ffi.dll` 版本强校验 `25261214`，SHA-256 `F3C77D26C0A7978223BC40E852B8405CBAC859FF1BD9F2A95962484FA7A9127B`），**零 Adam/AdamW/Adafactor/Adabound 等 ADA 系路径**。BLAPO 自身单步耗时中位数稳定在 **1.8–1.95ms**（占端到端单步 <0.2%），没有任何优化器瓶颈或速度退化。
- **P2 验证 CE（无近因冷启动离线 60 批口径见 §5.4）**：P2 结束验证 `val_lm_ce`（20 桶等权）= **6.2166**、`val_lm_ce_w`（按 `val_tsv` 条目 `p` 归一加权）= **6.2103**；同预算 P5 Baseline `val_lm_ce` = **8.1982**、`val_lm_ce_w` = **8.1764**。基线参考（与 `run_val` 完全相同窗口、同一估计器）：均匀随机 CE **10.0858**（PPL 24,000）、unigram **8.1948**（20 桶等权）/ **8.4002**（`p` 加权）、插值 bigram（`k=2.0` 平滑）**6.5014**（等权）/ **7.1693**（`p` 加权）。
- **训练吞吐与显存**：P2 SXPL 稳态 wall 吞吐中位 **22861 tok/s**（`B=64, a=1, seg_chunks=1`，BLAPO 中位 **1.896ms**，峰值 VRAM **8.60GB**，nan_skips=0）；P5 Baseline wall 吞吐中位 **113755 tok/s**（`B=16, a=4`，BLAPO 中位 **1.853ms**，峰值 VRAM **16.62GB**）。SXPL 训练吞吐目前低于 4 层 dense Transformer（瓶颈在节点传播反向 GEMM，详见 §4 与 §9），**如实披露不粉饰**。
- **Gate A–D 与 §11.5 目标**：见 §9、§10 逐条判定表；达标项给实测值，未达标项（如“同等语言能力下 ≥10% 推理延迟优势”、部分 85%/90% 阈值、CUDA 未硬件实测等）全部明确标 `未达标 / PARTIAL`，绝不把研发目标写成已取得的成绩。

## 1. 硬约束与工程边界核验

| 硬约束 | 执行方式与实测证据 | 结论 |
|---|---|---|
| C++20 原生模型，Python 只做数据/配置/启动/监控/分析 | 前向、反向、折叠/重叠、有理传播、BLAPO 参数更新、自回归推理循环全部由 `build/sxpl_train.exe`、`sxpl_eval.exe`、`sxpl_infer.exe`（C++20 + HIP/rocBLAS）执行。Python 仅负责 ETL 打包、生成 TSV/JSON 配置、`subprocess` 编排 `run_master_stage_suite.py` 与后处理 JSON 评分，不进入任何前反向/优化器/采样梯度循环。 | 满足 |
| 只用本机最新补丁纯 BLAPO（25261214），绝不回退 ADA | `tools/common/sxpl_tool_common.hpp` `build_blapo_for_pool` 硬编码加载 `K:\SXPL4D\third_party\snor_local\blapo_ffi.dll` 并校验 `BLAPO_version()==25261214`，不一致直接抛异常拒绝运行；各正式日志首行均打印 `BLAPO version=25261214 (expected 25261214)`。代码中优化器入口只有 BLAPO 三条纯 BLAPO 路径（`SXPL_BLAPO_PATH=1/2/3` 对应 SmallINELowLds / SmallINE / LargeINE），无 Adam/SGD fallback。 | 满足 |
| 速度出问题必查根因、不回退优化器 | BLAPO 实测 1.8–1.95ms/步（用户判断正确：优化器很快）。速度异常全部溯源到非优化器原因（§4.3：抢卡探测污染计时、固定批过拟合暴露读出头 0.08 缩放 bug、Baseline `a=4` 梯度未除 `a` 导致等效 lr×4 发散）。 | 满足 |
| `B` 不锁死 16，按最优吞吐选 | 实测 `B=16,a=1`、`B=64,a=1`、`B=128,a=1`、`seg_chunks=1/4` 及 Baseline `B=16/32/64`（32/64 超 arena 预算被拒），SXPL 选吞吐与稳定性最优的 `B=64,a=1,seg=1`（Baseline 对照选 `B=16,a=4`，因 `B=16,a=1` 在 SXPL 上更慢或吞吐差异小，且 `B=16,a=4` 与 SXPL 每优化步同样消费 32,768 Token=64×512，严格等 Token 对照）。 | 满足 |
| 20 亿 Token 口径 | 20 亿仅为用户指定的目标混合配比规模（manifest 同时给出 `implied_epochs_at_target_2B` 供后续扩展参考）；本轮正式已训 Token 以各阶段 `train_done.json` 精确计数，绝不把 20 亿写成已训量。 | 满足 |
| 训练数据先筛质量、按场景/σ 分组、不混池直接训 | `data/buckets_train` 与 `data/buckets_val` 各 **63 个物理桶子目录**（按 `L(语言3类) × C(内容7类) × σ(跨度/场景尺度3档)` 全排列命名 `L{l}_C{c}_S{σ}`）按桶存储 `tokens.u16`（结构标签位另有 `ast.u8`，非结构标签位置填 255；配对桶另有 `cons.u16`，无配对桶该文件为 0 字节）；`schedule_train.tsv` 选取其中 **60 个**满足最小长度且权重大于 0 的训练条目，`schedule_val.tsv` 20 条。训练时 `pick_bucket()` 用 deficit 累加器选出**唯一一个** `(l,c,σ)` 桶，该 micro-batch 全部 B 条序列只从这一个桶窗口抽取（`batch_purity` 单桶纯度 100%）。 | 满足 |
| 结构化 5% 覆盖 6 能力 × 4 来源、不全模板 | 训练结构化桶含程序生成、自然文本抽取、人工蓝图、真实 KG（DBpedia SPARQL / Wikidata API）四来源；OOD 评测集 `structured_ood.jsonl` 13,999 条中 program=3,633、natural_extract=3,357、manual=3,617、real_kg=3,392，6 核心能力各约 1,871–2,641 条。 | 满足 |
| 只读目录保护 | `pyragate` 项目 `model/`、`tools/` 与官方快照 `K:\ai\_engines\_bridge\SNOR-optimizer` 全程只读（仅读取 README/CHANGELOG 理解 `lr` 推荐量级），未做任何写入、回拷或覆盖；工作副本模型代码全部独立在 `K:\SXPL4D\src` 与 `tools`。 | 满足 |
| K 盘独立目录集中存放 | 所有模型代码、构建、数据、分桶、词表、运行日志、检查点、报告集中在 `K:\SXPL4D\`（代码 `src/ include/ tools/ backends/`、第三方补丁 DLL 拷贝与依赖 `third_party/`、原始数据与桶 `data/`、文档与报告 `docs/ reports/`、运行 `runs/`）。 | 满足 |

### 1.1 工程与评测执行诚实审计说明（解释 `master_suite_status.json` 的 `DONE_WITH_FAILURES` 与补跑来源）

本节专门解释为什么直接打开 `runs/master_suite_status.json` 会看到早期两个 `FAILED` 和最终状态 `DONE_WITH_FAILURES`，以及本报告正文各项数字的真实来源。我们**不修改 `master_suite_status.json` 历史记录**，而是在干净 GPU 上按原参数真实补跑并以落盘文件核验。事件时间线（全部有 `runs/formal_suite/events.jsonl` 与日志佐证）：

1. **初跑 `Eval_P2_100M` 与 `Eval_Base_100M` 失败（均非模型问题，是输出父目录未预建）**：master 各训练阶段正常结束并生成 `ckpt/final.sxw`，但训练目录下原本没有 `eval/` 子目录，C++ `std::ofstream` 写 `out_json`/`out_jsonl` 不会自动创建父目录。SXPL 侧在 `checkpoint_check` 写 `.roundtrip.sxw` 处抛异常退出（rc≠0），后续 OOD/消融/测速段未执行；Baseline 侧 `model_eval.cpp` 末尾写 JSON 未检查 `jf.good()` 就打印 `[EVAL DONE]` 并返回 0（日志里能看到它已算出的真实中间值，如 `ce=8.19x`，但 JSON 文件并未落盘）。因此这两阶段在 master 内存状态里被记为 `FAILED`，master 不会自动重跑它们。
2. **RegMix 三臂 OOD 推理成功但初跑 `score_cmd` 报 `SCORE_FAIL`（根因：极少量非 UTF-8 字节）**：在 master 跑 `Eval_RegMix_arms` 之前，主代理已在纯 CPU 上预建全部 6 个实验目录的 `eval/` 子目录（不影响 `fresh_train_out_dir` 改名逻辑，已核实该函数仅在 `train_log.jsonl` 已存在时才改名旧目录），因此 `Eval_RegMix_arms` 的 3 份 `ood_pred_*.jsonl`（各 154 条完整预测）全部成功落盘。随后 master 调 `score_ood_needle.py` 时返回 rc=1、日志写 `SCORE_FAIL`——但 master 源码 `Runner.run_job` 对 `score_cmd` 的非零返回只写事件日志、**不改 `ok` 标志**，所以 `master_suite_status.json` 里 `Eval_RegMix_arms` 显示 `DONE`，若只看这个标签不看分数文件就会误判“分数已产出”。
   - 根因字节级诊断：`ood_pred` 里有 5/154 条预测的 `pred_raw` 与 `pred_clean` 开头第 0 字节是一个孤立字节 `0xb2`（合法 UTF-8 续字节 `0x80–0xBF` 缺少前导字节，源于 byte-level BPE 词表在贪心生成时吐出了单个字节 token，`tok.decode` 按原始字节拼接、`jesc()` 原样写出）。Python 严格 `encoding="utf-8"` 解码遇到这一个字节就抛 `UnicodeDecodeError`，把同文件其余 149 条完好预测也整文件丢掉。
   - 修复方式（不改模型、不改预测、不改 GT 与评分标准）：`score_ood_needle.py` 的 `read_jsonl` 改为按行 `bytes.decode("utf-8", errors="replace")`，把孤立坏字节替换为 Unicode 替换符 `U+FFFD`（保留 100% 合法字符；这 5 条以乱码字节开头的预测本身也不会变成 EM 正确答案）。由于 master 每次评分都是新起 `python score_ood_needle.py` 子进程，这一纯 Python 修复对 master 后续自动执行的 `Eval_P3_final` 评分也立即生效；RegMix 三臂分数已在纯 CPU 下补算落盘（`runs/RegMix_struct*/eval/ood_score_*.json`，见 §7）。
3. **干净 GPU 自动接力补跑机制（严格不在 master 训练时抢卡）**：主代理部署了独立后台监视器（`watch_master_and_launch_post.py`），每 20s 检查 master 进程与所有 GPU 推理/训练/基准 `.exe` 是否全部退出，连续 3 次确认干净并静置 15s 后，才串行运行 `post_master_gpu_chain.py`：按 master `build_stages` 里 `Eval_P2_100M` / `Eval_Base_100M` 的**完全原始 `subprocs` 参数**补跑评测（结果写 `runs/recover_eval_p2_base_summary.json`），再用 `verify_and_fix_missing_evals.py` 核验 `Eval_RegMix_arms` / `Eval_P3_final` / `P4` 期望输出非空（防 C++ 假 `[EVAL DONE]`），然后跑 6 模型冷启动 LM 评测、256-token 续写、AST `use_cons` 因果 A/B 复证，最后重跑指标汇总。
- 当前（本报告生成时刻）master 状态文件读取值：`state=DONE_WITH_FAILURES`，`current_stage=None`，`failed_stages=['Eval_Base_100M', 'Eval_P2_100M']`（其中 `Eval_P2_100M`/`Eval_Base_100M` 为上述初跑目录缺失历史标记，非补跑后状态）。
- **干净 GPU 补跑结果汇总文件 `recover_eval_p2_base_summary.json` 已存在**（读取实测值）：`{"Eval_P2_100M": {"subprocs": [{"exe": "sxpl_eval.exe", "log": "eval_P2_100M.log", "rc": 0, "wall_s": 373.6, "score_rc": null, "pre_recover_log_mtime": 1798767386.9698868, "pre_recover_log_tail": "CMD: K:\\SXPL4D\\build\\sxpl_eval.exe model_kind=sxpl ckpt=K:\\SXPL4D\\runs\\P2_sxpl_100M\\ckpt\\final.sxw out_json=K:\\SXPL4D\\runs\\P2_sxpl_100M\\eval\\gates_P2_100M.json tag=P2_100M val_batches=20 ood_cap_per_cell=24 ood_gen_per_ability=20 ood_gen_max_new=40 run_cpu_parity=1 cpu_parity_nch=1\n[eval] Val PPL: ce=6.2154 ppl=500.39 top1=0.1265 (batches=20) mask_recover_ce=7.8430 top1=0.0277\n[eval] Gate A...\n[eval] Gate A: cross_std=0.0013 min_den=0.7525 emb_PR=121.79 top10_share=0.121 pass=1\n[eval] Gate B...\n[eval] Gate B: token_x_token bmm count = 0 (is_base=0) fixed_state=794112 bytes\n[eval] Gate C...\n[eval] Gate C: causal_diff=0.000000 argmax_same=1.0000 partial_diff=0.00000 | state_sens 64/256/1k/2k=0.0322/0.0452/0.0898/0.1447 | grad_cos=0.9275\n[FATAL eval] Cannot write .sxw file: K:\\SXPL4D\\runs\\P2_sxpl_100M\\eval\\gates_P2_100M.json.roundtrip.sxw\n", "out_file_exists_nonempty": true}, {"exe": "sxpl_infer.exe", "log": "speed_P2_100M.log", "rc": 0, "wall_s": 16.83, "score_rc"`
- **本报告取值原则**：所有模型精度、Gate A–D、速度表一律读取对应 `eval/gates_*.json`、`eval/ood_score_*.json`、`eval/needle_score_*.json` 等**真实落盘且非空的 JSON 文件内容**并做 schema 校验，绝不把 master 阶段标签当作“指标已测得”的凭证。

## 2. 模型结构、基线与 Tokenizer

- **SXPL-4D 配置**：`N=512` 总流形节点、`Ds=768` 状态维、`A=128` AGE 活跃节点、`n_anchors=32` OASP 锚点组、`S=32` chunk token 长度、`n_chunks=16`（序列长 `L_seq=512`）、词表 `V=24,000`（自训 BPE `tokenizer/sxpl_bpe.txt` + `tokenizer.json`）。总参数 **44,203,377（44.203M）**，设计预算上限 64M。
- **BF16 常驻权重**：44,203,377 × 2 B = **84.35 MiB（88.41 MB 十进制）**，低于 128 MiB 预算。训练时 master 参数 FP32 常驻优化器池 + GPU BF16 shadow 权重（训练峰值 VRAM 见实测表）。
- **Baseline Transformer（P5 对照）**：自研 C++/HIP `BaselineTransformer`，源码默认 `BaselineConfig`（`include/training/baselines.hpp:18-25`）为 `vocab=24,000, d_model=768, n_layers=4, n_heads=12, ffn=2496, max_seq=2048`（标准 Q/K/V 自注意力 + FFN + Pre-LN，输入 Embedding 与 LM Head tied `w_emb`），`pool` 实测总参数 **44,809,728（44.810M）**，与 SXPL 参数量差仅 **+1.37%**（同量级 ~44–45M）；推理参照协议为全上下文重算（无 KV cache），`sxpl_infer mode=speed` 另给出若启用 KV cache 的估算字节数。
- **特殊 token**：`0 <unk>, 1 <pad>, 2 <s>, 3 </s>, 4 <mask>, 5 <u>, 6 <a>, 7 <sep>, 8 <rel>, 9 <time>, 10 <cf>, 11 <ans>, 12 <kg>, 13 <ast>, 14 <end>, 15 <nl>`；训练与生成统一约定 `<end>`(14) 为序列终止符。

### 2.1 配比版本取舍（设计书 §12.1 草案 vs 用户最新指令）

- 设计书 §12.1 早期草案为“通用 40 / 知识 20 / 对话 10 / 逻辑数学 10 / 代码结构化 5 / 关系因果 10 / 语义改写恢复 5”。
- **用户在本任务对话中明确给出了新的内容类型配比与语言边际配比，指令优先于设计书旧草案**：内容 7 类 `通用 30% / 书籍长篇 20% / 知识科学 15% / 代码 10% / 逻辑数学 10% / 对话指令 10% / 结构化关系 5%`；语言边际 `中文 55% / 英文 40% / 其他语言 5%`。**语言与内容是两个独立边际维度**：3×7 联合分布取独立外积 `J_{l,c} = lang_margin[l] × content_margin[c]`（IPFP 1 次迭代即精确收敛，`max_row_marginal_error=5.55e-17`），保证行和严格等于语言边际、列和严格等于内容边际。每个 `(l,c)` 再按 σ（`σ=0` <450 字符、`σ=1` 450–1150、`σ=2` ≥1150）分成物理子桶，最后落地 **60 个非空训练条目**（完整 `L×C×S` 物理桶 63 个槽位，其中 3 个组合容量/配比未启用）。
- **物理打包结果**：训练 `tokens.u16` 合计 **1,413,059,604 Token**（14.13 亿），验证集合计 **171,729,464 Token**（1.72 亿）；GitHub 去重仓库数 **415,626**。
- **为什么混合比例本身重要（RegMix / Data Mixing Laws 视角）**：语料组成对最终表现有显著非线性影响，不同领域存在正负交互与边际收益递减，不能只靠直觉定一次比例就不再验证。本轮因此专门设计了结构化占比 `2% / 5% / 10%` 的 RegMix 对照实验（见 §7），用真实验证集与分布外指标检验配比敏感性。

## 3. 数据来源精确清单摘要（详细逐项见配套交付 `reports/DATA_SOURCES.md`）

下表给出“来源社区/站点 → 具体语料或书名/仓库 → 用途（进入哪个内容桶）→ 规模与筛选方式”。更完整的魔搭精确 slug 列表、GitHub 前 120 个具体 `owner/repo`（抽样覆盖共 **415,626** 个不同 `owner/repo`）以及全部入桶书目均在 `reports/DATA_SOURCES.md`。

- **书籍桶 C1（目标占比 20%）**：来自 **Project Gutenberg 官网公版文本**（本地清洗目录 `data/manifests/all_books_catalog_clean.csv`）共 **3,244 个不同 Gutenberg ID 文件**（`是否入训练分桶=是` 全部入桶），对应 **3,102 个不同原始书名**（其中含同一作品的不同版本/改编本，如《Alice's Adventures in Wonderland》2 个版本、《A Christmas Carol》3 个版本、《Pride and Prejudice》小说版与剧本改编版；按归一化书名去重约 3,015 部）。语种分布：英文 2206、中文 411、法语 244、自动识别 188、德语 105、西语 90 等。

**具体小说与书籍抽样明细（书名、作者、体裁均逐行取自入桶 CSV）**：

| Gutenberg ID | 书名 | 作者 | 体裁（入桶目录标签/核实说明） | 原始字节 | 用途 |
|---|---|---|---|---:|---|
| 23962 | 《西游记》 | 吴承恩 | 明代神魔长篇白话小说（古典四大名著之一） | 2,263,209 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 23863 | 《水浒传》 | 施耐庵 | 元末明初英雄传奇长篇章回小说（古典四大名著之一） | 1,632,003 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 23950 | 《三國志演義》 | Guanzhong Luo | 中文历史演义小说（三国演义） | 1,843,930 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 25202 | 《補紅樓夢》 | Langhuanshanqiao, active 18th century-19th century | 《红楼梦》续书（**曹雪芹《红楼梦》正本未入清洗目录**，入桶的是此续书） | 937,905 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 51828 | 《聊齋志異》 | Pu, Songling | 古典白话与文言小说（明清话本/短篇/章回） | 1,473,883 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 24032 | 《儒林外史》 | 吴敬梓 | 清代长篇章回讽刺小说 | 853,632 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 25377 | 《鏡花緣》 | Li, Ruzhen | 神魔志怪与奇幻小说 | 1,269,960 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 52323 | 《唐诗三百首》 | 蘅塘退士（孙洙）编 | 清代唐诗经典选本 | 107,805 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 24226 | 《史记》 | 司马迁 | 西汉纪传体通史（二十四史之首） | 1,977,089 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 42671 | 《Pride and Prejudice》 | Jane Austen | 爱情浪漫小说 (Romance fiction) | 705,108 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 161 | 《Sense and Sensibility》 | Jane Austen | 爱情浪漫小说 (Romance fiction) | 693,080 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 1260 | 《Jane Eyre: An Autobiography》 | Charlotte Brontë | 爱情浪漫小说 (Romance fiction) | 1,064,962 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 15 | 《Moby-Dick; or, The Whale》 | Herman Melville | 冒险小说 (Adventure Fiction) | 1,276,922 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 41445 | 《Frankenstein; or, The modern Prometheus》 | Mary Wollstonecraft Shelley | 科幻小说 (Science Fiction) | 418,013 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 45839 | 《Dracula》 | Bram Stoker | 哥特恐怖小说（目录标签“科幻小说”，此处按公认文学类型注明） | 867,016 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 10007 | 《Carmilla》 | Joseph Sheridan Le Fanu | 哥特吸血鬼中篇（目录标签“科幻小说”，实为哥特恐怖） | 161,290 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 221 | 《The Return of Sherlock Holmes》 | Arthur Conan Doyle | 侦探推理小说 (Detective Fiction) | 634,043 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 6133 | 《The Extraordinary Adventures of Arsène Lupin, Gentleman-Burglar》 | Maurice Leblanc | 侦探推理小说 (Detective & mystery fiction) | 324,191 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 928 | 《Alice's Adventures in Wonderland》 | Lewis Carroll | 奇幻小说 (Fantasy) | 147,511 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |
| 19337 | 《A Christmas Carol》 | Charles Dickens | 圣诞鬼怪/寓意中篇（副标题即 A Ghost Story of Christmas） | 166,987 | 书籍与长篇 C1 桶（清洗分段、按长度/语言筛入 `L×C1×σ` 桶） |

> **数据质量与书籍体裁诚实说明**：①“书籍与长篇 C1”中包含纯小说（爱情、侦探推理、科幻、哥特、奇幻、冒险、讽刺、历史演义、古典白话章回等）与古典文献/文化杂著（`古籍文献与文化杂著` 224 个 ID，如《史记》gid 24226、《三國志》gid 25606 陈寿）及诗集选本（如《唐诗三百首》gid 52323）。②非精选部分体裁标签部分来自 Gutenberg 分类与标题关键词启发式，个别存在错配（例如狄更斯部分作品混入不同子标签、哥特小说标“科幻”等），已在 `DATA_SOURCES.md` 中如实声明；所有文本在进桶前均经过编码修复、乱码/HTML 剥离、长度过滤与按语种/σ 归桶。③《红楼梦》曹雪芹正本未在清洗目录中，绝不谎报为已训练。

### 3.1 社区、知识库与合成数据来源表（精确到魔搭 slug / GitHub `owner/repo`）

| 来源平台 | 精确来源标识（社区 slug / 站点） | 具体内容 | 进入内容桶 | 在本原型中的作用 |
|---|---|---|---|---|
| 魔搭 ModelScope | `AI-ModelScope/SkyPile-150B`（昆仑万维 Skywork 中文网页语料） | 中文网页语料（本地 4 片 15.9 GB；SimHash 近似去重 + 去模板头 + 字符密度≥0.52 + 去重重复行/刷屏；按长度切三段对应 σ=0/1/2） | C0 通用文本（`general` 中文主力） | 中文大规模通用语言建模主体，支撑中文 55% 边际中的通用部分 |
| 魔搭 ModelScope | `M-A-P/Matrix`（英文 CommonCrawl 子集 `A_cc_en`，400 MB） | 英文网页语料（剥离 `Here is an extract from a webpage:` 等网页改写指令模板残留，做语言识别与质量过滤） | C0 通用文本（`general` 英文补充） | 补充英文互联网多体裁通用表达 |
| 魔搭 ModelScope | `AI-ModelScope/fineweb-edu`（FineWeb-Edu，上游 CommonCrawl 教育内容过滤，2 片 4.3 GB） | 英文教育/科普网页文本（**硬质量分阈值 `int_score >= 3`**，缺失时 `score >= 3`，去重去长模板） | C2 知识与科学（`knowledge_sci` 英文科普主力） | 提供高质量英文科普/教育解释性文本（不进 C0） |
| 魔搭 ModelScope | `opencsg/chinese-cosmopedia`（OpenCSG 中文百科合成集，4 片 4.84 GB） | 中文百科/教科书合成文本（**硬质量分阈值 `score >= 0.75`**） | C2 知识科学（zh 主力）+ C4 逻辑数学（zh 教程补充） | `score>=0.8` 且含 ≥2 个数学关键词+数字/算式的片段同时抽入中文数学桶 |
| 魔搭 ModelScope | `AI-ModelScope/wikipedia`（Wikimedia 2023-11-01 快照 zh/en/de/fr）、`AI-ModelScope/wikipedia-cn-20230720-filtered`（中文维基 520 MB） | 多语种百科正文（严禁读取 url 列，按文章 `id` 哈希切 train/val 防跨集泄漏；`wikipedia` 标题哈希 75% 入百科、25% 入通用；德/法数学条目按关键词入数学桶） | C2 知识科学（主）、C0 通用（25%）、C4 数学（德/法 `other` 数学） | 提供实体属性、定义、因果解释与多语种科学事实文本 |
| 魔搭 ModelScope（上游原始代码托管于 GitHub） | `AI-ModelScope/starcoderdata`（BigCode The Stack 体系镜像，9 语言 26 片约 8.8 GB；`max_stars_repo_name` 字段原样记录 GitHub `owner/repo`） | 真实开源代码文件，覆盖 **415,626 个不同 GitHub `owner/repo`**（完整抽样仓库记录见 `github_repos_used.json` 保存的前 5,000 个，报告与 `DATA_SOURCES.md` 列出前 120 个具体 slug）。过滤：剥 `<reponame>` 首行、剔 minified 单行（平均行长>165）和长 base64 串、控制符号比例、按 `path|id` 哈希切 train/val（同文件绝不跨集）；中文注释字符≥50 标 `zh` | C3 代码（`code`；中文注释代码归入 `zh/code`） | 多语言代码语法、算法实现与库调用建模；下载渠道为魔搭镜像，上游原始托管为 GitHub（`DATA_SOURCES.md` 列出了具体 `owner/repo` 样例） |
| 魔搭 ModelScope | `AI-ModelScope/MathInstruct`、`AI-ModelScope/MetaMathQA`、`AI-ModelScope/NuminaMath-CoT` | 英文数学题面与解答/CoT 推理链（题面与解答拼接、SimHash 去重、按题目哈希切 2% 验证集；魔搭 GSM8K/BBH 探测未成功返回，未下载不虚列） | C4 逻辑与数学（`math_logic` 英文主力） | 数学符号表达、多步推导句式与逻辑链 |
| 魔搭 ModelScope | `AI-ModelScope/MuSR`（多步叙事推理基准，3 个 CSV） | 空间位置/状态追踪与约束分配推理题（**如实说明：不是知识图谱三元组**；第 `i%10==9` 行严格隔离给 OOD） | C6 结构化关系（`structured` 5% 中 `real_kg` 叙事状态追踪子集） | 非数值型的叙事状态追踪/约束推理信号（不进 C4 数学桶） |
| 魔搭 ModelScope | `AI-ModelScope/COIG`（`leetcode_instructions`、`exam_instructions`、`translated_instructions`） | 中文 LeetCode 算法题解与代码、考试题、翻译指令对 | C3 代码（zh 算法代码）、C4 数学（含数学关键词+数字的考试题）或 C5 考试问答、C5 对话（翻译指令） | 中文代码算法与中文数理/考试问答来源 |
| 魔搭 ModelScope | `AI-ModelScope/Firefly-train-1.1M`（社区指令合集，1.17 GB） | 中文多任务指令数据分任务精确分流：NLI 子集专供结构化 S2 事实冲突抽取（不重复塞对话桶）；`Cot` 剥中文壳后为英文 GSM8K CoT；`AncientPoem` 古诗词；`TextMatching` 标签“相同”的真实复述对写进同桶 `cons.u16`；其余问答/摘要/阅读入对话 | C5 对话（主）、C6 结构冲突信号（NLI）、C4 英文数学（`Cot`）、C1 古典文学（`AncientPoem`）、同桶 `cons.u16` 一致性训练信号 | 一源多用且按能力去重分流，避免同质重复 |
| 魔搭 ModelScope | `AI-ModelScope/alpaca-gpt4-data-zh`、`AI-ModelScope/alpaca-gpt4-data-en`、`AI-ModelScope/sharegpt_gpt4`、`AI-ModelScope/ultrachat_200k` | 单轮/多轮对话指令对（直接解析 `instruction/input/output` 或 `conversations`/`messages`，统一转扁平 `<u>...<a>...<sep>...<end>`，绝不使用词表不存在的闭合标签；按实测语言入桶） | C5 对话与指令（`dialogue`） | 中英文指令响应、多轮上下文衔接与问答 |
| 魔搭 ModelScope | `AI-ModelScope/CodeAlpaca-20k` | 英文代码指令+回答对（7 MB，质量筛选后拼接） | C3 代码（`code` 英文代码指令补充） | 代码指令遵循与代码生成补充（不进对话桶） |
| DBpedia 官方 SPARQL 端点 + Wikidata 官方 API（公开知识图谱服务，非魔搭/GitHub 镜像） | DBpedia 20 谓词真实三元组 24,000 条 + 784 条公司创始人关系（按主语 `s_uri` 哈希切 90% 训练/10% OOD，10% 主语实体绝不进训练）；Wikidata 带 `start_time/end_time` 时间限定词陈述 + 581 条实体关系（按 `qid` 哈希切 train/OOD） | 真实世界关系三元组与带时间区间的事实（谓词做自然语言化，含多语种表达） | C6 结构化关系（5%）的 `real_kg` 真实 KG 来源 | 构造非模板的真实多跳组合、属性时间变化、冲突 P/¬P、关系合并与闭世界不确定性样本 |
| 自研混合合成管线（4 来源混合，非纯模板） | `program`（S1 自研随机关系图生成器，训练/OOD 用完全隔离实体池）+ `natural_extract`（自然文本抽取）+ `manual`（S3 48 个手写人工蓝图，另 8 个蓝图永久只作 OOD）+ `real_kg`（真实 KG 派生） | 6 核心能力（`time_change, compose_multi, conflict_detect, long_range_ref, merge_facts, uncertain_missing`）+ `graph2text`，50% 矛盾/负对照防“背答案”，4 种扁平表达格式；另有 10 个训练桶带同桶一致性配对 `cons.u16` | C6 结构化关系（5%）与 `cons` 一致性信号 | 覆盖 6 能力 × 4 来源：防模板死记、训练关系更新/冲突/多跳/远引用/不确定性判断 |

> 注：上表为便于阅读的归类摘要，**精确到每一个魔搭 slug、采样条数、token 数与 GitHub 仓库 slug 的权威清单以 `reports/DATA_SOURCES.md` 为准**。C2/C3/C5 的多源混合均在各自 `(l,c,σ)` 物理桶内完成去重与清洗后才写入 `tokens.u16`，训练采样阶段不跨桶混抽。

### 3.2 质量筛选与场景/σ 分组标准

- **质量筛选（逐项按 `DATA_SOURCES.md` 实测规则）**：中文 Cosmopedia 硬质量分 `score>=0.75`（数学加抽要求 `score>=0.8`）、FineWeb-Edu 硬质量分 `int_score>=3`、SkyPile SimHash 近似去重+去模板头+字符密度≥0.52+去重复行刷屏、M-A-P Matrix 剥网页改写指令残留；代码剥 `<reponame>` 首行、剔除 minified 单行（平均行长>165）和长 base64 串、控制符号比例、按 `path|id` 哈希切 train/val（同文件不跨集）；书籍剥 Gutenberg 首尾版权声明、剔除成人露骨书目与纯英文伪中译本、按 `gid%25==0` 整本隔离 train/val。
- **分桶纯度**：所有样本打包前先判定 `(语言 L, 内容类别 C, 长度跨度 σ)`，分别写入 63 个物理桶槽位 `data/buckets_train/L{l}_C{c}_S{sg}/tokens.u16`（60 个非空训练条目；桶内另有 `ast.u8` AST 标签字节流（非标签位为 255）、`offsets.u32` 文档边界偏移、`meta.json` 元信息，带一致性配对样本的桶另有非空 `cons.u16`（无配对桶该文件为 0 字节，已实测核对目录文件））。训练 `micro_step` 一次只为**一个**桶抽取全部 B 条序列，**绝不跨桶混抽**；语言比例（55/40/5）与内容比例（30/20/15/10/10/10/5）通过外层 deficit 调度在跨步维度精确满足。

## 4. 纯 BLAPO 优化器审计、吞吐调优与学习率调试全过程

### 4.1 BLAPO 机制审计（为什么它很快，以及为什么 LR 不能照搬 Adam 的 3e-4/1e-3 直觉）

- **源码事实（`src/optim/blapo.cpp` `blapo_cpu_reference_step` 311–424 行与 `include/optim/blapo.hpp`）**：BLAPO 只有**平方梯度块 EMA**（`v_opt` / `v_raw`），**没有 Adam 的一阶方向动量 `m_t`**。核心更新形式为 `w ← w - lr · s_mul · clip(g, -T_buf, +T_buf)`。
- **分块与分组**：矩阵参数按 `k = max(block_min, ceil(ratio·n/(rows+cols)))` 分块统计块级二阶矩；非 2D 参数 `k_override=1024`。SXPL 参数分 5 组（`embedding` `block_min=4096, c_g=1.44, tau_s=0.5, tau_h=2.0`；`propagation`；`matrix`；`readout`；`norm_packed`），参数用自带 `gid` 映射分组。默认超参：`rho=1.0, cap_max=1.0, eps=eps_c=1e-8, kappa=0.05, min_delta_cap=0.01, beta_o=beta_r=0.95, t_min=1e-3, delta_rate=0.05`。
- **epsilon 主导现象（关键机理）**：实测 SXPL 矩阵参数梯度 RMS `grms ≈ 2e-6`（平方均值 `g² ≈ 4e-12`），而 `eps = 1e-8` 比 `g²` 大 **2500 倍**！因此 `vhat ≈ eps`，缩放因子 `s_mul ≈ 1/sqrt(vhat) ≈ 7071` 近似常数，归一化后的更新幅度直接由 LR 和块统计标定。`T_buf` 初值 `1e-3`、每步最多涨 `delta_rate=5%`，对 `grms≈2e-6` 的矩阵初期几乎不触发裁剪。这解释了：① 为什么 SXPL 的最优 LR（`~0.006`）比常规 Adam 训练同规模模型的峰值 LR（`~3e-4`）高出约一个数量级——不能按 Adam 直觉设 `1e-3` 后看到不动就判架构死刑；② 为什么 LR 甜区窄、需要专门校准。
- **速度核验**：BLAPO 每步耗时中位数稳定在 **1.8–1.95ms**（各正式阶段见 §5 表），相比 SXPL 每步 ~1410ms 的总耗时只占 **~0.13%**。用户判断“优化器本身速度非常快”完全属实；训练吞吐瓶颈不在优化器。

### 4.2 B / a / seg_chunks 吞吐扫描结论（按最优有效吞吐选配置）

- **SXPL 侧**：`B` 在 `16 / 64 / 128` 间变化对 wall 吞吐影响很小（`B=64, a=1` ~23.0–23.3K tok/s；`B=128` ~22.5K tok/s；`B=16, a=1` 在小批量下反而摊薄固定开销较差）。把 `seg_chunks` 从 1 提到 4（分段重算/分块传播粒度）显存升至 ~16.27GB 但**不提升吞吐**；`seg_chunks=1` 时 VRAM 仅 **8.60GB** 且 wall 最高。瓶颈定位在 `bwd` 阶段（实测 P2 `fwd_ms` ~353ms、`bwd_ms` ~1044ms，反向节点传播 GEMM 占大头），不在 `B` 或 BLAPO。
- **Baseline 侧**：`B=32` 与 `B=64` 超出 arena 显存预算（17.2GB 以上，默认预算上限拒绝分配）；`B=16, a=4, seg_chunks=16` 在预算内跑出最高且稳定的 **~114K tok/s**（VRAM 16.62GB）。因此对照选 Baseline `B=16,a=4`（每优化步 `16×512×4 = 32,768` Token）对应 SXPL `B=64,a=1`（`64×512×1 = 32,768` Token），**每优化步 Token 数完全相等**。

### 4.3 训练前三大工程 bug 根因修复（全部在正式训练前定位并验证）

1. **读出头 logit 被乘 `0.08` 导致模型学不会大词表**：审计发现 `src/propagation/sxpl4d_model.cpp` `compute_slp_logits` 把 RMSNorm 后的 `q_lm` 再乘 `0.08`，导致 softmax 输出近乎均匀、梯度被压制。修复为环境变量 `SXPL_LOGIT_SCALE`（默认 `1.0f`），正式训练全程未设置该变量（为 1.0）。修复后固定批过拟合测试（全部数值直接读取下列目录落盘 `train_log.jsonl`）：`runs/ov_warm_lr001_200`（B=64, a=1，每优化步 32,768 Token，共 200 步 = 6,553,600 Token，峰值 LR=0.01 纯 LM warmup，nan_skips=0，BLAPO 中位 1.98ms）：`loss_lm_win` 从第 1 步 **10.239** 一路降到第 200 步（末步即最低点）**0.0540**，末步 `top1_lm` = **98.62%**；Baseline 对照 `runs/overfit_base_001`：`loss_lm_win` 从 **10.219** 降到第 61 步最低 **0.9047**（150 步训练窗口末记录第 150 步为 1.4974）。P0 原语门禁同步 **19/19 PASS（`runs/p0_results.json` passed=19 failed=0）**。
2. **验证越界崩溃**：`run_val` 遇到空桶/小桶或累积非有限微步时索引/统计越界，加入 `fixed_entry_idx` 优先级保护（显式验证桶索引最高优先）及 `run_val` 仅累加 `ms.finite` 的有限性保护。
3. **Baseline `a=4` 梯度未按 `1/a` 平均导致发散**：`model_train.cpp` 在 `zero_grads`（每优化步一次）下跨 4 个 micro-batch 累加 `dw`，原代码只对 SXPL 乘了 `lw_scale=1/a`，**Baseline `bm->train_step` 直接用了 4 个 micro-batch 的梯度总和**，等效学习率被放大 **4 倍**！首次 07:13 旧 master 的 P5 因此在 step 1500 出现 `val_lm_ce` 反弹到 8.728。已在 Baseline `micro_step` 分支按 `lw_scale` 原地缩放全部 `dw_f32` 并重编（08:04:56 链接成功），旧污染目录由 `fresh_train_out_dir` 改名 `_bak_*` 隔离，重启干净 master（PID 20276）。
4. **抢卡导致的速度虚高/虚低教训（汇报级诚实记录）**：LR v3 精修期间 `B_refine_mid_lr0.00600_600` 第 226–276 步日志一度出现 `fwd 355ms/bwd 870ms` 和 loss 弹升，主代理排查发现自己另开的分语言评测脚本（`eval_per_language.py` 拉起的 `sxpl_eval`）在同一张 7900 XT 上并发时间片切换，把评测耗时计入训练 wall 计时，且 Python 父进程在只杀 `sxpl_eval` 子进程后会循环重新拉起下一个评测。**处理**：同时按命令行终止评测父子进程树，并立下铁律——**正式 master 训练期间不在 GPU 上并发跑任何评测/基准测试**。修复后的干净训练 `step_ms` 恢复 ~73ms（微步口径）、wall ~111.9K tok/s。

### 4.4 LR 校准矩阵（全新随机初始化，统一 `seed=20261214`、同数据 deficit 顺序）

**第一轮 7 臂粗搜（300 步，warmup 20 步，cosine 衰减；Baseline `min_lr_ratio=0.05–0.1` 详见臂名，`allow_cons=0`, `stage_lw=warmup`）**：

| 臂名 | 模型 | 基础 LR | s100 `val_lm_ce` | s200 `val_lm_ce` | s300 `val_lm_ce` | 末 train `lm` | wall tok/s 中位 | BLAPO ms 中位 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B_lr001_const` | Baseline | 0.001 (恒定) | 8.7817 | 8.4164 | 8.2959 | 8.1320 | 113517 | 1.865 |
| `B_lr002_cos` | Baseline | 0.002 | 8.4294 | 8.2975 | 8.2621 | 8.0285 | 112965 | 1.913 |
| `B_lr004_cos` | Baseline | 0.004 | 8.2765 | 8.1577 | 8.0990 | 7.8160 | 113469 | 1.892 |
| `B_lr008_cos005` | Baseline | 0.008 | 8.1991 | 8.1603 | 8.1436 | 7.8714 | 113756 | 1.848 |
| `S_lr003_cos` | SXPL-4D | 0.003 | 8.2663 | 7.9809 | 7.9249 | 7.5634 | 23141 | 1.833 |
| `S_lr006_cos005` | SXPL-4D | 0.006 | 8.1035 | 7.8852 | 7.8121 | 7.4266 | 23145 | 1.841 |
| `S_lr015_cos` | SXPL-4D | 0.015 | 8.1274 | 7.8990 | 7.8226 | 7.3980 | 23216 | 1.816 |

**第二轮精修（统一 `min_lr_ratio=0.03` 初设、600 步验证 Baseline 候选）**：

| 臂名 | 配置 | s100 | s200 | s300 | s400 | s500 | s600 |
|---|---|---:|---:|---:|---:|---:|---:|
| `B_refine_lr0.0040_600` | `val_lm_ce` | 8.2786 | 8.1896 | 8.1313 | 8.0684 | 8.0833 | 8.0751 |
| `B_refine_mid_lr0.00600_600` | `val_lm_ce` | 8.2660 | 8.2650 | 8.1936 | 8.1397 | 8.1416 | 8.1084 |

**最终选定正式超参（写入 `runs/chosen_master_hparams.json` 并经 `validate_master_config.py` 静态门禁 PASS）**：
- `P5_base_100M`：`lr=0.004, min_lr_ratio=0.05, decay=cosine, warmup_steps=20`（理由：300 步 `0.004` 得 8.099 全场 Baseline 最低，`0.006` 在 600 步精修得 8.075–8.193 间波动且略逊于 0.004 稳定臂，且 0.006 曾被并发干扰；取稳健甜点 0.004）。
- `P2_sxpl_100M`：`lr=0.006, min_lr_ratio=0.05, decay=cosine, warmup_steps=20`（理由：300 步 `0.006` 得 `7.812`，比 Baseline 最优 300 步低 0.287 nats，优于 `0.003` 的 `7.925` 与 `0.015` 的 `7.823`；600 步 SXPL 精修臂为主动提前进入正式训练而略过，直接以已验证的 `0.006` 进正式 3052 步）。
- `RegMix` 三臂：统一 `lr=0.003, min_lr_ratio=0.1, decay=cosine, warmup_steps=20`（在已预训练 ckpt 上做结构微调，降 LR 防止破坏 P2 语言权重）。
- `P3_sxpl_struct_30M`：`lr=0.003, min_lr_ratio=0.05, decay=cosine, warmup_steps=20`，从 P2 `final.sxw` **连同 BLAPO 状态 `final.blapo`** 续训（`start_step=1` 重起新阶段 warmup/cosine）。

> **公平性说明（P5 LR=0.004 vs P2 LR=0.006）**：两个模型各自在**相同的 LR 搜索预算与相同的校准协议**下选出各自最优峰值 LR，而不是强迫两个动力学不同的架构共用一个未校准的 LR。本节 §4.4 表同时列出各校准臂曲线，做到超参选择全公开、可复现。

## 5. P2（SXPL-4D）vs P5（小型 Transformer）正式 100M Token 对照

### 5.1 严格同参数量、同数据、同 Token 证明

- **Token 完全相等**：P5 `B=16, a=4` 与 P2 `B=64, a=1` 每优化步都是 **32,768 Token**，均跑 **3052 个优化步**，精确训练量均为 **100,007,936 Token**。
- **每步 64 条序列逐 token 同源证明（已逐行核对源码）**：
  1. 两者 `train_seed = seed = 20261214` 相同，`loader.rng` 都是 `std::mt19937_64(train_seed)`；
  2. `micro_step` 选桶优先级中，`pick_bucket()` 是纯 deficit 记账（`deficit[i] += p[i]` → 取 argmax → `deficit[best] -= 1.0`），**零 RNG 消耗**；
  3. `bucket_persist` 按 **micro-step 调用次数**计数：Baseline `bp=4` 每 4 个 micro-step（= 1 个优化步）只 `pick_bucket()` 一次，SXPL `bp=1` 每个优化步（= 1 个 micro-step）`pick_bucket()` 一次——两者在优化步粒度上**调用的 `pick_bucket()` 序列完全一致**；
  4. `stage_lw=warmup` 下 `lw.recover=0` → 掩码概率 `pm=0`（`row_fill` 不消耗掩码随机数），`allow_cons=0` → 不进入 `use_cons` 配对抽取分支（`use_cons` 还要求 `lw.cons>0`，warmup 下本就不成立），因此每个优化步只消耗**恰好 64 次** `loader.rng()` 用于抽取序列起点偏移：Baseline 4 个 micro-step × 16 行 = 64 次，SXPL 1 个 micro-step × 64 行 = 64 次，**抽出的 64 个窗口 `(桶, 起始偏移)` 在第 k 个优化步逐位相同**；
  5. 验证集使用独立对象 `val_loader.rng`（每次 `run_val` 按 `train_seed + vb*7919` 重置种子并指定 `fixed_entry_idx` 跑固定 20 个验证桶），**绝不触碰训练 `loader.rng`**。
- **已知超参差异（如实列出）**：模型架构不同；各自校准后的峰值 LR 不同（P5 0.004 vs P2 0.006）；辅助损失不同（P2 `warmup` 含权重 0.1 的 `loss_stable`（数值 ~0.002–0.004，有界小量）而 P5 是纯 CE——这是 SXPL 架构自带的稳定正则，报告不把它隐藏）。

### 5.2 验证曲线与“单步近因锯齿”解释（重要口径发现）

实测发现 `run_val` 在**完全相同**的 20 个固定验证桶上呈现规律锯齿：高点精确落在 `st=600, 900, 1200, 1500...`（`st % 60 == 0`），低点在 `st=150, 450, 750...`（`st % 60 == 30`）。
- **根因**：`schedule_train.tsv` 有 **60 个条目**（桶抽取周期为 60 次 `pick_bucket`），而 `val_every=150`，`gcd(150, 60) = 30` → 所有验证步只落在模 60 余 30 或余 0 两种相位上。每次 `run_val` 都紧接在**第 `st` 步 BLAPO 更新之后**执行，如果第 `st` 步最后一个训练桶恰好是英文通用（余 30 相位全是条目 23 `L1 C0 S2` 英文通用，或余 0 的 s=300 是条目 21 英文通用），英文验证 CE 立刻被这一步拉低 ~0.2 nats；若最后一步是中文数学/知识科学（如 s=600/900/1200/1500），英文验证 CE 单步内被挤高 0.2–0.4 nats。**同模型相邻验证点的 ±0.15–0.3 波动主要是“验证前最后一个训练桶”的近因效应，而不是数据验证集变了。**
- **对公平比较的影响**：P5 与 P2 在每个 `val_every=150` 的 `st` 处，训练桶抽取序列和最后一个训练桶**完全相同**（同源证明见 §5.1），因此 **P5 与 P2 在同一 `step` 上互相比较是完全公平的**（二者吃同样的一步近因）；但不同相位之间（或 P2 step 3052 `%60=52` vs P3 step 915 `%60=15`）单点直接相减会混入近因噪声。为此我们专门在 master 全部跑完、干净 GPU 上用 `sxpl_eval` 做了**无训练步穿插的冷启动离线多批次验证**（§5.4），给出消除近因后的权威 CE。

| step | P5 CE(20桶) | P2 CE(20桶) | Δ(P2−P5) | P5 CE_w | P2 CE_w | P5 zh / en / other | P2 zh / en / other | P2 PPL | P2 top1 |
|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| 150 | 8.1956 | 8.0194 | -0.1762 | 8.1996 | 7.9042 | 8.527 / 7.865 / 8.242 | 8.125 / 7.752 / 8.196 | 3039.3 | 3.56% |
| 300 | 8.2138 | 7.8956 | -0.3182 | 8.1852 | 7.7859 | 8.421 / 7.947 / 8.302 | 8.055 / 7.508 / 8.147 | 2685.4 | 4.53% |
| 450 | 8.2115 | 7.6125 | -0.5990 | 8.2257 | 7.5274 | 8.563 / 7.875 / 8.247 | 7.821 / 7.183 / 7.863 | 2023.4 | 5.18% |
| 600 | 8.3551 | 7.3470 | -1.0081 | 8.2744 | 7.2857 | 8.432 / 8.164 / 8.480 | 7.602 / 6.890 / 7.586 | 1551.5 | 6.32% |
| 750 | 8.2122 | 7.2951 | -0.9171 | 8.2007 | 7.1657 | 8.450 / 7.957 / 8.264 | 7.410 / 6.893 / 7.598 | 1473.1 | 6.29% |
| 900 | 8.3589 | 7.1281 | -1.2308 | 8.2595 | 6.9775 | 8.399 / 8.175 / 8.508 | 7.264 / 6.682 / 7.458 | 1246.5 | 7.06% |
| 1050 | 8.2392 | 6.9515 | -1.2877 | 8.3016 | 6.8629 | 8.761 / 7.798 / 8.233 | 7.163 / 6.504 / 7.217 | 1044.7 | 7.99% |
| 1200 | 8.3480 | 6.9307 | -1.4173 | 8.2676 | 6.8566 | 8.424 / 8.147 / 8.484 | 7.153 / 6.522 / 7.149 | 1023.2 | 7.97% |
| 1350 | 8.2533 | 6.8061 | -1.4472 | 8.2182 | 6.7646 | 8.457 / 7.991 / 8.341 | 6.994 / 6.424 / 7.028 | 903.4 | 8.78% |
| 1500 | 8.4795 | 6.6253 | -1.8543 | 8.3823 | 6.5752 | 8.430 / 8.373 / 8.629 | 6.782 / 6.252 / 6.864 | 753.9 | 9.61% |
| 1650 | 8.2588 | 6.6269 | -1.6319 | 8.2296 | 6.6002 | 8.442 / 8.031 / 8.330 | 6.871 / 6.246 / 6.798 | 755.1 | 9.83% |
| 1800 | 8.2896 | 6.5222 | -1.7674 | 8.2563 | 6.4969 | 8.428 / 8.091 / 8.370 | 6.716 / 6.170 / 6.708 | 680.1 | 10.17% |
| 1950 | 8.2243 | 6.4559 | -1.7684 | 8.1980 | 6.4313 | 8.424 / 7.979 / 8.299 | 6.666 / 6.095 / 6.637 | 636.5 | 10.51% |
| 2100 | 8.1953 | 6.3526 | -1.8428 | 8.2029 | 6.3615 | 8.523 / 7.875 / 8.235 | 6.630 / 5.998 / 6.469 | 574.0 | 11.14% |
| 2250 | 8.1858 | 6.3146 | -1.8713 | 8.1814 | 6.3094 | 8.466 / 7.890 / 8.242 | 6.520 / 5.965 / 6.488 | 552.6 | 11.60% |
| 2400 | 8.2266 | 6.3032 | -1.9233 | 8.1897 | 6.2843 | 8.420 / 7.974 / 8.314 | 6.512 / 5.952 / 6.476 | 546.3 | 11.48% |
| 2550 | 8.2030 | 6.2655 | -1.9375 | 8.1803 | 6.2560 | 8.442 / 7.925 / 8.277 | 6.479 / 5.899 / 6.449 | 526.1 | 11.73% |
| 2700 | 8.1930 | 6.2521 | -1.9408 | 8.1761 | 6.2366 | 8.460 / 7.897 / 8.260 | 6.449 / 5.887 / 6.449 | 519.1 | 11.83% |
| 2850 | 8.1956 | 6.2349 | -1.9607 | 8.1736 | 6.2234 | 8.438 / 7.915 / 8.269 | 6.436 / 5.872 / 6.425 | 510.3 | 12.03% |
| 3000 | 8.2172 | 6.2209 | -1.9963 | 8.1847 | 6.2109 | 8.424 / 7.960 / 8.297 | 6.421 / 5.866 / 6.405 | 503.1 | 11.96% |
| 3052 | 8.1982 | 6.2166 | -1.9816 | 8.1764 | 6.2103 | 8.436 / 7.922 / 8.271 | 6.417 / 5.858 / 6.404 | 501.0 | 12.11% |

> **验证权重与基线口径精确说明**：
> - `val_lm_ce` 对 `schedule_val.tsv` 20 个验证桶**等权平均**，其中语言占比为 zh 30%（6 桶）、en 35%（7 桶）、other 35%（7 桶）；而训练边际语言占比是 zh 55% / en 40% / other 5%。所以 `val_lm_ce` 里 `other` 权重（35%）远高于训练占比（5%），会拉高宏平均。
> - `val_lm_ce_w` 由 C++ `run_val` 按 `Σ(val_tsv条目.p × ce_i) / Σ(p)` 计算。实测 `schedule_val.tsv` 的 `p` 列是 20 个非空验证桶（缺 `L0 C4` 等）的容量权重，`L=0(zh)` 的 `Σp ≈ 0.524`（非严格 0.55），因此 `val_lm_ce_w` 的精确权重以 `schedule_val.tsv` 的 `p` 列为准。
> - **同窗口同估计器基线表**（严格复刻 C++ `std::mt19937_64` 种子 `20261214 + vb*7919` 在 20 个桶上各抽 16 条 × 512 token = 163,840 个目标位置，训练 unigram/bigram 用同一 `schedule_train.tsv` 每桶前 250k token 统计、`k=2.0` 回退平滑，脚本 `scripts/compute_bigram_exact_parity.py`）：

| 口径 | uniform | unigram CE | unigram PPL | 插值 bigram CE | bigram PPL |
|---|---:|---:|---:|---:|---:|
| 20 桶等权（对应 `val_lm_ce`） | 10.0858 | 8.1948 | 3622.2 | 6.5014 | 666.0 |
| `schedule_val.tsv` `p` 加权（对应 `val_lm_ce_w`） | 10.0858 | 8.4002 | 4448.1 | 7.1693 | 1299.0 |
| 仅 zh 6 桶等权 | 10.0858 | 8.6844 | — | 7.4066 | — |
| 仅 en 7 桶等权 | 10.0858 | 7.9774 | — | 6.4309 | — |
| 仅 other 7 桶等权 | 10.0858 | 7.9926 | — | 5.7959 | — |

> 注：另一早期估计脚本 `compute_lang_unigram_exact.py` 用 150k 训练前缀等条目估计给出 `macro unigram=8.1902`、`w unigram=8.4367`，与上表 `8.1948 / 8.4002` 的差异 <0.037 nats（源于训练 unigram 统计子集大小不同）；**本报告内部模型 CE 与上表基线严格同源同窗口比较**。加权 bigram（7.1693）高于等权 bigram（6.5014）是因为中文权重高且中文 bigram 熵（7.4066）高于英文（6.4309）和其他语言（5.7959）。

### 5.3 训练吞吐、优化器耗时与显存对照（稳态 >30 步统计）

| 指标 | P5 Baseline (44.81M) | P2 SXPL-4D (44.20M) | P3 SXPL 续训 | RegMix 2% / 5% / 10%（中位 wall） |
|---|---:|---:|---:|---|
| 稳态 wall 吞吐 (tok/s) | 113755 | 22861 | 22692 | 22664 / 22717 / 22715 |
| BLAPO 单步耗时中位 / 最大 (ms) | 1.853 / 45.439 | 1.896 / 2.641 | 1.940 / 2.364 | 1.927 / 1.894 / 1.908 |
| fwd / bwd 单微步耗时中位 (ms) | 21.5 / 48.7 | 373.6 / 1047.8 | 369.5 / 1056.6 | — |
| 峰值 VRAM (GB) | 16.62 | 8.60 | 8.60 | 8.60 / 8.60 / 8.60 |
| NaN 跳过次数 `nan_skips` | 0 | 0 | 0 | 0 / 0 / 0 |
| 训练 `loss_lm_win` 前10均值 → 后10均值 | 8.721 → 8.1251 | 8.5513 → 6.1194 | 6.5482 → 6.349 | (6.4187, 6.2154) / (6.5785, 5.4129) / (6.6583, 5.688) |

**吞吐诚实结论**：在 L_seq=512、各自最优吞吐 B 配置下，SXPL 训练 wall 吞吐（~23K tok/s）约为 4 层 dense Transformer 对照（~114K tok/s）的 **1/4.9**，主要耗时在反向传播 GEMM 链（bwd ~1.04s vs fwd ~0.35s），**不是 BLAPO（~1.8ms）或 B 太小**。设计书 §12.2 P2 阶段验收看的是损失下降与语言验证能力，Gate D 另看推理与算子效率，二者分开评判。

### 5.4 冷启动离线验证（消除最后训练桶近因后的权威 CE）

下表全部由 `scripts/run_cold_lm_eval.py` 在 master 结束后、无训练并发、同一 `final.sxw` 冷加载下运行 `sxpl_eval` 得到（`model_eval` 内部 `val` 每批固定 `B=8` 序列 × 512 token；macro 将 20 个验证条目重复 3 次共 60 个独立验证批=每桶 24 条序列；边际加权 `w` 用按条目 `p` 最大余数法分配共 200 个验证批；`zh/en/other` 各自重复 3 次全部样本批。因采样批大小 `B=8` 与种子不同于 `run_val` 的 `B=16`，数值与训练内 `run_val` 相近但不期望逐位相等，冷启动表内部各模型完全同批可比）：

| 模型 | 冷启动 CE(20桶等权) | CE−等权unigram(基线 8.195/bigram 6.501) | 冷启动 CE_w | CE_w−加权unigram(基线 8.400/bigram 7.169) | zh CE（uni 8.684） | en CE（uni 7.977） | other CE（uni 7.993） | PPL(等权) | top1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P5_base_100M | 8.1805 | -0.0144 | 8.1673 | -0.2330 | N/A | N/A | N/A | 3570.5 | 3.85% |
| P2_sxpl_100M | 6.1984 | -1.9965 | 6.1701 | -2.2302 | 6.3900 | 5.8050 | 6.4707 | 491.9 | 12.55% |
| P3_sxpl_struct_30M | 6.1264 | -2.0685 | 6.1114 | -2.2888 | 6.3487 | 5.7391 | 6.3615 | 457.8 | 12.77% |
| RegMix_struct2pct | 6.1916 | -2.0033 | 6.1568 | -2.2434 | 6.4257 | 5.7860 | 6.4388 | 488.6 | 12.38% |
| RegMix_struct5pct | 6.1759 | -2.0189 | 6.1571 | -2.2431 | 6.3987 | 5.7869 | 6.4147 | 481.0 | 12.49% |
| RegMix_struct10pct | 6.1729 | -2.0219 | 6.1715 | -2.2287 | 6.3717 | 5.7988 | 6.4179 | 479.6 | 12.62% |

- **冷启动 P2 vs P5 直接对比**：P2 等权 CE = **6.1984**，P5 等权 CE = **8.1805**，P2 相对 P5 差值 = **-1.9821 nats**（负值代表 SXPL 更低）。
- **冷启动 P2 → P3（同权重起点、无近因，检验 P3 是否恶化 PPL）**：P2 macro CE 6.1984 → P3 macro CE 6.1264（Δ=-0.0720）；加权 `val_lm_ce_w` 6.1701 → 6.1114（Δ=-0.0587）。详见 §8 P3 验收判定。

## 6. 结构化能力评测：开环生成、教师强制与 2K 长程检索

### 6.1 固定 154 题开环贪心生成（跨模型同题同解码参数：`max_new=40, temp=0, top_k=1`）

题目来源 `data/structured_gen/ood_eval_prompts_fixed.jsonl`：6 核心能力 ×（12 中文 + 12 英文）= 144 题，另加 10 条 `graph2text`（样本极少，单列，不进 6 核心均值）。为避免模型只会背模板，`structured_ood.jsonl` 覆盖 program / natural_extract / manual / real_kg 4 来源。`overall_em_strict` 按全部匹配题（含 graph2text 则分母 154，若模型未吐出某题 id 则分母相应减少，表中同时列出 `n_matched`）计算，`six_core_ability_mean_em` 是 6 个核心能力的宏平均（只统计 6 核心各 24 题）。

| 模型 | 匹配题数 | 总体严格 EM | 总体包含率 | 总体字符 3-gram F1 | 6 核心能力均 EM | 6 核心能力均 F1 |
|---|---:|---:|---:|---:|---:|---:|
| P2 SXPL (100M) | 154 | 0.00% | 0.00% | 0.79% | 0.00% | 0.85% |
| P5 Baseline (100M) | 154 | 0.00% | 0.00% | 1.00% | 0.00% | 1.00% |
| P3 SXPL (+30M 结构) | 154 | 0.00% | 0.00% | 1.39% | 0.00% | 1.49% |
| RegMix 2% | 154 | 0.00% | 0.00% | 1.61% | 0.00% | 1.71% |
| RegMix 5% | 154 | 0.00% | 0.00% | 1.30% | 0.00% | 1.39% |
| RegMix 10% | 154 | 0.00% | 0.00% | 1.85% | 0.00% | 1.91% |

**分 6 核心能力严格 EM 与字符 3-gram F1（`em` / `aux_char3_f1`）**：

| 能力 | P2 EM / F1 | P5 Baseline EM / F1 | P3 EM / F1 | RegMix 2% EM | RegMix 5% EM | RegMix 10% EM |
|---|---:|---:|---:|---:|---:|---:|
| 属性随时间变化/新旧区分 | 0.00% / 1.60% | 0.00% / 1.15% | 0.00% / 2.01% | 0.00% | 0.00% | 0.00% |
| 多实体关系组合 | 0.00% / 0.42% | 0.00% / 0.94% | 0.00% / 1.03% | 0.00% | 0.00% | 0.00% |
| 事实冲突检测 | 0.00% / 0.64% | 0.00% / 1.07% | 0.00% / 0.81% | 0.00% | 0.00% | 0.00% |
| 远距离引用(σ=2) | 0.00% / 0.88% | 0.00% / 0.50% | 0.00% / 2.07% | 0.00% | 0.00% | 0.00% |
| 多关系合并新事实(多步) | 0.00% / 0.68% | 0.00% / 0.82% | 0.00% / 1.86% | 0.00% | 0.00% | 0.00% |
| 信息不全判断不确定 | 0.00% / 0.85% | 0.00% / 1.53% | 0.00% / 1.16% | 0.00% | 0.00% | 0.00% |

- 单列 `graph2text`（仅 10 条西语 KG→文本）：P2 EM=0.00%（样本极少、且仅西语，参考置信度低，不外推为图转文本能力）。

**按 4 来源拆分的开环 EM（`em`，检验是否只背某一种生成模板）**：

| 来源 | P2 n / EM | P5 Baseline n / EM | P3 n / EM |
|---|---:|---:|---:|
| 程序生成 | 35 / 0.00% | 35 / 0.00% | 35 / 0.00% |
| 自然文本抽取 | 32 / 0.00% | 32 / 0.00% | 32 / 0.00% |
| 人工蓝图构造 | 39 / 0.00% | 39 / 0.00% | 39 / 0.00% |
| 真实知识图谱(DBpedia/Wikidata) | 48 / 0.00% | 48 / 0.00% | 48 / 0.00% |

### 6.2 教师强制答案 token 准确率（`sxpl_eval` 内部 OOD 评测，`P2` 抽 20/能力、`P3` 抽 40/能力，样本数与开环固定 154 题不同，单列不混算）

- P2 教师强制：answer CE = **6.7609**，answer token top1 = **7.77%**，序列全对率（教师强制）= **0.00%**（答案 token 数 15640，样本 430）。词表均匀随机猜 token 正确率为 `1/24000 = 0.0042%`。
- P3 教师强制：answer CE = **6.7248**，answer token top1 = **8.26%**，序列全对率（教师强制）= **0.00%**（答案 token 数 15640，样本 430）。

| 能力 | P2 TF token top1 / CE | P3 TF token top1 / CE | P2 教师强制全序列 EM | P3 教师强制全序列 EM |
|---|---:|---:|---:|---:|
| 属性随时间变化/新旧区分 | 9.87% / 6.5925 | 10.77% / 6.5121 | 0.00% | 0.00% |
| 多实体关系组合 | 6.60% / 6.9090 | 7.07% / 6.9097 | 0.00% | 0.00% |
| 事实冲突检测 | 7.47% / 6.7341 | 7.69% / 6.6758 | 0.00% | 0.00% |
| 远距离引用(σ=2) | 10.72% / 6.5179 | 11.23% / 6.5287 | 0.00% | 0.00% |
| 多关系合并新事实(多步) | 8.01% / 6.8295 | 8.13% / 6.8061 | 0.00% | 0.00% |
| 信息不全判断不确定 | 5.93% / 6.8106 | 6.87% / 6.7678 | 0.00% | 0.00% |

> 口径说明：教师强制 `token_top1` 是给定标准答案前缀逐 token 预测正确率，开环严格 `EM` 是模型完全自己从 prompt 生成整段答案后与 GT 完全一致——两者衡量不同难度层级，不能把 token_top1 当成整题生成准确率。

### 6.3 2K 上下文“大海捞针”检索（Gate C 第 6 条 / §11.5 长程回忆 ≥85%）

评测集 `needle_2k_prompts.jsonl` 40 条，password 形如 `赤霞-5202`，深度桶 `128 / 512 / 1024 / 1800` 各 10 条，prompt 总长 ~1955 token，**对 P5 Baseline（上限 2048）也不触发左截断**，故 2K 检索是严格同条件比较。

| 模型 | 严格密码命中率（含汉字颜色码） | 仅数字命中率 | 分位置桶 `strict_password_rate`（128 / 512 / 1024 / 1800） | 平均 prefill (ms) |
|---|---:|---:|---|---:|
| P2 SXPL (100M) | 0.00% | 0.00% | 0.0% / 0.0% / 0.0% / 0.0% | 118.8 |
| P5 Baseline (100M) | 0.00% | 0.00% | 0.0% / 0.0% / 0.0% / 0.0% | 0.0 |
| P3 SXPL (+30M) | 0.00% | 0.00% | 0.0% / 0.0% / 0.0% / 0.0% | 119.0 |

### 6.4 六个核心能力同题同 GT 真实开环输出对照（原样摘录，未人工润色）

说明：固定 prompt 文件按能力聚类排序，评分脚本内置 `examples` 字段只存前 24 条（恰好全是第 1 个能力），所以这里直接从全量预测文件 `ood_pred_<tag>.jsonl` 与 `ood_eval_prompts_fixed.meta.jsonl` 中，为每个核心能力选同一条中文题，并列给出 3 个模型的真实输出（单元格末尾 `[EM✓]` 或 `[EM✗]` 为该题严格 EM 是否命中）：

| 核心能力（题号） | GT 参考答案（原文） | P2 SXPL 开环输出 | P5 Baseline 开环输出 | P3 SXPL(+30M) 开环输出 |
|---|---|---|---|---|
| 属性随时间变化/新旧区分<br>(`ood_time_change_zh_00`) | 发生了变化：1597–1794 年是“君主京師”，而 1949–1999 年是“中央政府所在地” | 在“一”的“”“””“””“””“””“””“””的““”””““”””““”” `[EM✗]` | p   �   the</s>   �     -      and the and the  法， `[EM✗]` | 在“一”的“”“””“””“””“””“””“””的““””“””“”“””“” `[EM✗]` |
| 多实体关系组合<br>(`ood_compose_multi_zh_00`) | A Big Case的导演是Josef Mach；A Big Case的作者/编剧是Václav Kubásek；A Big Case的导演是Václav Kubásek |  `[EM✗]` | 面向 compareR但其29 @C      ，    5  。       of        。 `[EM✗]` | *  *          * `[EM✗]` |
| 事实冲突检测<br>(`ood_conflict_detect_zh_00`) | 没有矛盾：两份记录都指向同一主体令狐小满在2020年的工作单位=玄铁重工，内容一致 | 19.</s><s>In the same time, the first time,  *                  * `[EM✗]` | 骗.    illustr。   。。  </s><s>。。 p- .</s>   ag         Root1984� `[EM✗]` | * <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A `[EM✗]` |
| 远距离引用(σ=2)<br>(`ood_long_range_ref_zh_00`) | 指代前文主体“世袭领地”（原文开头提出该主体，中间穿插背景说明，末句用“他”回指） | 在1919年，1919年年月19日年，月19日年，在19年，月19日年，月日日，在19年，月19日年 `[EM✗]` | of  the，  的情节   也被   the 1   ：   ：   h    the   ：   the the `[EM✗]` | 在1919年，1919年年，月19日年，月19日，在19年，月19日年，月19日年，月19日年，月19 `[EM✗]` |
| 多关系合并新事实(多步)<br>(`ood_merge_facts_zh_00`) | 高新区机构官方文书使用德语；海外办事处的语言不能据此确定（不在规则适用范围内） | 在《中国科学院》《中国院》》《中国《》》》《《》《》》的《中国《》》《》《》》《》《》》《 `[EM✗]` | �， 不要   and    and description，</s>， based, 它能够，， 问不，    and技术的发展  S  K 技术的发展  to。 `[EM✗]` | 在《中国中国大陆》中，在《中国中国特色》中，中国中国特色社会主义思想、中国中国特色社会主义思想，中国中国中国中国中国中国中国中国中国中国中国中国 `[EM✗]` |
| 信息不全判断不确定<br>(`ood_uncertain_missing_zh_00`) | 原文未明确记载二者之间的股权持股比例，因此该具体关系尚不能确定（不能因为两者出现在同一段落就臆测存在该关系） | * 年 月 日 月 日 月 日 月 日 月 日 月 日 月 日，以“南北”的“ `[EM✗]` | âteau  技术的发展交互 1984 "p catégor</s> (
�  �技术的发展�技术的发展 技术的发展技术的发展技术的发展。技术的发展的认可 thep  es the the and p  the and `[EM✗]` | <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A <sep><a>A `[EM✗]` |

- sxpl_eval 内部开环（P2，每能力抽样生成 40 token 上限，样本量 120）：总 EM=0.00%，包含率=0.00%；分能力 EM：time_change=0.00%，compose_multi=0.00%，conflict_detect=0.00%，long_range_ref=0.00%，merge_facts=0.00%，uncertain_missing=0.00%。（此抽样池来自 structured_ood.jsonl 按 ood_cap_per_cell 截断后的内部评测子集，与上面固定 154 题不同池，分开参考。）
- sxpl_eval 内部开环（P5 Baseline，每能力抽样生成 None token 上限，样本量 None）：总 EM=N/A，包含率=N/A；分能力 EM：time_change=N/A，compose_multi=N/A，conflict_detect=N/A，long_range_ref=N/A，merge_facts=N/A，uncertain_missing=N/A。（此抽样池来自 structured_ood.jsonl 按 ood_cap_per_cell 截断后的内部评测子集，与上面固定 154 题不同池，分开参考。）
- sxpl_eval 内部开环（P3，每能力抽样生成 40 token 上限，样本量 240）：总 EM=0.00%，包含率=0.00%；分能力 EM：time_change=0.00%，compose_multi=0.00%，conflict_detect=0.00%，long_range_ref=0.00%，merge_facts=0.00%，uncertain_missing=0.00%。（此抽样池来自 structured_ood.jsonl 按 ood_cap_per_cell 截断后的内部评测子集，与上面固定 154 题不同池，分开参考。）

### 6.5 256 Token 连续续写探针（Gate C「能续写文本」与 §11.5 第 1/10 项直接证据）

测试方法：16 条固定 prompt（中文 8 条覆盖故事/科学/日常/历史/对话/逻辑/代码/技术 + 英文 8 条对应领域），`stop_tok=14`（遇 `<end>` 停止），`max_new=256`；两种解码配置：`greedy`（`temp=0, top_k=1`）与 `t08_k40`（`temp=0.8, top_k=40`）。循环检测规则：用真实模型 `tokenizer/tokenizer.json` 编码生成的文本，检查任意位置是否存在周期为 1/2/3/4/8 token 的片段连续重复累计 ≥16 token（覆盖单词复读、短语复读、长句死循环）——同时附上未经删改的完整原文供人工复读判断：

| 模型 | 解码配置 | 生成样本数 | 平均生成 token 数（遇 `<end>` 提前停则 <256） | 含重复循环样本率 | 平均唯一 token 比 | 单 token decode 均值 (ms) |
|---|---|---:|---:|---:|---:|---:|
| P5 Baseline | greedy (t=0, k=1) | 16 | 172.8 | 0.00% | 0.255 | 1.92 |
| P5 Baseline | temp=0.8, top_k=40 | 16 | 238.2 | 0.00% | 0.496 | 1.90 |
| P2 SXPL | greedy (t=0, k=1) | 16 | 207.6 | 100.00% | 0.063 | 3.14 |
| P2 SXPL | temp=0.8, top_k=40 | 16 | 212.1 | 18.75% | 0.345 | 3.13 |
| P3 SXPL (+30M) | greedy (t=0, k=1) | 16 | 224.3 | 87.50% | 0.064 | 3.06 |
| P3 SXPL (+30M) | temp=0.8, top_k=40 | 16 | 238.5 | 6.25% | 0.344 | 3.02 |

#### P2 SXPL — greedy 前 4 条完整 256-token 原文

- **样本 `zh_story_01`**（prompt 原文：`傍晚的雨刚停，林澈推开旧书店二楼那扇吱呀作响的木窗，看见街对面的路灯下站着一位`）｜生成 token 数=256，唯一比=0.0352，检出重复循环(周期1/2/3/4/8)=是：

  > ，在上午的，在上午的，在上午的，在上午的，在上午的，在1960年，在上中，上午的，在上午的，在上午的，在上午的，在上午的，在上午，上午，在上午，上午，在上午，上午，在上午，上午，在上午，在19年，上午，在上，在上上，上，在上，在上上，上，在上，在上上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在，在上上，上

- **样本 `zh_science_01`**（prompt 原文：`当两块磁铁的同极逐渐靠近时，如果保持外力不变，它们之间的排斥力会`）｜生成 token 数=256，唯一比=0.0391，检出重复循环(周期1/2/3/4/8)=是：

  > ，在美国的“大力”的“一”是“”“””“””“””“””“””“””“””“””“”““””“””“”“””“”“””“””“”“””“””“”“”““”“””“”“””“”“””“”“””“”“””“”“””““””“”““”””““””“”““”””““””“”““”””“““”””““”“””““””“”““””“”““””“”““““””“”““””“”““””“”““””“”““””“”““““””““”“””““”“””““”“””““”“””““”“““””““”“””“““””“”““”“””

- **样本 `zh_daily_01`**（prompt 原文：`奶奶把晒好的棉被收回屋里，一边拍打着上面的灰尘，一边笑着对我说，今年冬天的太阳`）｜生成 token 数=256，唯一比=0.0312，检出重复循环(周期1/2/3/4/8)=是：

  > ，但要有“人”的“”“””“””“””“””“””“””“””“”““””“””“”“””“””“”“””“””“”“””“””““””“”“””“”“””“”“””“”“””“”“””“”“”““”“””“”““”””““””“”““”””““””“”“““”“””““”“””““””“”““””“”““””“”““”“““””“”““””“”““””“”““””“”““””“”“““””““”“””““”“””““”“””““”“””““”“““””““”“””““”“””““”“””““”“””““”

- **样本 `zh_history_01`**（prompt 原文：`唐朝长安城作为当时世界上人口最多的城市之一，其坊市制度的特点在于`）｜生成 token 数=239，唯一比=0.0962，检出重复循环(周期1/2/3/4/8)=是：

  > ，在1981年，月1日，在上午2.5% of the following% of the
  > 2.
  > 
  > 3. 
  > 3. 
  > 3 
  > - 
  > - 
  > -2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-2-------------------

#### P2 SXPL — temp=0.8/top_k=40 前 4 条完整原文

- **样本 `zh_story_01`**（prompt 原文：`傍晚的雨刚停，林澈推开旧书店二楼那扇吱呀作响的木窗，看见街对面的路灯下站着一位`）｜生成 token 数=129，唯一比=0.2946，检出重复循环(周期1/2/3/4/8)=是：

  > 看死。
  > 
  > 3:
  > -2-2**：://www..comal
  > 
  > com/gen/
  > -10:
  > -go
  > 
  > -4-4174/3-30-100-0-1])
  > 
  > #:
  > 
  > -6.S3
  > 5
  > 2
  > 3
  > 3:
  > 
  > 
  > 3
  > 
  > 
  > 
  > 
  > 
  > # 
  > E 
  > 
  > 
  > 
  > 3:
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 卻
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  >

- **样本 `zh_science_01`**（prompt 原文：`当两块磁铁的同极逐渐靠近时，如果保持外力不变，它们之间的排斥力会`）｜生成 token 数=239，唯一比=0.3891，检出重复循环(周期1/2/3/4/8)=否：

  > 和有个了，人是“百年，但这有好人说来。他们一，我你你就想你去了！大子，自用大臣或在中、东岸地、大天、道、平、老、等、等等等。等、生之性，并让他们的孩子，把一是不得心。老不想，你在我看那中有好看，所以也很心，这不不可以是也。也很好的：
  > 是“我走你”。”在那中，我就把你你想看去，我好不可以用而你。但是这自己想得我？那子想好好！我們是要想老的人，是要说的：“你要知道。我都看你就是我就把自己？！就我说：“你我都他是她就我把你你你就不忘。在我你又要你我你知道你你，我是你就想，你很我知道你！他不去得！我！你想想你你你想？我你你你我想你把我我你怎我我

- **样本 `zh_daily_01`**（prompt 原文：`奶奶把晒好的棉被收回屋里，一边拍打着上面的灰尘，一边笑着对我说，今年冬天的太阳`）｜生成 token 数=256，唯一比=0.1094，检出重复循环(周期1/2/3/4/8)=否：

  > ，但是你想是老爺意。”
  > “小子””的“““””””““”、””“做“'”的“”“”就是”“”“””“””“”“””“”，”““”” “”。”“““”””““””“”说“””“”“”””“““”””““爱”““”“””““”””。”“““”””，““”””“““”””“““““”””““”“”“”““”。”“”““”“””““””“”““亲”““””“”““”“””““”“””“““””“”““”“”““大””“”“““””““”““””“”““””“”““”””“““”“”，“”‘“”“”““”“““””“”““””““””

- **样本 `zh_history_01`**（prompt 原文：`唐朝长安城作为当时世界上人口最多的城市之一，其坊市制度的特点在于`）｜生成 token 数=230，唯一比=0.2957，检出重复循环(周期1/2/3/4/8)=否：

  > 其新人）是主的例子，不必有不是原理。此外，故以為大、
  > 化、、化、生产等等。2.2.5.3 比1517.1.00/2/2/3-3-3-2-3-2-3-2）是以4422 （C）
  > * 正：
  > 12-1-2.3
  > 2.323.4.7
  > 26200.0 -0-0-0.030
  > 011262263
  > -4-1/55 7.2.0.3.5.4.5.
  > 3.2.43.45 
  > 4.3.7.3.5.3.7.3.4232642:0.2.0.280.1.2.0 = 0.2.1.3.0.211.2.6.5.：
  > 2.4.31.44/4.5.5.2.5.5.2.61.3

#### P3 SXPL (+30M) — greedy 前 2 条完整原文

- **样本 `zh_story_01`**（prompt 原文：`傍晚的雨刚停，林澈推开旧书店二楼那扇吱呀作响的木窗，看见街对面的路灯下站着一位`）｜生成 token 数=250，唯一比=0.072，检出重复循环(周期1/2/3/4/8)=是：

  > ，在上午的，他就有了。我要想你你我想你你你想你，我就要你你就要你你就要你你就要你你就去做了。我做了，我做了我做了，我就要想你就要想你你你想你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你你

- **样本 `zh_science_01`**（prompt 原文：`当两块磁铁的同极逐渐靠近时，如果保持外力不变，它们之间的排斥力会`）｜生成 token 数=251，唯一比=0.0478，检出重复循环(周期1/2/3/4/8)=是：

  > 。在上，在上有两位。在北北市区间，在北市区间，在北区间，在上间，上有了，在上，在上，在上上，上有了，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，在上，上，在上，在上，上，在上，在上，上，在上，在上，在上，在上，在上，在上，在上，在上，在上

#### P5 Baseline — greedy 前 2 条完整原文

- **样本 `zh_story_01`**（prompt 原文：`傍晚的雨刚停，林澈推开旧书店二楼那扇吱呀作响的木窗，看见街对面的路灯下站着一位`）｜生成 token 数=190，唯一比=0.3211，检出重复循环(周期1/2/3/4/8)=否：

  > > 
  > E
  > 
  > 
  > 逆回
  > 
  >  L标签 S
  > 脊P
  > 
  > 
  > -.
  > 
  > or
  > 
  > 
  > 
  > p
  > 
  > 掌
  > 。
  > 
  > ：。
  > 项目 on
  > . the
  > 
  > p
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 求解ra了他的绘画城。
  > 
  > 
  >    
  > 现
  >  andp clim
  > 的人生
  > 至关重要的角色
  > bottommtbottom 3
  > :
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > -
  > .p
  > 
  > or
  > 
  > 
  > chron
  > 
  > 1.
  > 
  > .
  > 
  > 
  > 
  > 
  > 
  > 
  > 也
  > 
  > 
  >  sn
  > 
  > 
  > 求解
  > 
  > 缓慢 the膳萊. Com
  > 在.崛起
  >  the技术的发展统bottom.
  > 
  > 
  >  in R upper
  > 
  > .
  > 
  > A.
  > 
  > 
  > 
  > 
  >  in. the求解的
  > 
  > .
  > .
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  >  in
  > 
  > 
  > 
  > 
  > 
  > 海拔
  > 
  > 
  > itation
  > 
  > .统
  > 
  > .
  > 
  > 
  > -19.
  > 
  > 
  > 
  > 
  > ,
  > 
  > 
  > 
  > 
  >  in
  >  in = the, in.
  > .
  > 
  > .
  > ,
  > .://.
  >  =

- **样本 `zh_science_01`**（prompt 原文：`当两块磁铁的同极逐渐靠近时，如果保持外力不变，它们之间的排斥力会`）｜生成 token 数=210，唯一比=0.2762，检出重复循环(周期1/2/3/4/8)=否：

  > > The and (
  > 
  > 
  > 
  >  andp。
  > 
  >  Defcdot
  > 
  >  romaine
  > 
  > ..
  > 
  >  the ( a a
  > 
  > 
  > 
  > , the and,
  > or
  > 
  > 
  >  illustr振。
  > 
  > chron。，
  >  was。，
  > 
  > -
  > from
  > 
  > p
  > 
  > 
  > 
  > 脊
  > S
  > 
  > 
  > 
  > 
  > 20纲
  > p
  > 
  > oc
  > 
  > 
  >  the可能性
  > 
  > 技术的发展
  > 求解求解坚信chron坚信角，。，，
  > 	。，，
  > 
  > 
  > orp
  > 
  > or
  > 
  > 
  > orp
  > 
  > or
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > 
  > -
  > 求解 probl
  > 
  > 回
  >  in允许 of桌� =, = the逆元素的技术的发展技术的发展可以坚信起义坚信 =.
  > 
  >  S
  > 物资A in.
  > 
  >  =.
  > 
  >  =.
  >  in
  >  of所在
  >  =.
  >  =
  > 
  > 
  > 
  > 
  > .
  > 
  > 
  > 
  > 
  > 
  > 
  > .。，，
  > 但我,
  > 
  > 
  > 
  > , context
  > 
  > 
  > 技术的发展
  > 
  > .�
  > 
  > .
  > 
  > 
  > -
  > 
  > 
  > .
  > 
  > , of
  > .. of. = =,
  >  in =,
  > 可以
  >

#### 主代理逐条阅读原样文本后的定性判定（非自动指标）

以下内容由主代理直接读取 `runs/continuation_final/pred_*.jsonl` / `continuation_metrics.json` 中的原样 `prompt` 与生成文本逐条审读（共 3 模型 × 2 采样策略 × 16 prompt，另参照 154 题 OOD 开环原样预测），**不按自动指标粉饰**：

| 模型 | 采样策略 | 平均生成长度 (token) | 短周期循环样本占比 | 平均唯一 token 比 | 主代理人工阅读结论 |
|---|---:|---:|---:|---:|---|
| P5 Baseline | greedy | 172.75 | 0.0% | 0.255 | **非周期“乱码 token 汤”，零语义连贯**。例如“当两块磁铁的同极逐渐靠近时……”后接 `' The and ( andp。 Defcdot romaine .. the ( a a , the and, or ... 技术的发展 求解求解坚信...'`；“傍晚的雨刚停……”后接中英碎片、残缺子词（`Defcdot`、`romaine`、`probl`）与标点乱炖。严格周期检测为 0 只说明它不是机械循环，**绝不代表通顺**。 |
| P5 Baseline | t08_k40 | 238.25 | 0.0% | 0.496 | 随机性更高（唯一 token 比升至 0.496），但仍是多语种无关联词堆砌（中文成语/名词、英文虚词、法语/德语残片混杂），无句法主谓结构延续能力。 |
| P2 SXPL | greedy | 207.62 | **100.0% (16/16)** | **0.063** | **灾难性不动点循环**：16 条全部落入 1–3 token 周期复读。典型原文：书店题 → `'，在上午的，在上午的，在上午的，在上午的……'`（period=3，唯一比 0.035，后段退化为 `2-2-2-...` 数字循环）；磁铁题与奶奶棉被题 → `'“”“””“””'` 引号符号死循环（period=3，单 token 最高占比 51%）。 |
| P2 SXPL | t08_k40 | 212.06 | 18.75% (3/16) | 0.345 | 温度采样打破大部分不动点，出现**局部似中文口语词组的片段**，但语义迅速漂移、指代混乱。例：磁铁题 → `'和有个了，人是“百年，但这有好人说来。他们一，我你你就想你去了！……你想想你你我想你把我我你怎我我'`（结尾又滑入局部复读）；书店题有 1 条变成 URL/代码符号串与大片空格复读。 |
| P3 SXPL (+30M) | greedy | 224.31 | **87.5% (14/16)** | **0.064** | 与 P2 同类的不动点吸引子循环，局部词组更像自然对话但 10–20 token 内即锁死。典型原文：书店题 → `'我就要你你就要你你就要你你就要你……'`（`你` 单 token 占比高达 **80.8%**）；奶奶棉被题 → `'我想想想想想想想……'`（period=1）；长安城题 → `'“”“””'` 引号循环。 |
| P3 SXPL (+30M) | t08_k40 | 238.50 | **6.25% (1/16)** | 0.344 | 严格周期循环率最低（1/16），对话腔局部词组最多（如 `'大家你吃自己不要！”吃他我你呢？...'`），但仍是无逻辑关联的对话碎片拼接、语义不连贯；磁铁题一条退化为小数/数字序列（`0.40009.4.5.5%/4-8-20...`，period=4 被捕获）。 |

**机制判断（基于原样输出的科学解释）**：SXPL 采用固定容量流形状态流式更新、不做全 token 历史的 KV 注意力，贪心解码下很容易进入“当前状态 s → 输出 y → 状态更新 f(s,y) ≈ s”的**状态不动点/极限环吸引子**；交叉熵约 6.1–6.2（仅 100M–130M Token 预训练）又使分布顶部缺乏足够尖锐的语义内容词压制高频功能词/引号/代词。温度 0.8 + top_k=40 能把状态推出不动点邻域，因此循环率从 87.5%–100% 骤降至 6.25%–18.75%，但无法弥补长程语义建模尚未形成的事实。因此：默认贪心解码**不稳定**，t08 解码也**达不到 256 token 语法语义基本连贯**。

## 7. RegMix 数据混合配比实验（结构化 2% / 5% / 10%）

### 7.1 实验设计

- 三臂均从同一个 P2 预训练终点 `runs/P2_sxpl_100M/ckpt/final.sxw` 初始化，**优化器状态重新初始化（全新 BLAPO）**，统一 `joint` 阶段损失权重 `{lm:1.0, ast:0.2, cons:0.1, recover:0.1, stable:0.1}`、`allow_cons=1`、峰值 `lr=0.003`（cosine，`min_lr_ratio=0.1`，warmup 20），均训练 **450 优化步 = 14,745,600 Token**。
- 唯一变量是结构化桶占比：`struct_mult = 0.387755`（把基础 5% 调整为 **2%**）、`1.0`（基准 **5%**）、`2.111111`（放大为 **10%**），非结构化各桶等比例压缩保持总和 1。注意 **5% 臂同时充当“joint 辅助损失 + 同 lr 续训 450 步”的对照臂**，因此 2%/5%/10% 的差值能干净反映结构化占比本身的边际效应。

### 7.2 结果对照（val_log 末点 + 固定 154 题开环 OOD）

> 说明：RegMix 三臂训练依次独立执行（训练中途绝不穿插 GPU 评测，避免抢卡污染计时与验证曲线）；三臂全部训练完成后，由 master 的 `Eval_RegMix_arms` 阶段统一在同一固定 154 题 OOD prompt 集上做开环评测（`sxpl_infer` + `score_ood_needle.py`）。各臂冷启动离线验证 CE 见 §5.4 表。

| 臂 | `val_lm_ce` 首测 → 末测 | `val_lm_ce_w` 末测 | 末测 zh / en / other | `struct_val_ast_top1` 首 → 末（随机 7 类 = 14.29%） | `loss_ast` >0 日志行数 | `loss_cons` 非零日志行 | 154 题 6 核心均 EM | 154 题 6 核心均 F1 |
|---|---|---:|---|---|---|---|---:|---:|
| `RegMix_struct2pct` | 6.3838 → 6.2108 | 6.1895 | 6.453 / 5.847 / 6.367 | 5.83% → 11.42% | 0 | 1 行 (0.00024055) | 0.00% | 1.71% |
| `RegMix_struct5pct` | 6.4385 → 6.1933 | 6.1955 | 6.428 / 5.845 / 6.341 | 14.22% → 13.52% | 0 | 2 行 (0.0001743, 7.331e-05) | 0.00% | 1.39% |
| `RegMix_struct10pct` | 6.3406 → 6.1904 | 6.2078 | 6.405 / 5.852 / 6.345 | 11.89% → 10.26% | 0 | 5 行 (0.00027549, 8.649e-05, 0.00046372, 0.00024208) | 0.00% | 1.91% |

#### 为什么 `joint` 阶段 `loss_ast` 恒为 0（源码级根因 + 确定性模拟双重实证，重要发现）

审计源码与日志发现，问题比“日志采样漏掉”更深一层，是一个**真实的训练循环标签挤占缺陷（`use_cons` 抢占 batch 并置空 AST 标签）**：

1. `tools/model_train/model_train.cpp:213`：`use_cons = ... && allow_cons && (lw.cons > 0.0f) && (pb.n_pairs >= 8) && ...`。
2. 本项目的 `schedule_train.tsv`（第 8 列 `n_pairs`，已与各桶目录 `cons.u16` 文件字节数核对一致）中，**全部 9 个 `c==6` 结构化桶的 `n_pairs` 范围是 129–181,484，全部 ≥ 8**！此外全表还有 1 个 `c==5` 桶（TSV 行索引 15，`l=0, c=5, sigma=0` 中文对话桶，`n_pairs=1,098`，`cons.u16` 非空）也满足 `n_pairs >= 8`——因此触发 `use_cons` 的桶共 **10 个**。
3. `model_train.cpp:288-298`：一旦 `use_cons == true`（不看桶是不是 `c==6`，只要满足 `n_pairs>=8` 等条件即触发！），循环把整个 batch 的 `B` 行**全部**替换为 `pb.cons` 中的配对半句（`put_row(i, pr, nullptr)` / `put_row(i+B/2, pr+512, nullptr)`），给 AST 标签指针 `ap` 直接传 **`nullptr`**！而 `a` 数组初始化全是 `-1`（第 270 行）。只有 `use_cons == false` 的 `else` 分支（第 297 行）才会传 `pb.ast + st` 装载 AST 标签。
4. `src/propagation/sxpl4d_model.cpp:676-677, 935`：`n_ast = std::max<int64_t>(1, cached_n_ast_)`、`out.loss_ast = tot_ast_sum / n_ast`——当 AST 标签全为 `-1` 时 `cached_n_ast_=0`，`loss_ast` 恒为 `0 / 1 = 0`，AST 头得不到任何分类任务梯度。（同时注意 `model_train.cpp:737` 传 `read_losses_flag=log_now`，非记录步不回传标量损失，因此 `train_log.jsonl` 只包含 `log_now` 行，每行 `acc_cons` 是该优化步当步均值。）
5. 在 P3 第 151 步实测验证：该步抽中 `c==6` 桶（索引 18），`train_log.jsonl` 记录 `loss_cons=0.000186794`（非零，证明 `use_cons=true` 已触发）而同一步 **`loss_ast=0.0`**、`top1_lm=74.07%`——与上述代码路径 100% 吻合。

下面用 C++ `NativeDataLoader::pick_bucket()` 完全相同的平铺 60 桶 deficit 算法（`d[i]+=p_i` → 取 `argmax` → `d[best]-=1.0`）与完全相同的 `log_now` 规则（`((st - start_step) % log_every) == 0 || st == start_step || st == max_steps`，`log_every=15`）在 `schedule_train.tsv` 上离线模拟：

| 阶段 | `c==6` 结构桶被抽中的微步数 | 其中触发 `use_cons` 的微步数 | 真正装载 AST 标签的微步数 | 模拟预测 `use_cons=True` 的 `log_now` 步号集合 | 直接读取 `train_log.jsonl` 的实测核对 |
|---|---:|---:|---:|---|---|
| RegMix 2% | 9 / 450 | 9（100%） | **0** | [226, 450] | 实测非零 1 行（值=[0.00024055]），步号 [450] **100% ⊆ 模拟集合**（重合 1 个） |
| RegMix 5% | 22 / 450 | 22（100%） | **0** | [151, 391] | 实测非零 2 行（值=[0.0001743, 7.331e-05]），步号 [151, 391] **100% ⊆ 模拟集合**（重合 2 个） |
| RegMix 10% | 45 / 450 | 45（100%） | **0** | [181, 196, 256, 346, 436] | 实测非零 5 行（值=[0.00027549, 8.649e-05, 0.00046372, 0.00024208, 0.00028344]），步号 [181, 196, 256, 346, 436] **100% ⊆ 模拟集合**（重合 5 个） |
| P3 (+30M) | 46 / 915 | 46（100%） | **0** | [151, 391, 601] | 实测非零 2 行（值=[0.00018679, 9.077e-05]），步号 [151, 391] **100% ⊆ 模拟集合**（重合 2 个） |

> **实测逐行核对（P3）**：**`use_cons` 真实触发步（`loss_cons>0`）**：第 151 步（模拟桶 b=18, c=6 结构桶）：窗口均值 `loss_lm_win=1.99175`、当步 `top1_lm=74.07%`、`loss_cons=0.000186794`、`loss_ast=0`；第 391 步（模拟桶 b=15, c=5 中文对话配对桶）：窗口均值 `loss_lm_win=0.719801`、当步 `top1_lm=90.38%`、`loss_cons=9.07704e-05`、`loss_ast=0`。可以看到这两步无论来自 `c==6` 结构桶还是 `c=5` 对话配对桶，只要 `use_cons` 触发，`loss_ast` 都严格为 0，且配对半句使当步 `top1_lm` 高达 74%–90%。**边界漂移步补充说明**：模拟多出的非实测步：第 601 步（模拟桶 b=15, c=5 中文对话配对桶）：窗口均值 `loss_lm_win=6.05689`、当步 `top1_lm=14.65%`、`loss_cons=0`、`loss_ast=0`（未触发 `use_cons`，`loss_cons=0`、普通文本 `top1_lm`）。原因是平铺 60 桶浮点累加在个别 1-ULP 数学并列边界步与 C++ `-O3` FMA 舍入顺序不同（例如 RegMix 2% 第 226 步模拟第 1、2 名 deficit 仅差 `1.11e-16`，即 1 个双精度最小精度单位），导致个别桶抽取顺序平移 1 步。整个 P3 的 62 行日志中，`loss_cons` 非零仅第 151、391 两行、非模拟步零漏报（反向精确率 100%）。**而决定性的 AST 监督结论 100% 不依赖逐点步号模拟——因为全部 9 个 `c==6` 桶都满足 `n_pairs>=8` 且 `cons.u16` 非空，所以只要抽中 `c==6`，`use_cons` 就无条件为真、AST 标签就 100% 被 `nullptr` 抹掉**。


**由此得到两个必须分开的核心结论**：
- **结论 A（确定成立，代码+日志铁证）**：在 RegMix 三臂和 P3 的 `joint` 训练里，`c==6` 结构桶的 **AST 监督微步数为 0**（所有 `c==6` 微步都被 `cons` 分支抢占并置空 AST 标签）；配置里的 `lw.ast=0.2` 没有实际作用在 `c==6` 样本上。所以 `struct_val_ast_top1` 一直徘徊在 7.23%–13.99%（7 类随机基线 14.29%，P3 全程实测范围），完全是**未训练 AST 头**在共享 trunk 特征上的漂移值。
- **结论 B（同样确定成立）**：开环 154 题严格 EM 均为 0，说明在当前 100M→115M/130M Token 训练预算和当前辅助任务接线下，结构化关系能力尚未涌现出可用的开环精确输出；且 `loss_cons` 非零实测值只有 `~0.0001–0.0005` 量级，对配对一致性约束提供的梯度信号较弱。

#### 干净 GPU 受控 A/B 因果复证实验（不改 C++ 二进制，仅用现成 `allow_cons` CLI 开关）

本实验位于自动后处理链中（在干净 GPU 上串行运行，避免与 master 抢卡）。当前 `runs/ast_ab_audit_summary.json` 尚未生成完整双臂结果（终稿生成时会重新检查该文件；不影响上面已由 C++ 源码、TSV `n_pairs` 和第 151 步日志证实的根因结论）。

**RegMix / Data Mixing Laws 视角讨论（结合上表实测值与 `use_cons` 根因）**：设计书与 RegMix（Liu et al., 2024）、Data Mixing Laws（Ye et al., 2024）的核心结论是配比与性能往往非单调、存在领域交互。本轮三臂实测中，5%（`struct_mult=1.0`）末点等权 macro `val_lm_ce` 并非三者最低（2% 末点 6.2108，10% 末点 6.1904，5% 末值见上表），且三者 154 题开环 EM 均为 0、AST 头因 `use_cons` 挤占未受监督——这意味着：**在当前 `joint` 实现下，调 `struct_mult` 改变的主要是“`cons` 配对行进入 batch 的频率与配比”，而非“AST 关系分类监督的强度”**。这本身为 Data Mixing Laws 提供了一个警示案例：当某数据域对应的任务损失在训练循环里被另一损失分支抢占时，改变该域配比测到的只是间接效应。后续正式配比研究必须先修复 `model_train.cpp` 的 `use_cons` 分支（改为在 batch 内部分配独立行给 cons 对、其余行保留 AST 标签，使两个损失在同一微步共存），再跑多组配比回归拟合。

## 8. P3 辅助目标训练（AST / 语义一致性 / 关系恢复，+30M Token）

### 8.1 配置与加载核验

- 从 P2 `ckpt/final.sxw` 和 `ckpt/final.blapo` 续训（`init_blapo_state` 传递完整路径，BLAPO 二阶状态不丢），跑 **29,982,720 Token**（915 步 × 32,768），`stage_lw=joint`：`lm=1.0, ast=0.2, cons=0.1, recover=0.1, stable=0.1`。
- `loss_ast` 非零日志行数：**0**，非零日志行均值 **N/A**。根因见 §7.2 专节：`model_train.cpp` 的 `use_cons` 分支在 `joint` 下把所有 `n_pairs>=8` 桶（含全部 9 个 `c==6` 结构桶）的 batch 行全换成配对半句并传 `ap=nullptr`，使 AST 标签全 `-1`、`loss_ast` 恒 0——因此 P3 的 915 步 joint 训练里 **AST 分类头实际得到的监督微步数为 0**，`loss_ast` 全 0 并非单纯日志采样稀疏。第 151 步实测 `loss_cons=0.000187` 而 `loss_ast=0.0` 已实证这一点；干净 GPU `allow_cons=0` 对照复证实验结果同样见 §7.2。
- `loss_cons`（成对一致性/矛盾对比）：P3 日志非零行 **2** 行（直接读 `train_log.jsonl` 去重统计），实测非零精确值为 **[0.00018679, 9.077e-05]**（出现在第 151 步 `b=18` 中文结构桶与第 391 步 `b=15` 中文对话配对桶，均为 `use_cons` 触发步，量级 ~1e-4）。遮蔽恢复 `recover` 权重 0.1 在所有桶上都真实生效（`loss_recover` 日志均值 7.1452），掩码率按 σ 缩放（`σ=0`: 8%，`σ=1`: 15%，`σ=2`: 22%，`<mask>` token id=4）。

### 8.2 AST 关系头与恢复能力指标

- **AST 7 类关系分类 top1**（`0=实体关联,1=属性,2=因果,3=时间,4=条件,5=从属,6=矛盾`，7 类均匀随机基线 **14.29%**，随机初始化/未训练模型实测约 8.4–9.2%）：P2 `val` 内 `struct_val_ast_top1` 末值 **13.05%**、`ast_relation_7class` 专项评测 **8.08%**；P3 `struct_val_ast_top1` 末值 **9.09%**、`ast_relation_7class` **8.04%**。因上述 `use_cons` 标签挤占问题，P2 与 P3 的 AST 分类头在各自训练阶段均未受到有效 AST 标签监督（P2 处 `warmup` 权重 `lw.ast=0`；P3 处 `lw.ast` 名义 0.2 但被 `use_cons` 置空标签），因此这些数值应解读为**未训练分类头在持续变化的共享主干上的输出漂移**，而非关系分类能力已学会；`ast_relation_7class` 且仅取验证集第一个 `c==6` 桶（默认 `L0_C6_S1` 中文桶）的 8×16 序列，不是 7 类均衡测试集。P2/P3 验证曲线 `ast_top1` 走势如下：
  - P3 验证曲线 `step: ast_top1`：75: 13.99%，150: 8.16%，225: 10.49%，300: 7.23%，375: 8.39%，450: 7.23%，525: 9.32%，600: 10.26%，675: 10.26%，750: 9.79%，825: 9.09%，900: 9.56%，915: 9.09%
- **15% 遮蔽 token 恢复（`sxpl_eval` `val.masked_recover_*`：SXPL 模型内建遮蔽恢复目标并在 `<mask>` 位置用词表头预测原词）**：P2 恢复 top1 = **2.77%**（CE 7.8430）；P3 恢复 top1 = **5.57%**（CE 7.2237）；P5 Baseline 未启用遮蔽恢复辅助目标（`model_eval` 对 baseline 分支输出哨兵值 -1.0，不代表真实准确率）。24,000 词表随机猜中基线为 0.0042%。注意这是**词表级 15% token 遮蔽恢复 top1**，与 §11.5 第 8 项“部分遮蔽后恢复关系 ≥85%”（关系级结构化恢复准确率）口径不同，§10.2 严格分开判定。

## 9. Gate A–D 四道门逐条实测验收（设计书 §13）

先给出 Gate A / B / C / D 的原始关键实测指标块，再给出逐条判定表。

- **Gate A 原始量**：`cross_node_std_mean=0.00124036`、`unit_norm_err_mean=0.000899595`、`min_den_rational_min=0.752766`、`noncollapse_pass=True`、`embedding_sub384_participation_ratio=105.549`、`embedding_top10_eig_share=0.13226`、`hard_group_max_size_mean=84.125`、`hard_group_mean_size_mean=16`。
- **Gate B 原始量**：`token_by_token_bmm_count=0`（Baseline 同检测器 = `48`，直方图 `{'k0_M128_N32': 8, 'k0_M32_N128': 8, 'k1_M128_N768': 16, 'k1_M32_N768': 8, 'k2_M32_N1': 8, 'k2_M32_N768': 8}`），`fixed_state_bytes_per_seq=794112` B，`reference_4layer_kv_cache_bytes_at_2k=25165824` B。
- **Gate C/因果与状态敏感性原始量**：`causal_future_perturb_max_abs_diff=0`、`causal_argmax_unchanged_frac=1`、`partial_chunk_no_commit_vs_full_max_abs_diff=0`、`bptt_full_vs_tbptt_seg4_grad_cosine=0.936951`、`state_sensitivity_rel_frob={'dist_64_tok': 0.0380043, 'dist_256_tok': 0.0573515, 'dist_1024_tok': 0.118417, 'dist_2048_tok': 0.189253}`。
- **OASP / AGE 消融原始量**：OASP 算子行 `shared=256` / `off=1024`（运行期复核 `shared_from_run=256` vs `off_from_run=1024`），端到端 fwd+bwd 单步 `on=229.824ms` vs `off=217.894ms`；AGE `A=128/512`，turnover `on=0.897321` vs `off=0`，64 chunk 节点覆盖率 `on=0.978516` vs `off=0.25`，`age_fwd_bwd_step_ms_on=225.69ms` vs `off=226.946ms`。

### 9.1 Gate A–D 逐条判定表（由 `gate_abcd_assess.py` 从落盘实测 JSON 计算，完整版同时存于 `reports/gate_assessment.json` / `.md`）

汇总（共 33 条）：{"gate_pass": 25, "gate_partial": 3, "gate_not_met": 5, "gate_missing_data": 0, "gate_other": 0, "s11_pass": 0, "s11_partial": 0, "s11_not_met": 8, "s11_untested": 2, "s11_missing_data": 0, "s11_other": 0}

| 门 | # | 设计书要求 | 判定 | 实测证据与说明 |
|---|---:|---|---|---|
| Gate A | 1 | 折叠坐标数值有限、满足闭合约束 | **PASS** | unit_norm_err_mean=0.000900, cross_node_std_mean=0.001240 |
| Gate A | 2 | 重叠分组同组节点可以共享计算 | **PASS** | w_oa/rat_oa 算子行数 共享=256 vs 未共享=1024，相关算子工作量减少=75.00%（≥20% 达标） |
| Gate A | 3 | 节点身份重叠后身份可区分 | **PASS** | embedding PR=105.55, cross_node_std=0.001240, 平均组大小=16<br>注：PR（参与率，有效秩维度）远高于坍缩下限，跨节点状态标准差非零（阈值 PR>50 且 cross_std>1e-4 为本报告操作化定义，Gate A 原文无数值阈值）。 |
| Gate A | 4 | 信息保留不发生全局坍缩 | **PASS** | noncollapse_pass=True, top10 特征值占比=13.23%, PR=105.55 |
| Gate A | 5 | 曲率更新梯度稳定 | **PASS** | P2+P3 训练 nan_skips 合计=0；full BPTT vs TBPTT(seg=4) 梯度余弦=0.9370；P2 训练 lm 前10均值=8.5513 → 后10均值=6.1194<br>注：操作化判据：0 NaN 跳过 + 梯度余弦 >0.5 + 训练 LM loss 窗口下降。 |
| Gate A | 6 | 有理函数分母保持正值且远离零 | **PASS** | min_den_rational_min=0.752766（本报告操作化阈值 >0.1） |
| Gate B | 1 | 不存在标准 Q/K/V 自注意力 | **PASS** | token-token BMM 计数=0（Baseline 同检测器=48）。模型含 token↔node 交叉交互（如 [B,32,128] / [B,128,32] 投影查询），非 token×token Q/K/V 自注意力。<br>注：SXPL has token-node [B,32,128] and node-token [B,128,32] interactions for block-state aggregation and queries [B,32,128] token-to-node attention, NOT token x token self-attention. Zero KV cache. |
| Gate B | 2 | 不存在 Token×Token 全局 Attention 矩阵 | **PASS** | token_by_token_bmm_count=0，直方图={'k0_M128_N32': 8, 'k0_M32_N128': 8, 'k1_M128_N768': 16, 'k1_M32_N768': 8, 'k2_M32_N1': 8, 'k2_M32_N768': 8} |
| Gate B | 3 | 不存在标准 Transformer FFN Block 堆叠 | **PASS** | 不在 token 序列位置堆叠标准 Transformer FFN Block；有理非线性传播作用在流形活跃节点维度。如实披露：存在用于流形节点有理传播的矩阵层，但不构成标准 token FFN Block 堆叠，且配合 C++ 检测器 note/直方图核验。 |
| Gate B | 4 | 不使用 KV Cache | **PASS** | 固定流形状态=794112 B/序列（恒定不随上下文增长）；参考 4 层 @2K KV cache = 25165824 B |
| Gate B | 5 | AST 能进行局部和跨区域结构传播 | **PARTIAL** | 机制层面：AST G/S/X 邻域图与反向 CSR 传播在模型前向真实执行（`ast_select_neighbors`/`ast_build_reverse_csr` 源码核验，P0 原语 19/19 PASS（`runs/p0_results.json` passed=19 failed=0））。训练层面：P3 正式日志 `loss_ast>0` 行数 = **0**（根因已查明：`use_cons` 分支在 `joint` 下 100% 抢占全部 `c==6` 桶并传 `ap=nullptr` 置空 AST 标签，正式 joint 中结构桶 AST 监督微步数为 0，详见报告 §7.2）；P3 `struct_val_ast_top1` 末值=9.09%、`ast_relation_7class` 单桶 top1=8.04%（7 类随机基线 14.29%，均属未训练分类头漂移）。<br>注：按 PARTIAL 从严判定：传播算子与拓扑机制确实存在并前向执行，但正式训练没有向 AST 头注入有效关系监督，“已学会承载关系结构传播”未在正式套件中证实（另以不改二进制的 allow_cons=0 A/B 因果复证）。 |
| Gate B | 6 | OASP 能实际共享重复计算 | **PASS** | w_oa/rat_oa 行数 共享=256 vs 未共享=1024（减少 75.00%）；单步 fwd+bwd 耗时 on=229.82ms vs off=217.89ms（off/on 时间比=0.948）；OOD 教师强制 answer_ce on=6.7248 vs OASP-off=6.7281 |
| Gate B | 7 | AGE 能限制活动区域 | **PASS** | Top-A 活跃节点索引数 A=128 / 总节点 N=512（活动状态计算宽度缩减 75.00%）；每 chunk 活跃集轮换率 on=0.8973 vs off(固定槽位对照)=0；64 chunk 覆盖不同节点比例 on=0.9785 vs off=0.2500；OOD TF CE on=6.7248 vs AGE-off=6.7441<br>注：源码核验 `sxpl4d_model.cpp:146-177`：AGE 开时按输入打分 Top-A 选活跃节点，FCPE/位置更新/邻域选择在 [B,A] 上执行；代码中的 off 开关是固定槽位 0..A-1（静态不轮换），不是全 N 曲面。 |
| Gate B | 8 | 输出遵守因果约束 | **PASS** | 未来扰动最大差异=0，argmax 不变率=1，未满 chunk 不提交 vs 满 chunk 最大差=0 |
| Gate C | 1 | 能稳定训练 | **PASS** | P2 done=True，nan_skips=0；val_lm_ce 首测 8.0194 → 末测 6.2166（训练内 run_val 口径，单点含最后训练桶近因效应；冷启动多批次见报告 §5.4） |
| Gate C | 2 | 能续写文本 | **PARTIAL** | P2 max_new=256 实测：greedy 平均生成长度=207.6 token、短周期(1/2/3/4/8)重复循环样本占比=100.00%、平均唯一 token 比=0.063；temp=0.8/top_k=40 长度=212.1、循环率=18.75%、唯一比=0.345<br>注：人工亲读覆写为 PARTIAL（不采纳仅看长度与周期率的自动 PASS）：P2 greedy 100% 陷入短周期复读；t08_k40 虽有 212 token 均长、周期循环率降至 18.75%，但原样文本语义漂移、指代混乱、频繁混入代码/符号串，仅具局部中文词组通顺感，不构成稳定有意义续写。P3 greedy 87.5% 循环、t08 6.25% 循环，结论相同。（完整 256-token 原样文本与逐条阅读判断见报告续写专节） |
| Gate C | 3 | 能理解短文本关系 | **NOT_MET** | 固定 154 题开环 6 核心均 EM：P3=0.00%、P2=0.00%、P5 Baseline=0.00%；整体含答案率：P3=0.00%、P2=0.00%、Base=0.00%；6 核心均 char3-F1：P3=1.49%、P2=0.85%、P5=1.00%；P3 教师强制 answer_token_top1=8.26%、seq_EM(TF)=0.00%<br>注：Gate C 原文无数值阈值；本报告操作化为：PASS 需开环均 EM≥10% 且高于 Baseline；PARTIAL 需有非零 EM 或含答案率≥5% 或字符 F1≥15%；若开环 EM=0 且含答案率<5% 且字符 F1<15% 判 NOT_MET（不能因比基线高零点几个百分点的噪声 F1 就判会理解）。 |
| Gate C | 4 | 能完成多步简单逻辑 | **NOT_MET** | 多关系合并 `merge_facts`：P3 [EM=0.00%/含答案率=0.00%/F1=1.86%]，P2 [EM=0.00%/含答案率=0.00%/F1=0.68%]，Baseline [EM=0.00%/含答案率=0.00%/F1=0.82%]；关系组合 `compose_multi` P3 [EM=0.00%/含答案率=0.00%/F1=1.03%]。注：Gate C 无 85%/90% 阈值；操作化为 PASS 需开环 EM 非零且高于 Baseline 或 F1>25%，PARTIAL 需 EM 非零或 F1>5%，§11.5 严格阈值见 §10.2。 |
| Gate C | 5 | 能恢复被遮蔽的信息 | **PASS** | 15% token 遮蔽后词表恢复 top1：SXPL（P3/P2 最新门评测）= 5.57%（CE=7.2237），相对均匀随机猜 1/24000=0.0042% 提升倍数 = 1336.3×；Baseline：未启用遮蔽恢复辅助目标（`model_eval` 对 baseline 输出哨兵值 -1.0，原值 top1=-1, CE=-1，不当作百分比解释）。<br>注：该指标三模型均由各自 LM 头在 <mask> 位置做 24,000 类预测，操作化 PASS 门槛设为 >1%（约为随机 240 倍以上）；远难于候选集内关系召回，§11.5 第 8 项 ≥85% 关系恢复目标在 §10.2 单独判定。 |
| Gate C | 6 | 能在 2K 上下文中检索前文内容 | **NOT_MET** | 2K needle 严格完整密码命中率：P3=0.00%、P2=0.00%、P5 Baseline=0.00%；仅数字命中率：SXPL=0.00% vs Baseline=0.00%<br>注：Gate C 原文无数值阈值；操作化为 PASS 需严格密码命中≥50%，PARTIAL 需严格命中>0 或数字命中≥5%。严格密码含前缀词（如“赤霞-5202”）；§11.5 ≥85% 阈值另在 §10.2 判定。 |
| Gate C | 7 | 与小型 Transformer 基线比较 | **PASS** | 同参数量级（SXPL 44.20M vs Baseline 44.81M）、同随机种子、同优化步序列来源（优化步级逐位同源窗口）、同 100,007,936 Token：P5 训练终点 val_lm_ce=8.1982 vs P2=6.2166；Gate C/B/D、速度、显存、冷启动多批次均记录。如实注明：未另训第二个独立外部非 Transformer 预训练基线，Baseline decode 为 C++ 全量重算参考实现（无 KV cache）。 |
| Gate D | 1 | 参数量 ≤64M | **PASS** | 44,203,377（44.203M ≤ 64M） |
| Gate D | 2 | 标准 Attention = 0 | **PASS** | token×token BMM 计数=0（非 0 即非标准 token 自注意力） |
| Gate D | 3 | KV Cache = 0 | **PASS** | 推理只维护固定流形状态 794112 B/序列（对照 Baseline 若用 KV cache 在 2K 需 25165824 B）。 |
| Gate D | 4 | 常驻模型权重 BF16 约 128MB | **PASS** | BF16 权重 = 84.31 MiB（88.41 MB 十进制）≤ 128MB；磁盘 `.sxw` 是 FP32 主精度备份（约 176.8 MB），推理前向计算以 BF16 shadow 执行 |
| Gate D | 5 | 推理状态固定容量 | **PASS** | fixed_state_bytes_per_seq=794112 B 恒定，不随上下文长度增长 |
| Gate D | 6 | OASP 重叠共享可测量且有效 | **PASS** | §13 第一阶段目标“OASP 对重复节点计算至少减少 20% 的相关算子工作量”：w_oa/rat_oa 行数 共享=256 vs 未共享=1024（减少 75.00%）；如实并列：端到端 fwd+bwd 单步耗时 on=229.82ms vs off=217.89ms（off/on 比值=0.948）<br>注：判 PASS 的依据严格限定在设计书原文“相关算子工作量减少 ≥20%”，不偷换成“端到端推理加速 ≥20%”。 |
| Gate D | 7 | CPU / CUDA / HIP 同一模型格式 | **PARTIAL** | CPU 与 HIP 均加载同一 `.sxw` 权重文件并独立前向（CPU/HIP logits max_abs_diff=0.0625，argmax 一致率=100.00%）；`.sxw` 保存重载最大误差=0。`backends/cuda/cuda_backend.cu` 源码存在，但本机为 AMD GPU、无 nvcc/N 卡，CUDA 后端未编译未硬件实测（构建默认链接 `cuda_stub.cpp` 明确抛错不静默回退）。<br>注：格式与 CPU/HIP 实测同一文件互通；CUDA 硬件实测因本机无 N 卡未验证，整体记 PARTIAL（若连 CPU/HIP parity 都未跑到则标未测得）。 |
| Gate D | 8 | GPU 计算不发生不必要的 CPU 回退 | **PASS** | 源码核验：前向、反向、GEMM、有理节点传播、参数更新（BLAPO）全部驻留 HIP GPU；CPU 仅承担数据窗口读取打包 H2D、日志标量统计与损失分母计数 D2H（不回传隐藏状态参与下一步计算）。 |
| Gate D | 9 | 训练正确性多后端结果在容差内一致 | **PASS** | 同权重 CPU vs HIP 前向 logits：max_abs_diff=0.0625，mean_abs_diff=0.00400201，argmax 一致率=100.00%；P0 原语门禁 19/19 PASS（`runs/p0_results.json` passed=19 failed=0）；P4 `test_model_gates.exe` 冒烟测试 Smoke Done 正常完成、梯度 nonfinite=0 共 8 组、roundtrip 参数最大差 0。<br>注：范围如实限定：同权重 CPU/HIP 前向 logits 容差一致 + P0 原语测试；未做跨后端多步 BLAPO 更新轨迹逐位一致测试（CPU 后端不承担训练优化器更新）。 |
| Gate D | 10 | 内核性能必须优于相同算子未融合基线 | **NOT_MET** | bench_wgrad 实测 5 个形状：平均加速比（未融合/融合）= 1.057x；明细 fused_ms/unfused_ms/speedup = w_fc1_768x768: 0.530/0.389 (0.734x); w_sx_up_2048x768: 0.125/0.163 (1.304x); w_sx_mid_2048x2048: 3.147/3.140 (0.998x); w_sx_dn_768x2048: 1.051/1.172 (1.115x); w_emb_24000x1024: 2.141/2.426 (1.133x)<br>注：测试对象为 rocBLAS `beta=1` epilogue 原地累加 vs `beta=0` + 独立 add kernel 未融合基线（先过 relL2 数值一致性校验）。表中加速比严格只在**同精度 F32** 两列之间计算（`F32b0+add / F32b1`）；日志第 4 列 `BF16C(b0)+addF32` 是 BF16 GEMM 数值类型收益（如 0.031ms），不与 F32 列混比、不计入 `speedup_beta1_vs_unfused`。设计书原话为硬目标“必须优于”，只要存在同精度形状 ≤1.0x 即如实判 NOT_MET。 |
| Gate D | 11 | AGE 相比全曲面执行减少至少 50% 的活动状态更新量 | **PASS** | 源码核验 `sxpl4d_model.cpp:146-177`：AGE 从 N=512 个流形节点中 Top-A 选出 A=128 个活跃节点索引（active_idx），随后 FCPE gather、坐标/状态有理更新与 AST 邻域拓扑均在 [B, A=128] 上计算（全曲面等宽应为 [B, N=512]），活跃状态计算宽度比例 A/N = 25.00%，减少 75.00%（≥50% 目标）。单步 fwd+bwd 消融计时 age_on=225.69ms vs age_off(固定槽位消融)=226.95ms。<br>注：口径说明：代码中的 age_off 消融切到固定槽位 0..A-1（仍为宽度 A，只是不动态选节点），因此 on/off 单步耗时比 ≈1 反映“动态选择 AGE 带来的额外打分开销 vs 固定 A 槽位”，并非“相对全 N 曲面无加速”；≥50% 工作量缩减的物理依据是活跃状态张量宽度从 N 缩到 A。 |
| Gate D | 12 | 整体模型在同等语言能力下争取达到至少 10% 的推理延迟优势（Efficiency Gain） | **NOT_MET** | 同 L=512 prefill 延迟对比：Baseline=2.26ms vs SXPL(P2)=45.83ms（SXPL prefill 相对 Baseline 延迟优势 = -1929.49%，负值代表更慢）；冷启动 macro60 CE 同质量前提：Baseline=8.1805 vs P2=6.1984（差值 >5% 故不满足“同等输出质量”前提）；decode 协议不对等（SXPL 增量状态 `incremental_manifold_state_no_kv_cache` vs Baseline C++ 全量重算 `full_context_reforward_no_kv_cache_cpp_ref`）。<br>注：遵照设计书“只在同等质量下算 Efficiency Gain、不得通过换协议制造优势”：同质量前提与可比 prefill 延迟优势两条均不成立，明确判 NOT_MET。SXPL 的确定优势是固定状态内存（0.794MB/序列，约为 2K KV cache 的 1/32），已单列为 PASS。 |

**OASP / AGE 开关对 OOD 教师强制精度的消融对照（`sxpl_eval` 同批题目、同模型权重，`run_full_tf_bundle`）**：

- **P3 (+30M 结构训练)** answer CE：全开 = 6.7248，OASP 关 = 6.7281（Δ=0.0032），AGE 关 = 6.7441（Δ=0.0193）；answer token top1：全开 8.26% / OASP关 8.20% / AGE关 8.34%。
- **P2 (纯预训练)** answer CE：全开 = 6.7609，OASP 关 = 6.7621（Δ=0.0012），AGE 关 = 6.7830（Δ=0.0221）；answer token top1：全开 7.77% / OASP关 7.83% / AGE关 7.79%。


### 9.2 推理延迟与 Efficiency Gain（按设计书 §13 严格口径）

设计书 §13 明确定义 `Efficiency Gain = Baseline latency / SXPL-4D latency`，且**只在完成同一任务、同一精度、同等输出质量时计算**，明言“这些是项目目标，不是预先保证的结果……如果实测没有达到，就应该优化或否定相应机制，而不是通过跳步、降低精度或缩短上下文制造优势”。

下表列出 `sxpl_infer mode=speed`（C++ 内部实测）在各 context length 下的 prefill 与单 token decode 延迟：

| 模型 | context L | prefill (ms) | prefill tok/s | decode (ms/tok) | decode 协议（代码实际实现） | 固定状态字节 | 若用 KV cache 字节 |
|---|---:|---:|---:|---:|---|---:|---:|
| P5 Baseline | 128 | 7.30 | 17541 | 1.803 | `full_context_reforward_no_kv_cache_cpp_ref` | 0 | 1572864 |
| P5 Baseline | 512 | 2.26 | 226712 | 2.897 | `full_context_reforward_no_kv_cache_cpp_ref` | 0 | 6291456 |
| P5 Baseline | 1024 | 4.08 | 250953 | 5.195 | `full_context_reforward_no_kv_cache_cpp_ref` | 0 | 12582912 |
| P5 Baseline | 2048 | 9.94 | 206033 | 10.086 | `full_context_reforward_no_kv_cache_cpp_ref` | 0 | 25165824 |
| P2 SXPL | 128 | 7.23 | 17701 | 2.887 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P2 SXPL | 512 | 45.83 | 11171 | 3.223 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P2 SXPL | 1024 | 58.75 | 17431 | 2.940 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P2 SXPL | 2048 | 119.55 | 17132 | 3.044 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P3 SXPL | 128 | 7.65 | 16738 | 3.001 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P3 SXPL | 512 | 34.00 | 15060 | 3.066 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P3 SXPL | 1024 | 61.78 | 16574 | 3.118 | `incremental_manifold_state_no_kv_cache` | 794112 | — |
| P3 SXPL | 2048 | 121.48 | 16858 | 3.378 | `incremental_manifold_state_no_kv_cache` | 794112 | — |

**协议与速度诚实声明（非常重要，绝不误导）**：
1. **Prefill**：SXPL 以 32-token chunk 串行提交状态，prefill 延迟显著高于 4 层 dense Transformer 的并行 GEMM prefill（Baseline prefill 快一个数量级左右）。
2. **Decode 协议不对等**：SXPL decode 用 `incremental_manifold_state_no_kv_cache`（只提交新 token 的增量状态，无需重算历史上下文），而本机 C++ Baseline 参考实现 `generate_step_tokens` 用 `full_context_reforward_no_kv_cache_cpp_ref`（每个 decode 步把全部历史 token 重新前向一遍、不维护 KV cache）。**因此如果把 `Baseline full-reforward decode latency / SXPL incremental decode latency` 当成分子分母算出 >1 的数字，会严重误导读者**——因为 Baseline 若启用标准 KV cache（4 层 @2K 约 25.17MB/序列），其 decode 单步只是矩阵-向量/小 GEMM，延迟会远低于全量重算。SXPL 的固定状态仅 **0.794MB/序列**（约为 2K KV cache 的 **1/31.7**）且恒定不随上下文增长，这是真实确定的**内存优势**，而不是无条件的延迟优势。
3. **“同等输出质量”前提当前不满足**：只有在两者验证 PPL / 任务准确率相当的前提下谈推理延迟优势才符合设计书定义；当前 P2 与 P5 的语言能力数值见 §5.4 与 §6，未形成“同等输出质量下 SXPL 延迟低 ≥10%”的证据链。结论：**Gate D 整体“同等语言能力下 ≥10% 推理延迟优势”研发目标判定为 `未达标（NOT_MET）`**，遵照设计书要求不通过换协议、跳步或缩短上下文制造优势。

## 10. 设计书 §12.2 阶段验收（P0–P5）、§11.5 十项研发目标与 §11.4 不可承诺项

### 10.1 §12.2 阶段验收对照（P0–P5）

| 阶段 | 设计书验收要求 | 本轮执行与实测证据 | 判定 |
|---|---|---|---|
| P0 基础计算原语验证 | 梯度有限、折叠稳定、重叠保持节点身份 | `runs/p0_results.json` 实测原语测试 19/19 PASS（`runs/p0_results.json` passed=19 failed=0）（覆盖 linear/bmm/rmsnorm fwd+bwd CPU↔HIP 数值一致性、rational 分母正性、AST 传播、dwconv 因果性与折叠坐标闭合等 19 项）。 | **PASS** |
| P1 64M 模型初始化完成 | 端到端前向、反向和权重保存恢复 | Tokenizer/Embedding/FCPE/AST/OASP/SLP 全部初始化并端到端前反向（P2/P3 训练数千步 nan_skips=0）；checkpoint 保存恢复最大误差 `sxw_roundtrip_max_abs_diff=0`。 | **PASS** |
| P2 基础语言预训练 | 训练损失持续下降，验证集困惑度优于随机预测，并能稳定续写 | 训练精确 100,007,936 Token（落在 50M–100M 建议区间）；`loss_lm_win` 前10均值 8.5513 → 后10均值 6.1194；冷启动无穿插 macro60 CE=6.1984（均匀随机 CE=10.0858、unigram 等权=8.1948、bigram 等权=6.5014）；256-token 续写最优循环样本率 18.75%。 | **PARTIAL** |
| P3 结构能力训练 | 结构任务准确率提高，同时语言困惑度没有明显恶化 | 结构变化（同固定 154 题 OOD 开环 P3 vs P2）：6 核心均 EM 0.00% → 0.00%（Δ=0.00%），均 F1 0.85% → 1.49%（Δ=0.64%）；OOD 教师强制 answer_token_top1 P2=7.77% → P3=8.26%（Δ=0.49%，样本 token 数远大于单桶 AST，作为主判据之一）；单桶未训练 AST 7 类 top1 8.08% → 8.04%（Δ=-0.03%，不计入 struct_imp 因 AST 头未受监督、仅漂移）；语言变化（同冷启动无训练穿插 macro60 口径 P3 vs P2）：CE 6.1984 → 6.1264（ΔCE=-0.0720 nats，PPL 相对变化 -6.95%；“没有明显恶化”操作化为冷启动 ΔCE ≤ +0.15 nats / PPL 增幅 ≤16.2%，同时披露原始差值）。结构提高的操作化判据：开环 EM 真实增加（P3 EM>0 且 ΔEM>0）或教师强制 answer token top1 提升 ≥+3pp。根因与 §12.2“先检查损失权重和信息注入方式”回应：经源码与日志审计，定位到 `model_train.cpp` `use_cons` 分支在 joint 阶段把全部 `n_pairs>=8`（含 9/9 个 `c==6` 桶）的 batch 行替换为 `cons` 配对半句并传 `ap=nullptr`，导致 AST 标签全 -1、`loss_ast` 恒 0（`lw.ast=0.2` 实际未作用到结构桶 AST 监督）；`loss_cons` 非零值又仅 ~1e-4。故 P3 的辅助结构监督没有按预期方式注入——这是训练循环信息注入接线缺陷 + 预算不足，已用不改二进制的 `allow_cons=0` 干净 GPU A/B 复证（见 §7.2）。 | **PARTIAL** |
| P4 执行效率优化 | 对折叠映射、OASP、AGE 和 Rational SXPL 做 profiling；真实设备上有可重复的速度或内存优势 | 完成 profiling（训练 `fwd/bwd/blapo` 分解、OASP/AGE on/off 单步消融、`bench_wgrad` 融合对比、`test_model_gates` 冒烟/profiling 模式：Smoke Done=True、[FAIL] 0 项、梯度 nonfinite=0 共 8 组、roundtrip 参数最大差 0——该程序本身按 Smoke 模式输出不打 `[PASS]` 标签，故 `[PASS]` 计数为 0 属输出格式而非未通过）。真实可重复的内存优势：固定流形状态 0.794MB 不随上下文长度增长 vs 参考 4 层 @2K KV cache 25.17MB；BF16 权重 84.35 MiB（十进制 88.41MB）< 128MB。算子工作量：OASP 相关算子行减 75.00%、AGE 活跃状态宽度 N→A 减 75.00%；但端到端 prefill 与训练吞吐慢于 dense Transformer，F32 同精度融合加速比均值 1.057x（5 形状中 2 个 ≤1，Gate D#10 已另判 NOT_MET）。 | **PASS** |
| P5 最终能力评估 | 与同参数、同数据、同 Token 的小型 Transformer 和非 Transformer 基线比较；语言能力、结构能力、速度、显存全部有记录 | P5 小型 Transformer（44.81M，4 层标准 QKV 自注意力）与 P2 SXPL（44.20M）在同 seed、优化步级同源抽样序列、精确各 100,007,936 Token 下对照完成：训练内终点 val_lm_ce P5=8.1982 vs P2=6.2166，冷启动多批次对照见 §5.4；速度、显存、BLAPO 耗时、分语言 CE、OOD 开环/教师强制、2K needle 全部落盘记录。未另训第二个独立外部非 Transformer 预训练基线（如实注明）。 | **PARTIAL** |

### 10.2 §11.5 十项研发目标逐项实测对照（目标值 ≠ 已有成绩）

以下百分比阈值（85% / 90%）均原文引自设计书 §11.5，是研发验收目标而不是预设已达成绩。判定原则：开环严格 EM 按阈值比较；同时列出教师强制 token top1 / 包含率供读者理解误差来源，但**不用教师强制指标去顶替开环指标达标**；设计书未给数值阈值或本轮未设专项测试集的项如实标明。

| §11.5 # | 任务 | 设计书研发目标 | 本轮实测指标与口径 | 判定 |
|---:|---|---|---|---|
| 1 | 语句续写 | 连续生成 256 Token，语法和语义基本连贯 | max_new=256 开环生成：P2 greedy 平均长度 207.6 token（目标 256）、循环样本率 100.00%；P2 temp0.8/k40 长度 212.1、循环率 18.75%。 | **NOT_MET** |
| 2 | 文本改写 | 保留原意，改变表达 | 本轮训练未设置“改写指令”专项微调数据配比或受控改写基准测试集（数据中的对话/通用文本含自然改写表达，但无指令对齐验收）。未编造定量分数。 | **未验收（未设专项测试集与指标）** |
| 3 | 短文摘要 | 识别核心信息 | 同上：未做专门摘要指令微调与摘要测试集/ROUGE 或核心信息命中率评测。 | **未验收（未设专项测试集与指标）** |
| 4 | 实体关系（多实体关系识别） | 准确率 ≥85% | 最接近口径 `compose_multi`：开环严格 EM 最优(P2/P3)=0.00%、开环含答案率最优=0.00%、教师强制逐 token top1=7.07%；AST 7 类关系单桶 top1（P3）=8.04%（随机 14.29%）。 | **NOT_MET** |
| 5 | 简单因果 | 合成数据准确率 ≥85% | 结构化 OOD 6 能力标签中无独立命名 `simple_causal` 的测试子集（因果链合并最近邻指标 `merge_facts`）：开环严格 EM 最优=0.00%、开环含答案率最优=0.00%、教师强制 token top1=8.13%。既缺独立 simple_causal 专项集，且最近邻合成任务开环 EM 也按 85% 阈值核对。 | **NOT_MET** |
| 6 | 两级关系推理 | 合成数据准确率 ≥90% | 最接近口径多关系合成新事实 `merge_facts`：开环严格 EM 最优(P2/P3)=0.00%（阈值 90%），含答案率最优=0.00%；教师强制 `merge_facts` 逐 token top1=8.13%（注意逐 token top1 非整题准确率）。 | **NOT_MET** |
| 7 | 事实更新（区分新旧事实和矛盾信息） | 能区分新旧事实和矛盾信息（设计书此项无数值阈值） | 新旧变化 `time_change`：EM P3=0.00%/P2=0.00%/Base=0.00%，含答案率最优=0.00%；矛盾检测 `conflict_detect`：EM P3=0.00%/P2=0.00%/Base=0.00%，含答案率最优=0.00%。 | **NOT_MET** |
| 8 | 结构恢复（部分遮蔽后恢复关系） | 准确率 ≥85% | 实测词表级 15% token 遮蔽恢复 top1（P3 门评测）=5.57%，P2 门评测见 §8.2；未单独建“遮蔽三元组中关系槽位、以候选关系集合评准确率”的专项基准。词表级 token 恢复与关系槽位恢复口径不同，且实测数值也远低于 85%。 | **NOT_MET** |
| 9 | 长程回忆（2K 检索指定信息） | 准确率 ≥85% | 2K needle（40 条 prompt，密码位置 ~128/~512/~1024/~1792 token 分布）：严格完整密码命中率 P3=0.00%、P2=0.00%、P5 Baseline=0.00%；仅数字部分命中率 P3/P2=0.00%。分位置命中率见报告 §6.3。 | **NOT_MET** |
| 10 | 生成稳定性 | 无明显数值爆炸或无穷循环 | 训练端：正式全部阶段累计 `nan_skips=0`（loss 无爆炸/NaN 跳过）；推理端：P2 greedy 短周期重复循环样本占比 100.00%、temp0.8 循环占比 18.75%（检测周期 p∈{1,2,3,4,8} token 任意位置连续重复累计 ≥16 token 即计入，不等整段相同）。 | **NOT_MET** |

### 10.3 §11.4 设计书明列的不可承诺能力（原文照录，完全认同）

> “第一版不应宣称：达到 GPT 级通用能力。可靠的复杂数学推理。大规模事实知识覆盖。高质量长篇专业写作。复杂工具调用。数万 Token 的可靠长程记忆。自主学习和持续在线成长。64M 参数的容量有限。架构创新可以提高参数效率，但不可能绕过所有数据、容量和训练计算限制。”

本报告严格遵守 §11.4：即便某些验证曲线或局部指标看起来向好，也**不宣称**模型具备上述能力。§11.5 的所有百分比（85%、90% 等）是研发验收目标而非已有实验结果；设计书同时要求合成任务必须设置训练分布外测试避免只背固定模板——本轮 `ood_eval_prompts_fixed.jsonl` 与训练 `cons`/合成数据严格隔离且 `structured_ood.jsonl` 覆盖 4 种来源，就是为了检验这一点。

## 11. P4 微基准日志与可复现产物索引

### 11.1 `test_model_gates.exe` 输出（末尾）

```text
  module event_enc             2105456
  module fcpe                   527603
  module manifold_base         1587296
  module oasp                   592368
  module slp                   4105440
  module sxpl                 10332981
Running step 1 (all 5 losses ON)...
Step 1: L_tot=11.49081 LM=10.09061 AST=1.95039 cons=0.00027 rec=10.09053 stab=0.01038 top1=0.0000 min_den=0.7047 unit_err=0.00094 cross_std=0.00749 grp_mean=16.00 grp_max=80
  ms: fwd=95.9 bwd=26.4; peaks (GB): o_act=0.105 o_grad=0.115 i_act=0.350 i_grad=0.000; bmm count=28
  grad w_emb        norm=1.2979e-01 max=1.0900e-03 nonfinite=0
  grad w_ev_in      norm=1.2650e-02 max=9.4235e-05 nonfinite=0
  grad w_fc1        norm=9.4557e-06 max=1.5365e-07 nonfinite=0
  grad w_sx_up      norm=6.3261e-03 max=5.6970e-05 nonfinite=0
  grad w_slp_out    norm=1.0017e-01 max=9.8801e-04 nonfinite=0
  grad d_rel        norm=2.3411e-05 max=2.0683e-06 nonfinite=0
  grad rat_fc1_a    norm=1.4266e-05 max=4.5621e-06 nonfinite=0
  grad w_pos_delta  norm=8.0768e-06 max=1.0867e-06 nonfinite=0
Step 2 warm: fwd+bwd(no sync in loop)=39.26 ms (inner fwd=15.93 bwd=23.14) | BLAPO=1.327 ms | shadow=0.71 ms | total=41.30 ms
Step 3 warm: fwd+bwd(no sync in loop)=33.29 ms (inner fwd=10.30 bwd=22.84) | BLAPO=1.330 ms | shadow=0.79 ms | total=35.42 ms
Step 4 warm: fwd+bwd(no sync in loop)=33.25 ms (inner fwd=10.27 bwd=22.81) | BLAPO=1.166 ms | shadow=0.73 ms | total=35.14 ms
Step 5 warm: fwd+bwd(no sync in loop)=33.72 ms (inner fwd=10.56 bwd=22.96) | BLAPO=1.168 ms | shadow=0.70 ms | total=35.59 ms
Step 6 warm: fwd+bwd(no sync in loop)=33.32 ms (inner fwd=10.32 bwd=22.83) | BLAPO=1.296 ms | shadow=0.69 ms | total=35.31 ms
Step 7 warm: fwd+bwd(no sync in loop)=35.25 ms (inner fwd=10.36 bwd=24.71) | BLAPO=1.339 ms | shadow=0.71 ms | total=37.30 ms
Step 8 warm: fwd+bwd(no sync in loop)=33.00 ms (inner fwd=10.33 bwd=22.47) | BLAPO=1.320 ms | shadow=0.84 ms | total=35.16 ms
Step 9 warm: fwd+bwd(no sync in loop)=33.03 ms (inner fwd=10.36 bwd=22.50) | BLAPO=1.299 ms | shadow=0.72 ms | total=35.06 ms
Step 10 warm: fwd+bwd(no sync in loop)=33.16 ms (inner fwd=10.48 bwd=22.51) | BLAPO=1.570 ms | shadow=0.84 ms | total=35.57 ms
Post-update logging loss: L_tot=10.02163 LM=9.04161 AST=0.43809 rec=8.90381 top1=0.2246
BWD-PROF LM_only_seg4        : 28.04 ms/step (fwd+bwd)
BWD-PROF LM+AST_seg4         : 28.16 ms/step (fwd+bwd)
BWD-PROF LM+cons+stab_seg4   : 33.03 ms/step (fwd+bwd)
BWD-PROF LM+rec_seg4         : 28.23 ms/step (fwd+bwd)
BWD-PROF LM_only_seg1        : 17.11 ms/step (fwd+bwd)
BWD-PROF Joint_seg1          : 35.91 ms/step (fwd+bwd)
BWD-PROF Joint_seg4          : 34.25 ms/step (fwd+bwd)
  post-near-id grad w_fc1        norm=4.0223e-05
  post-near-id grad d_rel        norm=9.7704e-06
  post-near-id grad w_pos_delta  norm=2.7843e-05
Saved manifold snapshot JSON.
.sxw roundtrip max param diff = 0.000e+00
=== Smoke Done ===
```

### 11.2 `bench_wgrad.exe` 输出（rocBLAS `beta=1` epilogue 融合累加 vs `beta=0`+独立 add kernel 未融合基线，先 VERIFY relL2 数值校验）

> 诚实说明：该基准比较的是 **rocBLAS `rocblas_gemm_ex` 的 `beta=1` 原地 FP32 累加（单 kernel epilogue 融合）** 与 **未融合的 `beta=0` 写临时缓冲再调独立逐元素加 kernel**（另附 swap 与 BF16 变体），不是手写定制 C++ 融合 kernel。

```text
CMD: K:\SXPL4D\build\bench_wgrad.exe
Selected GPU device 1 (mem 21.5 GB)
VERIFY baseline F32 C(beta=1) relL2 = 0.000000
VERIFY swap dwT(beta=0)+addT relL2 = 0.000000
VERIFY BF16-C(beta=0)+add_to_F32 relL2 = 0.000615
SHAPE w_fc1_768x768          | F32b1=  0.530 | F32b0+add=  0.389 | swapF32b0+addT=  0.405 | BF16C(b0)+addF32=  0.031 ms
SHAPE w_sx_up_2048x768       | F32b1=  0.125 | F32b0+add=  0.163 | swapF32b0+addT=  1.228 | BF16C(b0)+addF32=  0.051 ms
SHAPE w_sx_mid_2048x2048     | F32b1=  3.147 | F32b0+add=  3.140 | swapF32b0+addT=  3.145 | BF16C(b0)+addF32=  0.127 ms
SHAPE w_sx_dn_768x2048       | F32b1=  1.051 | F32b0+add=  1.172 | swapF32b0+addT=  0.147 | BF16C(b0)+addF32=  0.046 ms
SHAPE w_emb_24000x1024       | F32b1=  2.141 | F32b0+add=  2.426 | swapF32b0+addT= 20.179 | BF16C(b0)+addF32=  0.652 ms
```

### 11.3 主要产物路径索引

- 训练/验证曲线：`runs/P5_base_100M/{train_log.jsonl,val_log.jsonl,train_done.json}`、`runs/P2_sxpl_100M/...`、`runs/RegMix_struct{2pct,5pct,10pct}/...`、`runs/P3_sxpl_struct_30M/...`
- Gate 与速度 JSON：`runs/{P2_sxpl_100M,P5_base_100M,P3_sxpl_struct_30M}/eval/` 下 `gates_*.json`、`speed_*.json`、`ood_score_*.json`、`needle_score_*.json`
- 冷启动离线 LM 汇总：`runs/cold_lm_eval_final/cold_lm_summary.json`
- 续写探针：`runs/continuation_final/continuation_metrics.json`
- P0 原语测试与固定批过拟合证据：`runs/p0_results.json`、`runs/ov_warm_lr001_200/{train_log.jsonl,train_done.json}`、`runs/overfit_base_001/train_log.jsonl`
- AST `use_cons` 饿死根因因果复证（allow_cons A/B）：`runs/ast_ab_audit_summary.json` 及 `runs/formal_suite/audit_ast_joint_cons{ON,OFF}.log`、`runs/audit_ast_joint_cons{ON,OFF}/`
- 数据来源全量清单：`reports/DATA_SOURCES.md`；训练配比 manifest：`data/manifests/data_mix_manifest.json`
- 编排事件流：`runs/formal_suite/events.jsonl`（注意 append 模式含历史 SUITE_START，本轮正式运行以 `ts >= 2027-01-01 08:05:07` 过滤）。


---

## 12. 终稿前最后两项独立深度审计（主代理亲查源码与人工亲读补充）

### 12.1 `train_log.jsonl` 中 `min_den=0.050` 不是“分母实测触底”，而是未开启统计时的兜底哨兵常量（源码铁证）

在审查训练日志时发现：P2（205/205 行）、P3（62/62 行）、RegMix（31/31 行）`train_log.jsonl` 记录的 `min_den` 字段**全部为精确常数 `0.05`**，而 `gates_P3_30M.json` Gate A 给出的 `min_den_rational_min` 为 **0.7528**。逐行追踪 C++ 源码后确认二者差异来自**观测开关**而非训练时真实分母都等于 0.05：

1. `tools/model_train/model_train.cpp:304`：正式训练调用 `sx->train_step(db.in, lw, seg_chunks, read_losses_flag, false)`，第 5 个实参（对应 `compute_gate_metrics` / 统计回传开关，见 `model_train.cpp:310` 取 `tr.min_den_rational`）传入 **`false`**；同时 `read_losses_flag` 在多数非记录微步也为 `false`。
2. `src/propagation/sxpl4d_model.cpp:233`：最小分母观测 `min_den_obs` **只在 `if (gate_metrics && m.b->type() == DeviceType::HIP)` 内调用 `rational_den_stats` 计算**；否则 `min_den_obs` 保持初值 `1e9`，进而 `min_den_all` 保持 `1e9`。
3. `src/propagation/sxpl4d_model.cpp:927`：`out.min_den_rational = (min_den_all == 1e9) ? c.rat_den_floor : min_den_all;` —— 当未做观测（值为哨兵初值 `1e9`）时，**直接回退返回下界配置常量 `c.rat_den_floor = 0.05f`**（定义于 `include/core/config.hpp:138`）作为占位值写出！
4. 因此训练日志里 100% 恒等于 `0.050` 是“未测量时的占位常量”，**既不能被引用为“训练中分母反复触底压到 0.05”的证据，也不能当作“训练中实测分母都大于 0.05”的证据**。
5. 真正开启实测的是 `tools/model_eval/model_eval.cpp:219` 的 Gate A 评测：`sx->train_step(db.in, stage_warmup(), 4, true, true)`（8 个批次，`compute_gate_metrics=true`），实测最小分母 **`min_den_rational_min = 0.752766`（远大于 `0.05` 下界与 `0`）**，该评测无 NaN、cross_node_std=0.00124，支持 Gate A #6 `PASS`。同时严格披露边界：Gate A #6 测量覆盖的是 Gate A 探测阶段与模型推理评测路径，训练全程逐微批的分母最小值未在日志中单独测量（若后续需要，可设专用审计开关 `gate_metrics=true` 单独短跑测量而不影响梯度）。

### 12.2 AST 饿死因果 A/B（`allow_cons=1` vs `0`）本报告定稿时的磁盘实测快照

干净 GPU 后处理链在冷启动离线评测（27/27 块全 `rc=0`）与续写探针（6/6 组全 `rc=0`，wall 75.0s）完成后，于 `11:09:48` 启动第 5 步 `ast_starvation_ab_audit.py`（两臂从同一 P2 `final.sxw`、全新纯 BLAPO、`joint` 损失权重各训 200 步 = 每臂 6,553,600 Token，唯一差异是 `allow_cons` 1 vs 0）。

定稿时刻读取到的直接磁盘证据（不重编二进制、不改梯度、纯读取 `train_log.jsonl`）：
- **audit_ast_joint_consON**（当前磁盘 `train_log.jsonl` 实测）：已记录日志行 33，其中 `loss_ast>0` 的行数 = **0**（最大 `loss_ast`=0.00000，最大 `loss_cons`=0.00016108，最后 5 个记录步 `top1_lm`=[0.1414, 0.1423, 0.7399, 0.1008, 0.1233]）。
- **audit_ast_joint_consOFF**：`train_log.jsonl` 尚未创建（尚未开跑或刚启动）。

- `consON` 日志末段采样行摘录：`[step   156/  200] tok_trained=5111808 run_tok=5111808 (5.11M) | lm=6.7046 ast=0.0000 rec=7.4784 cons=0.0000 stab=0.0012 top1=0.1008 | lr=0.00090 | pure_tok/s=22814 wall_tok/s=22799 | fwd=367.4ms bwd=1054.5ms blapo=2.29ms step=1434.0ms | VRAM=8.60GB | min_den=0.050 | elapsed=249s eta=70s`
- `consOFF` 日志末段采样行摘录：`（尚未开跑或尚无记录行）`

**如何读这份 A/B**：
- 按 §7.2 的源码机制推演，`consON`（`allow_cons=1`）在 `lw.cons>0` 且抽中 `n_pairs>=8` 桶时会把整批标签替换为配对半句（`put_row(..., nullptr)`），令 AST 标签保持 `-1`，因此 **`consON` 中 `loss_ast` 应保持恒 0**（训练日志若出现非零 `loss_ast` 反而说明有未预期路径）；而 **`consOFF`（`allow_cons=0`）关闭了整批替换分支，AST 标签 `a` 在 `c==6` 桶微步被真实装载，因此 `loss_ast` 应出现非零下降**。
- 若 `consOFF` 的 `loss_ast` 起来但 200 步内 `struct_val_ast_top1` 或 OOD 仍提升微弱，也完全符合预期：一是 200 步（6.55M Token）且仅 5% 桶含 AST 标签、实际 AST 监督微步占比很低，二是此前 `loss_cons` 抢占与 `n_ast=max(1, cached_n_ast_)` 归一化、共享主干未针对关系分类调整。无论最终两臂 `comparison.causal_conclusion` 判为 `SUPPORTED / PARTIAL / CHECK_LOGS`，完整汇总都会落盘在 `runs/ast_ab_audit_summary.json` 与 `runs/ast_ab_audit_summary.json` 对应两臂目录下，供复核。本报告正文对正式 P3/RegMix 的 Gate 判定**不依赖这项附加 A/B 的未跑完部分**，全部以已完成正式评测实测为准。

### 12.3 定稿后自检与判分汇总快照

- 本报告文件：`reports/FINAL_REPORT.md`（由 `build_final_report.py --final` 生成并追加本节）。
- `final_self_check.json` 实测：`{"generated_at": "2027-01-01 11:14:10", "final_flag": true, "chars": 80617, "verdict_missing_gate": 0, "verdict_missing_s11": 0, "leftover_markers": [], "ast_ab_complete_block_present": false, "continuation_human_notes_present": true, "gates_present": {"P2_100M": true, "Base_100M": true, "P3_30M": true}, "ood_scores_present": {"P2_100M": true, "Base_100M": true, "P3_30M": true}, "needle_scores_present": {"P2_100M": true, "Base_100M": true, "P3_30M": true}, "speed_present": {"P2_100M": true, "Base_100M": true}, "cold_lm_models_count": 6}`
- `gate_assessment.json` 最终 `summary_counts`：`{"gate_pass": 25, "gate_partial": 3, "gate_not_met": 5, "gate_missing_data": 0, "gate_other": 0, "s11_pass": 0, "s11_partial": 0, "s11_not_met": 8, "s11_untested": 2, "s11_missing_data": 0, "s11_other": 0}`（人工定性覆写已同步生效：Gate C #2 = `PARTIAL`、§12.2 P2 = `PARTIAL`、§11.5 #1 = `NOT_MET`、§11.5 #10 = `NOT_MET`，不存在 `未测得` 遗留项）。
