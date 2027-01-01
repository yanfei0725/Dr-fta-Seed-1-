# Gate A–D、§12.2 与 §11.5 实测判定总表（自动生成，数据全部来自落盘 JSON/日志）

Gate A–D 共 33 条：PASS 25、PARTIAL 3、NOT_MET 5、其他 0。

## Gate A–D 逐条判定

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

## §12.2 P0–P5 阶段验收

| 阶段 | 设计书要求 | 实测证据 | 判定 |
|---|---|---|---|
| P0 基础计算原语验证 | 梯度有限、折叠稳定、重叠保持节点身份 | `runs/p0_results.json` 实测原语测试 19/19 PASS（`runs/p0_results.json` passed=19 failed=0）（覆盖 linear/bmm/rmsnorm fwd+bwd CPU↔HIP 数值一致性、rational 分母正性、AST 传播、dwconv 因果性与折叠坐标闭合等 19 项）。 | **PASS** |
| P1 64M 模型初始化完成 | 端到端前向、反向和权重保存恢复 | Tokenizer/Embedding/FCPE/AST/OASP/SLP 全部初始化并端到端前反向（P2/P3 训练数千步 nan_skips=0）；checkpoint 保存恢复最大误差 `sxw_roundtrip_max_abs_diff=0`。 | **PASS** |
| P2 基础语言预训练 | 训练损失持续下降，验证集困惑度优于随机预测，并能稳定续写 | 训练精确 100,007,936 Token（落在 50M–100M 建议区间）；`loss_lm_win` 前10均值 8.5513 → 后10均值 6.1194；冷启动无穿插 macro60 CE=6.1984（均匀随机 CE=10.0858、unigram 等权=8.1948、bigram 等权=6.5014）；256-token 续写最优循环样本率 18.75%。 | **PARTIAL** |
| P3 结构能力训练 | 结构任务准确率提高，同时语言困惑度没有明显恶化 | 结构变化（同固定 154 题 OOD 开环 P3 vs P2）：6 核心均 EM 0.00% → 0.00%（Δ=0.00%），均 F1 0.85% → 1.49%（Δ=0.64%）；OOD 教师强制 answer_token_top1 P2=7.77% → P3=8.26%（Δ=0.49%，样本 token 数远大于单桶 AST，作为主判据之一）；单桶未训练 AST 7 类 top1 8.08% → 8.04%（Δ=-0.03%，不计入 struct_imp 因 AST 头未受监督、仅漂移）；语言变化（同冷启动无训练穿插 macro60 口径 P3 vs P2）：CE 6.1984 → 6.1264（ΔCE=-0.0720 nats，PPL 相对变化 -6.95%；“没有明显恶化”操作化为冷启动 ΔCE ≤ +0.15 nats / PPL 增幅 ≤16.2%，同时披露原始差值）。结构提高的操作化判据：开环 EM 真实增加（P3 EM>0 且 ΔEM>0）或教师强制 answer token top1 提升 ≥+3pp。根因与 §12.2“先检查损失权重和信息注入方式”回应：经源码与日志审计，定位到 `model_train.cpp` `use_cons` 分支在 joint 阶段把全部 `n_pairs>=8`（含 9/9 个 `c==6` 桶）的 batch 行替换为 `cons` 配对半句并传 `ap=nullptr`，导致 AST 标签全 -1、`loss_ast` 恒 0（`lw.ast=0.2` 实际未作用到结构桶 AST 监督）；`loss_cons` 非零值又仅 ~1e-4。故 P3 的辅助结构监督没有按预期方式注入——这是训练循环信息注入接线缺陷 + 预算不足，已用不改二进制的 `allow_cons=0` 干净 GPU A/B 复证（见 §7.2）。 | **PARTIAL** |
| P4 执行效率优化 | 对折叠映射、OASP、AGE 和 Rational SXPL 做 profiling；真实设备上有可重复的速度或内存优势 | 完成 profiling（训练 `fwd/bwd/blapo` 分解、OASP/AGE on/off 单步消融、`bench_wgrad` 融合对比、`test_model_gates` 冒烟/profiling 模式：Smoke Done=True、[FAIL] 0 项、梯度 nonfinite=0 共 8 组、roundtrip 参数最大差 0——该程序本身按 Smoke 模式输出不打 `[PASS]` 标签，故 `[PASS]` 计数为 0 属输出格式而非未通过）。真实可重复的内存优势：固定流形状态 0.794MB 不随上下文长度增长 vs 参考 4 层 @2K KV cache 25.17MB；BF16 权重 84.35 MiB（十进制 88.41MB）< 128MB。算子工作量：OASP 相关算子行减 75.00%、AGE 活跃状态宽度 N→A 减 75.00%；但端到端 prefill 与训练吞吐慢于 dense Transformer，F32 同精度融合加速比均值 1.057x（5 形状中 2 个 ≤1，Gate D#10 已另判 NOT_MET）。 | **PASS** |
| P5 最终能力评估 | 与同参数、同数据、同 Token 的小型 Transformer 和非 Transformer 基线比较；语言能力、结构能力、速度、显存全部有记录 | P5 小型 Transformer（44.81M，4 层标准 QKV 自注意力）与 P2 SXPL（44.20M）在同 seed、优化步级同源抽样序列、精确各 100,007,936 Token 下对照完成：训练内终点 val_lm_ce P5=8.1982 vs P2=6.2166，冷启动多批次对照见 §5.4；速度、显存、BLAPO 耗时、分语言 CE、OOD 开环/教师强制、2K needle 全部落盘记录。未另训第二个独立外部非 Transformer 预训练基线（如实注明）。 | **PARTIAL** |

## §11.5 十项任务研发目标（百分比为研发验收目标，非已有成绩）

| # | 任务 | 研发目标 | 本轮实测指标与口径 | 判定 |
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