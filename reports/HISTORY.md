
## [2027-01-01 01:32:32]
- **里程碑**：M1 完成（BLAPO 三路径 50 步对拍 max_abs_diff=2.235e-8；修正 1D 误标分块后 ~64M 参数优化器单步从 105ms 降至 1.299ms / 770 steps/s，提速 81 倍；lr 甜区 ~0.1、规划 0.02–0.15 扫描；lr>=1 发散）。HIP 分层编译链跑通（device#1 RX 7900 XT gfx1100）。账本 01:31:57 已更新至 M2/M3 并行阶段。
- **正在做**：数据源网络连通性探测（GitHub API/古腾堡/维基 dump 通，HF 直连超时待测镜像，摩搭域名通待测真实 API）。
- **状态检查**：runs\ 暂无日志文件、data/ 0MB、manifests 未生成，无 >10min 日志停滞告警，无挂起进程；正式训练未开始。

## [2027-01-01 01:38:18]
- **进展**：pyarrow 27.0.0/requests 装入 `third_party/pydeps`；hf-mirror 可用（英文维基 41 分片、cosmopedia 数学/科学知识目录可列）；摩搭确认 wikipedia-cn-20230720-filtered（25.45万条）、NuminaMath-CoT、ultrachat_200k 等存在（成功码为 Code:200）。
- **速度**：hf-mirror 8MB 实测 ~0.57MB/s 偏慢；codeload 大 zip ~36KB/s 超时（跨境网络瓶颈）；摩搭真实 CDN 下载速度待正确文件名重测。
- **状态**：runs\ 0 日志、data\ 0MB、manifests 未生成；无 >10min 日志停滞，无挂起进程，主代理活跃。LATEST.md 已获主代理读取确认。

## [2027-01-01 01:44:06]
- **下载大突破**：Wave 1 后台下载器 PID=9440（01:42:05 启动，16 线程）运行中；摩搭 LFS CDN 实测 20.9MB/s；磁盘 data\ 已落盘约 3.687 GiB（83 文件），download_status.json 秒级更新（done=64/99，queued=16）。中文维基 520MB、Firefly 1.17GB、中文对话 1.41GB、数学 437MB 等已完成。18 个失败全为古腾堡中文书过短被质量门拦截（非网络问题）。
- **算力**：BF16 rocBLAS 83.2 TFLOP/s vs FP32 22.9 TFLOP/s（3.6倍），定路线为 FP32 主权重 + BF16 GEMM + 敏感层 FP32。
- **Wave 2 就绪**：Root 参数解决子目录列表，starcoderdata（py 59 片/cpp 48 片）与 NuminaMath-CoT（5×246MB）已定位。
- **提醒**：download_status 的 bytes_done_gb(11.95GB) 高于磁盘实际字节(~3.8GB)，需核对统计口径；PROGRESS.md 11.6 分钟未刷新；runs\ 日志活跃无 >10min 停滞。

## [2027-01-01 01:45:05]
- **Wave 1 收尾 / Wave 2 启动**：摩搭多连接总吞吐实测 ~200MB/s；Wave 1 done=128/169（bytes_done_gb=11.993；磁盘实测累加 7.357 GB，口径差异已记录待核）。Wave 2（PID 20100，01:44:30 启动）计划摩搭 58 文件共 43GB（starcoderdata 代码、NuminaMath、FineWeb-Edu、中文 Cosmopedia、多语维基、SkyPile、UltraChat），done=0/26，bytes_done_gb=3.266/6.938，更新于 2027-01-01 01:45:04。
- **问题记录**：DBpedia Databus 页面解析 version pages=[]，文件选择为空，需补 DBpedia/Wikidata 真实三元组通道；中文古腾堡 23 项因过短被质量门拦截；PROGRESS.md 12+ 分钟未刷新。
- **M3 启动**：主代理开始写 SXPL-4D C++20 模型与原生训练代码（无注意力/KV cache/FFN 堆叠，FP32 主权重+BF16 GEMM+BLAPO）。下载日志与 JSON 秒级更新，无 >10min 日志停滞。

## [2027-01-01 01:50:46]
- **数据量爆发**：data\ 磁盘实测 39.74GB（295 文件）。Wave 1 收尾 done=160/193（非古腾堡 0 失败，法书 35/35 满）；Wave 2 done=130/147（35.64/43.07GB，downloading=4），StarCoder 代码 26/26（9.23GB）、NuminaMath 5/5、FineWeb-Edu 2/2、中文 Cosmopedia 4/4 全完成。
- **结构化关系预警**：structured_rel 仍 0/5，Wikidata SPARQL 4 项失败（3 个 HTTP 403 + 1 个超时），DBpedia Databus API 搜索已找到版本记录（marvin/.../2019.04.20）作备选；建议规范 UA/POST/拆分查询补真实三元组。
- **M3 架构定稿**：参数约 44.5–52M（<64M 不凑数），0 注意力/KV cache/固定块堆叠，512 流形节点迭代 T=4，AGE 选 128 活动节点（省 75%），chunk=32，Sinkhorn 3语言×7内容联合配比矩阵+分桶采样。C++ 源码即将写入。PROGRESS.md 18.4 分钟未更新；无训练/下载卡住。

## [2027-01-01 01:56:28]
- **下载收官**：data\ 磁盘实测 47.085GB（300 文件）；Wave 2 最终 done=137/150（43.08GB，PID 20100 已退出）；Wave 1 done=160/193（非古腾堡 0 失败）。Gutenberg 目录清单 json 已生成。
- **🔴 结构化真实数据 0 字节**：Wikidata 5 项全败（3×HTTP 403 + 2×超时）；DBpedia LD 补源脚本（fetch_dbpedia_ld.py）亦失败退出，mappingbased 官方版本 0 个，labels 选中 zh/en ttl.bz2 但 curl rc=22 0B，structured_real_files.json 仅 `{}`。已给主代理提供 Databus 官方直链/摩搭 KG 数据集/Wikidata 合规 UA 小 LIMIT 等补救方向。
- **M3 代码批量落盘**：config.hpp（Gate B 断言）、tensor.hpp、memory.hpp/cpp（Arena/TensorPool 零运行时 hipMalloc）、backend.hpp（bmm_nn/nt/tn）、autograd.hpp（原生计算图 16KB）于 01:52–01:55 写入。主代理活跃写码中（24秒前更新），尚未编译。PROGRESS.md 24 分钟未刷新。

## [2027-01-01 02:01:54]
- **M3 内核与 BPTT 进展**：autograd.hpp 支持 leaf+根梯度零拷贝（chunk 检查点+跨 chunk 精确 BPTT）；新增 sxw.hpp 自定义权重格式、hip_kernel_api.h（stream 0 串行、union BF16、反向 CSR 消原子加竞争）、kernels/kutil.h 与首个大内核 basic_kernels.hip（27KB：online-softmax 交叉熵、RMSNorm、因果卷积与线性扫描正反传）。主代理 14 秒前仍在活跃写码，尚未开始本轮编译。
- **数据/风险**：47.085GB 大语料无变化；真实三元组仍 0 字节（structured_real_files.json 为 {}），6 能力×4 来源结构化数据生成脚本尚未开写。PROGRESS.md 29.7 分钟未更新。runs\ 旧日志对应进程均已退出，非运行中卡死。

## [2027-01-01 02:07:22]
- **4 个 HIP 内核全部落盘**：folding_kernels.hip(6.3KB)、rational_kernels.hip(7.3KB)、graph_kernels.hip(26.8KB 含 overlap_reduce/propagate 并修复 CSR 竞争)、basic_kernels.hip(27KB) 合计约 67.5KB。hip_kernel_api.h(9.3KB) 重写与 extern C 严格 1:1 对齐。CUDA 后端写了 #ifdef 隔离源码+诚实 stub。正在写 HipBackend（照抄实测 83.2 TFLOP/s 的 rocblas_gemm_ex 与 strided_batched 原型）。
- **状态**：主代理 10 秒前仍活跃写码，尚未首轮编译；真实三元组仍 0 字节待补；PROGRESS.md 35.2 分钟未更新；GPU 显存空闲。

## [2027-01-01 02:12:49]
- **后端三件套齐活**：hip_backend.cpp（25.3KB）、cpu_backend.cpp（34.5KB 独立 FP32 参考实现用于梯度对拍）、backend_factory.cpp 落盘。
- **抓虫亮点**：代数验算抓出 ast_agg 反向漏关系核因子 m（代入 3,2,5,7,11 验证前向 2310、偏导 330/462/770/1155 全对）并同步修 GPU+CPU；autograd.hpp 修掉 bmm_nt 反向 db 顺序笔误与高维 concat lead 未重置 bug。
- **当前**：正在对照设计文档原文（154 行折行版）核对 7 大模块定义与 4 个 Gate 判据，准备写 Model 模块与首轮编译。主代理 14 秒前活跃；真实三元组仍 0B；PROGRESS.md 40.6 分钟未刷新。

## [2027-01-01 02:18:19]
- **补全可微算子与 P0 计划**：一次性给后端与 Autograd 补 scatter_cols/reciprocal/slice_last/bmm_tn/recip/mean_seq 并改完 11 个文件（02:16:37 OK）；主代理核对完设计文档全文后决定先编译跑 P0 原语测试（GEMM 六映射、CPU/HIP 正反传对拍、有限差分 gradcheck）再盖模型层，正在核对 3 个内核发射假设。主代理 02:16:58 盘点时确认 LATEST.md 5 分钟更新正常。
- **数据审计与风险**：data\raw 分布：general 21.29GB、code 8.63GB、knowledge_sci 8.60GB、dialogue 3.06GB、math_logic 1.56GB，而 **books 仅 0.71GB（目标占比 20% 偏薄）**、structured_real 仍 0GB/0 文件。K 盘剩余 617GB 空间充足。PROGRESS.md 46 分钟未刷新；无运行中任务卡住。

## [2027-01-01 02:23:43]
- **首轮编译前夜**：核对通过 ast_select_neighbors（64 线程块、topk_min_64 安全）与 edge_feat 反向（i/j 端分工、df1 与直接项精确）；检查 CUDA 头隔离；正在更新 build.ps1（include 路径+全头文件依赖追踪）准备首轮 P0 编译。
- **状态说明**：项目主代码 mtime 停在 02:16:37（6.9 分钟前），但主代理在做只读核查与构建准备，trajectory 8.7 秒前更新，非卡住；runs\ 暂无新编译日志（尚未发起编译）。真实三元组仍 0B，books 桶仍偏薄（0.71GB），PROGRESS.md 51.6 分钟未刷新。

## [2027-01-01 02:29:11]
- **重大里程碑：后端与 4 个 HIP 内核首次完整编译全通（EXIT=0）**：build\ 下 basic/rational/folding/graph_kernels.obj 与 hip_backend/cpu_backend 等全部产出（02:24:42–02:25:27，compile_backends.log）。build.ps1 升级为多目标构建（backends/p0/model_test/train/eval）+全头文件依赖追踪。
- **审计修复 13 个真实 bug**：含 bmm_tn 反向误用 self.val、ast_agg dw_rel 用错 linear_dgrad、常量输入反向空指针隐患、__syncthreads 发散 return、atomicAdd 取地址等。PROGRESS.md 已于 02:26:46 刷新（主代理确认 LATEST.md 5 分钟准时更新）。
- **正在做**：编写 tests/numerics/test_p0_primitives.cpp（已 7KB 收尾中，会输出结果 JSON），随后盖模型本体+BPE。真实 KG 计划走轻量 Wikidata/DBpedia/摩搭+自然抽取混合，训练/OOD 实体与模板不相交。无卡住进程。

## [2027-01-01 02:34:44]
- **P0 真卡首跑 14 项 PASS**（runs/p0_run.log，02:33:31）：linear_fwd 4e-6、bmm_nt/nn/tn 全 0、rmsnorm 5e-5、rational 正反传 5e-6 且分母 min=0.332>=0.05（Gate A 过）、CE 0、dwconv 因果不变 pre_diff=0.000000、causal_scan 0、AGE top-A 精确、反向 CSR 精确等。抓出 bmm_tn rocBLAS tb 误传 none 应为 transpose（ldb=M）已修复。
- **正在修剩两项**（02:34:23 clang++ 正在重编译）：① AST 邻居选择 CPU 跨 G/S/X 去重 vs GPU 分段独立 topk 策略不一致导致 ef 起连锁差异（xhat/danc 等本身为 0 误差）；② Autograd rmsnorm/rational 输出写死 2D 丢 3D 形状导致 Tensor::view numel mismatch（已改保持输入形状）。
- **显存/状态**：空闲显存 20282.6/20464 MB，主代理 5 分钟内完成 3 轮编译+真卡迭代，无卡住。数据仍 47.1GB，真实 KG 0 文件。

## [2027-01-01 02:37:39]
- **P0 19/19 全过（TEST_EXIT=0）**：证据 runs/p0_results.json（02:36:34，passed=19 failed=0）。14 参数复合 Autograd 41,704 梯度元素 CPU↔HIP relL2=1.5e-5；端到端方向有限差分 wb2=1.51%/wq=1.99%；多根反传等价 relL2=0.00217；dwconv 未来扰动 pre_diff=0；FCPE/AST 各项误差归零或 ≤0.005；rational min_den=0.332≥0.05。最后修掉 dh_all 因 CPU 按边 += 被误改 = 的累加 bug 与邻居去重对齐。
- **下一阶段三线并行**：① 模型本体 C++（Event Encoder/FCPE/AGE/AST/OASP/Rational SXPL/SLP）+ Gate A/B/P1；② 后台补真实 KG（当前仍 0 文件）与古腾堡书籍（当前 books 仅 0.71GB）；③ C++ BPE 分词与 语言×内容×σ 分桶打包（Sinkhorn 3×7 联合表，不混池）。正式训练未开始，无进程卡住。

## [2027-01-01 02:43:26]
- **账本更新与分词开训**：PROGRESS.md 于 02:38:42 刷新，正式收录 P0 19/19 PASS 与 17+ bug 修复。V=24000 ByteLevel BPE 分词器后台开训（PID 5228，CPU 144.7s 多核满载、RSS 4.4GB，err 0B）。
- **书籍扩充见效**：Wave 3 新增 188 本；Wave 4（PID 17048，4048 新候选）进度 150/4048 saved=152（15秒前刷新）；books 达 583 文件/1.013GB。
- **结构化真实源去伪存真**：structured_real 增至 9 文件/148MB，但 148MB 几乎全是摩搭默认热门榜误抓的 EmiliaDuplex 音频元数据/PrevisWorld 等无关文件（清洗必须剔除！）；真正三元组仅 DBpedia company_founder 784 条（DBpedia 其余 13 类超时/连接重置，Wikidata SPARQL 403）。新走 Wikidata w/api.php（wbgetentities 200 快、含 P580/P582 时间与中英标签）PID 7192 跑 3200 批，但 1.6 分钟 batches_done 仍 0、jsonl 0MB，列入下轮重点观察。

## [2027-01-01 02:49:29]
- **模型参数初算**：约 43.65M 参数（≤64M 硬上限），BF16 权重 ~87MB；准备写模型本体并验证 L_AST 小词表 CE。主代理 trajectory 12 秒前仍活跃。
- **处置闭环**：主代理已删 structured_real/modelscope（148MB 误抓噪声），停掉卡死的旧 Wikidata 全量 claims 进程 PID 7192（查明 50 QID/批=16.3MB、3200批~60GB 流量超时根因）。
- **KG v2 新三路并发**（PID 2744，02:48:30 起）：本地维基抽取 33000 词条标题→DBpedia VALUES 点查 + 已核实摩搭 slug（MuSR/NQ/CLUE等，已落 5.16MB 纯净文件，含 MuSR 空间摆放/团队分配 3.41MB）+ Wikidata 带中英标签与 P580/P582 时间区间真实关系（claims_extracted.jsonl 质量高）。注意：err.log 报 os.replace WinError 32 并发临时文件冲突，db_batches_ok 暂为 0 待观察。
- **书籍**：books 达 1379 文件/1.275GB（Wave 4 990/4048 saved=809，02:47:45 刷新）。
- **🚨 内存预警**：分词器 PID 5228 训练 421,485 篇文档，RSS 升至 21.5GB，整机 30.9GB 物理内存仅剩 2.56GB 空闲（CPU 796s、无报错），防换页拖慢整机。

## [2027-01-01 02:55:08]
- **C++20 分词器 100% 对拍通过（里程碑）**：词表 V=24000 含 <rel>/<time>/<cf>/<kg>/<ast> 等 16 特殊符号；C++ 编译 BUILD_EXIT=0，单行 503/503（6868 tokens）、多行二进制写入后 2800/2800 完全一致。Python 训练收尾有个无害 get_vocab 属性报错但词表已提前保存；进程退出后空闲物理内存从 2.56GB 回升至 21.36GB。
- **模型本体即将开写**：初算 43.65M 参数，正在核对 autograd/memory/blapo 签名（trajectory 8s 前活跃）。PROGRESS.md 16 分钟未更新（仍 02:38:42），建议补记。
- **书籍猛涨**：books 2085 文件/1.634GB（+706 文件/+0.36GB），Wave 4 进度 2430/4048 saved=1673（几秒内刚刷新）。
- **🔴 KG v2 疑似卡在跨境阻塞**：PID 2744 进度停在 02:48:33（6.2 分钟），db_batches_ok/fail=0/0，CPU 5 分钟仅涨 0.6s，疑似全部阻塞在 DBpedia 连接等待。structured_real 仍 10 文件/5.16MB（Wikidata 时间区间关系 0.18MB + MuSR 3.41MB 等）。data 总落盘 44.783GB/2179 文件。

## [2027-01-01 03:00:41]
- **KG 真实关系链全面打通**：主代理停掉卡死 11 分钟的 PID 2744，新跑 fetch_kg_fast3.py（PID 17688，02:57:55 起）——DBpedia 改单谓词轻量 LIMIT 查询，3~13秒/批连拿 5 类关系各 1200 条（deathPlace/nationality/birthPlace/capital/country），累计已超 6000 条还在涨；Wikidata 仅拉 labels 解析 1828 QID，已落 581 条带时间限定符的可读关系。structured_real 达 20 文件/7.58MB。
- **书籍持续增长**：books 2708 文件/1.954GB（+623/+0.32GB），Wave 4 3420/4048 saved=2271（即将收尾）。data 总落盘 2812 文件/45.106GB。
- **模型本体正式开写**：核对完 Chebyshev 有理核初始化与 hip_backend 接口后开写 sxpl4d_model；loss.cpp/baselines.cpp 尚未建。系统空闲内存 21.91GB，后台无异常进程。PROGRESS.md 21.7 分钟未刷新（主代理忙于编码，trajectory 刚更新）。

## [2027-01-01 03:06:16]
- **模型本体源码落盘**：sxpl4d_model.hpp（6.3KB）+ sxpl4d_model.cpp（58.1KB，03:05:16）+ model_autograd.hpp（13.1KB）。含 Event Encoder/AGE/FCPE/OASP/AST G/S/X/4次共享 Rational SXPL/SLP 只读 H_{c-1}/跨 chunk 桥接 BPTT/infer_chunk 无 KV cache。正在核对 anchor_soft_assign_bwd dtype 后编译。主代理 trajectory 7s 前活跃。
- **真实 KG 圆满完成**：kg_fast3 DONE——DBpedia 24,000 条真实三元组（20 种关系，每类1200条，21文件/5.85MB）+ Wikidata 581 条带 start/end 时间限定符双语关系；structured_real 共 32 文件/11.03MB。
- **古腾堡 Wave 4 圆满完成**：WAVE4 DONE saved=2645 total_on_disk=3040；books 目录 3054 文件/2.119GB（本数较最初 221 本翻 13.8 倍）。补库后台进程全部正常退出零残留。
- data 总落盘 3170 文件/45.274GB，空闲内存 21.45GB。PROGRESS.md 27 分钟未更新（建议主代理补记模型源码、分词器与补库三大成果）。

## [2027-01-01 03:12:15]
- **模型冒烟测试一次编译跑通（Exit 0，GPU 7900 XT）**：精确参数 44,203,377（44.20M，BF16 权重 88.4MB，embed 24.58M / sxpl 10.33M / slp 4.11M）；.sxw 存取恢复误差 0.000e+00；manifold_snapshot_smoke.json 已导出。
- **数值与初训信号**：near-identity 有理初始化让 w_fc1 梯度从 7.2e-9→1.58e-5（非有限值 0）；10 步 BLAPO 后 L_tot 11.49→10.02、AST 1.95→0.44、top1 0→23.05%，min_den=0.70。
- **速度异常定位中（非优化器）**：BLAPO 仅 1.2ms、内层 fwd 10.2ms，但 seg4 内层 bwd 达 134ms。消融矩阵：LM_only_seg1 仅 21.98ms(fwd+bwd) vs LM_only_seg4 114.36ms；LM+AST_seg4 113.54ms（AST 不慢）、LM+cons+stab_seg4 146.41ms。指向分段检查点重算/桥接 BPTT 路径开销，主代理正聚焦排查（单轮测试秒级 Exit 0，无卡死）。
- 系统空闲内存 21GB，测试显存余量 21.27GB（激活峰值仅 0.35GB）。PROGRESS.md 32.8 分钟未更新（主代理在密集真卡调优）。

## [2027-01-01 03:18:03]
- **抓出反向慢真凶并优化 k_bias_bwd**：桥接计时显示 acc_to_outer 仅 0.1-0.4ms，慢在内层 chunk 反向 ~30ms/段；逐节点计时（122 节点 sync-sum 36ms）发现 Top 慢节点全是带 bias linear 反向——k_bias_bwd 单列单线程串行扫 M 行（N=1 时全 GPU 仅 1 线程跑 18432 次，N=2048 仅用 8/80 CU）。
- **二维分块归约改造生效**：内层 bwd 从 134ms→106ms，单步 fwd+bwd ~145ms→117ms（BLAPO 仍 1.2ms）；改内核后立即跑 P0 回归 03:17:38 passed=19 failed=0，数值零回归。模型冒烟 Exit 0，.sxw 误差仍 0。主代理继续节点级压榨剩余慢节点。
- 系统空闲内存 21.11GB，数据侧无变化（24k DBpedia + 581 WD、3040 本书就绪待分桶打包）。

## [2027-01-01 03:23:41]
- **锁定第二瓶颈 wgrad 慢 17~47 倍**：修完 bias 后节点 sync-sum 从 36ms 降至 28.4ms，剩余 Top 慢节点全是 wgrad。微基准（device=1 独显）同形状对比：2048 层 dgrad 0.092ms vs wgrad 2.846ms（31倍）、768 层 0.041ms vs 0.714ms（17倍）、下投影 0.022 vs 1.036ms。主代理正在写 V2（beta0 dwT + transpose-add）wgrad 独立基准，尚在调试数值对齐与 LT 枚举，未合入主线。
- **设备绑定警钟**：独立 bench_wgrad.exe 未设 hipSetDevice(1)，默认跑在 device 0（gfx1036 核显）报缺 TensileLibrary_lazy_gfx1036.dat。正式模型冒烟确认在 HIP device=1（7900 XT）上跑；主代理正核查 hip_backend.cpp 的 rocblas_handle/stream 设备绑定。
- 主线稳定：P0 19/19 PASS 保持，参数 44.20M，.sxw 误差 0，内层 fwd ~10.3ms / bwd ~106ms / BLAPO ~1.2ms。

## [2027-01-01 03:27:54]
- **反向瓶颈圆满解决（主代理权威同步+磁盘实测核实）**：根因(a) k_bias_bwd 单列单线程串行→2D tile 归约；(b) ROCm Win7.2 rocBLAS/Tensile 对 BF16入+FP32出 wgrad 缺调优 kernel 且 hipblasLt 本机损坏，改用 BF16 输出快 GEMM（FP32 内部累加）+向量化加回 FP32 主梯度，wgrad 快 13~31 倍；rational_bwd grid.y 限 16。
- **实测效果**（model_smoke_fastw.out.log 03:26:50）：单步 fwd+bwd 33.2–35.5ms（原 ~145ms，快 ~4 倍），内层 bwd 22.4–22.8ms（原 ~145ms，快 6.4 倍），BLAPO 仍 1.2ms。P0 19/19 全过，学习曲线不变（L_tot 11.49→10.02、AST 1.95→0.4388、top1 22.7%），.sxw 误差 0。
- **正在推进**：batch(16/32/64/128等)与 LR 网格扫描、P0 复验、质量清洗+三维（语言55/40/5×内容7类×σ）Sinkhorn 联合配比落盘、5% 结构化关系 6能力×4来源生成器、原生训练器 sxpl_train.exe（零 Python）。K 盘剩余 615GB。
- **红线声明**：20亿 Token 是目标配比预算非已训 Token 数；11.5 指标是研发目标尚未实测达标（已在简报顶部醒目注明）。

## [2027-01-01 03:33:37]
- **P0 复验通过（快速 wgrad 合入后）**：03:28:09 p0_results.json 刷新 passed=19 failed=0。模型单步 33.5ms / 反向 22.5ms 成果稳固。
- **数据侧准备**：完成原始文件 schema 审计（raw_schemas.json）与补充源探针；确认 starcoderdata 自带 max_stars_repo_name 可精确溯源到 GitHub owner/repo。
- **中文书定向补库**：为支撑 zh 55% 占比补中文经典（史记/聊斋/孙子兵法等），主代理承诺剔除露骨成人篇目并清单注明。第一版 fetch_gut_zh 在 gutendex API 分页返回非 JSON 连续报错（page1-4），主代理 03:33:14 已重启修复版（PID 17924），启动 25 秒尚在首批请求，下轮重点看落盘。
- 系统空闲内存 20.63GB；batch/LR 扫描与 sxpl_train.exe 待数据侧后启动。继续遵守两条红线不虚报。

## [2027-01-01 03:36:30]
- **账本已全面刷新（03:35:36）**：明确防虚报口径——20亿 Token 是目标混合配比非已训 Token 数（当前实际训练 Token 数=0，原生训练器 model_train.cpp 编写中，P2 建议先 50M-100M Token 预训练验证）；11.5 指标为研发目标未实测达标。
- **模型底座定版复核**：BLAPO 1.2ms、反向 22.5ms、单步 fwd+bwd 33.2-35.5ms；wgrad 快路径 2.85ms→0.096ms（relL2=0.000615），hipblasLt 彻底弃用；P0 19/19 复验 PASS。分词器对拍 100%，Rust 编码 6.7M tok/s；注意特殊 token 无闭合标签（不能写 </u>）。
- **数据物理分桶开写**：data/clean、buckets、packed 目录已建（暂空），主代理在写质量筛选+语言/场景σ 物理分桶+Sinkhorn/IPFP 3×7 配比表，以及 6×4 结构化生成器、model_train.cpp（deficit 桶调度+B∈{4..256}扫描+脱离对话长跑）。
- **中文书补库**：444 本经典目标（已剔除成人露骨与音频占位），gutenberg_zh 已落盘 70 文件/55.83MB；v3（PID 21104）第1-5页秒回成功，第6页在 03:35:49 返回空进入 sleep 重试（下轮若仍不动则标卡住提醒）。raw 实测 3227 文件/45.327GB。

## [2027-01-01 03:42:19]
- **5% 结构化引擎代码落盘（未运行）**：structured_gen.py（43.8KB）+ structured_real_nat.py（34.2KB）覆盖 6能力×4来源；含 50% 负样本对照（防逢题答矛盾/不知道）、Firefly NLI 1:1 平衡且 entail/neutral 不打矛盾标签、英文用 the person 防性别代词错误、训练/OOD 人名地名机构池不重叠+DBpedia 哈希 9:1 切分+8 故事仅 OOD 断言零交集。Wikidata 581 条中 101 条带真实起止时间（默克尔就读/婚姻等），Firefly TextMatching 复述对可用于 cons 损失。
- **🔴 异常速报（主代理尚未发现）**：fetch_gut_zh_html.py（PID 16600）虽在 03:38:27 成功收齐 444 本候选中文书目，但 03:39:09 在正文下载前因 gut_zh_meta.py:40 直接读 b['bookshelves']（HTML 块无此键）抛 KeyError 崩溃退出，目前不在运行。gutenberg_zh 当前存量 84 文件/80.40MB。已在简报给出 .get('bookshelves',[]) 修复建议。v3 gutendex 分页进程 PID 21104 因限流已被主代理停掉。
- data/clean、buckets、packed 仍空（打包器在结构化生成器后写）；模型底座稳定（33.5ms 单步、P0 19/19），当前实际训练 Token 数仍 0，20 亿为目标配比、11.5 研发目标未达标。

## [2027-01-01 03:47:58]
- **结构化 6×4 代码全套落盘（共 ~318KB，尚未运行）**：新增 structured_manual.py（120.9KB：手写 48 个训练独立故事 24zh+24en，覆盖港口/医院/代码合并/冷链/卫星/考古/法医等，每个 3-5 组问答；另 8 个 OOD 故事仅测试不入训）、structured_real_kg.py（45.4KB：DBpedia 跨谓词二跳路径、显式闭世界不可确定、插几十条干扰三元组的远距离检索、P vs ¬P 对照，并补法/德/西 other 语言桶 KG 渲染）、manual_qa_overrides.py（27.2KB），更新 structured_gen.py（44.1KB）。
- **中文书仍未重启**：fetch_gut_zh_html.py 自 03:39:09 因 KeyError bookshelves 崩溃后未重启（已 8.4 分钟无新文件），当前无任何后台下载进程；gutenberg_zh 存量 84 文件/80.40MB（正文 .txt 57.89MB，主代理 03:46:08 查过存量但暂未修）。
- data/clean、buckets、packed 仍为 0 文件（物理打包器尚未开写运行）。模型底座稳定（44.20M、BLAPO 1.2ms、单步 33.5ms、P0 19/19），实际训练 Token 数仍 0，20 亿为目标配比，11.5 研发目标未达标。

## [2027-01-01 03:53:33]
- **中文书崩溃已修复并即将收官**：03:49:17 主代理修好 gut_zh_meta.py / fetch_gut_zh_html.py 并重启，下载极顺——03:53:02 已到 DL 425/444、train_ok=399、160.2MB（err.log 0B）。gutenberg_zh 已达 427 文件/185.23MB，gutenberg_zh_catalog.json 已写出。上轮红色告警解除。
- **结构化引擎开跑 120 万 Token 冒烟**：新增 run_structured.py（35.1KB，整套超 350KB），2 worker 并行生成 24 格子（6能力×4来源）配额样本+全局去重。已修 Windows spawn pickle 限制与 structured_gen.py:324 多一个右括号语法错误，py_compile 全过。当前 PID 20524 主调度 + 两个 worker（19544/13404）各自 CPU 90s+ 满载运行，struct_smoke.log 有启动横幅暂无最终统计（Out-File 缓冲+首轮计算，下轮核查完成结果）。
- 注意防混淆：当前 120 万 Token 是“数据生成冒烟配额”，模型实际训练 Token 数仍=0；20 亿为目标配比，11.5 研发目标未达标。data/clean、buckets、packed 仍空。

## [2027-01-01 03:54:33]
- **中文书圆满收官**：ALL DONE zh HTML books: train_ok=418/444 total_MB=170.0 elapsed=156s（过滤 26 本纯英译/成人/无效项，清单含书名/作者/体裁）。书籍总库存 3040 外文 + 418 中文。
- **结构化冒烟全过+全量 1.6 亿 Token 开跑**：审计 exact_text_overlap_train_vs_ood=0、ood_marker_violations_total=0、prompt_is_exact_prefix_verified=true；8 个纯 OOD 故事蓝图（aurora/bonsai/cipher/wind 等）与训练池/NLI/DBpedia/MuSR 分区隔离。冒烟已产 structured_train.jsonl(6.71MB 冒烟规模) 与独立 structured_ood.jsonl(0.88MB)。03:53:37 起 8 worker（主 PID 2232）并行生成全量 1.6 亿 Token 池（zh55/en40/other5 真实分词器配额），各 worker CPU 满载、err 0B，data/structured_gen/shards 已建。
- **小缺口记录（不阻塞）**：24 格子中 other/long_range_ref/real_kg 两 worker 均 attempts=400 got=0（其余 23 格全达标，program 源超额补位），已在 LATEST 提醒可顺手查 other real_kg 长度门阈值。
- 主代理持续推进 C++ 训练器/推理器/评估器与 63 桶（3语言×7内容×3场景σ）物理打包及 LR/batch 扫描。严格声明：1.6亿是结构化数据生成配额，模型实际训练 Token 数仍=0；20 亿为目标混合配比；11.5 研发目标未达标。

## [2027-01-01 04:00:15]
- **结构化全量生成完成（290秒，8 worker 全 exit 0）**：去重后 train_total=711,501 条、train_tokens=123,334,781（1.233亿 Token，配额 1.6亿去重留存 77%），structured_train.jsonl 达 1.30GB；独立 structured_ood.jsonl 36.65MB / 13,999 条。语言实测 zh 56.46%/en 39.46%/other 4.08%（贴近 55/40/5，other 略低 0.9 点）。
- **63 桶清洗打包主控刚落盘**：prepare_sxpl_main.py（54.9KB，03:59:50）+ prepare_sxpl_data.py（35.7KB）。亮点：3语言×7内容×3场景σ=63 物理桶，容量约束 IPFP 3×7 配比表+TSV 调度表；按字节区间流式读取不占爆 RAM；每进程双写入器按源 ID 单遍分流 train/val（同一本书/维基/代码文件绝不跨集泄漏）；Firefly TextMatching 接入同桶 cons 配对；自动生成逐本小说与社区来源清单。clean/buckets/packed 目录暂空待开跑。
- **模型源码同步更新**：sxpl4d_model.cpp 58.1→61.4KB（03:56:18）、hpp 7.0KB，配合 AST 标签对齐与 probe_tok_offsets.py 分词偏移对齐。
- 系统空闲内存回升至 20.39GB，无残留 Python 进程。严格声明：1.233亿是数据库存量非模型已训 Token，实际训练 Token 数仍=0；20 亿为目标配比，11.5 研发目标未达标。

## [2027-01-01 04:06:02]
- **模型更新后重编冒烟 PASS（04:02:26）**：编译链接全通，OASP 后冒烟 Exit 0，单步 fwd+bwd 36.65ms（fwd 11.15/bwd 25.27）、BLAPO 1.32ms，.sxw 误差 0，L_tot 10.02、top1 22.46%。
- **ETL 提速 260 倍与正确性把关**：初版 351 任务 ETL 跑 102s workers finished=0/8（纯 Python SimHash 慢），主代理停掉重写 fast_etl.py（66.5KB），质量+语言每段 0.0384ms（快 ~260 倍）、FastDedup 单次 0.0006ms。主动发现固定下标 SimHash 遇句子插入错位导致汉明虚高 28，改 minwise 底部-k shingle SimHash 并先停跑批做单测。
- **正在修的迭代小错（非卡死）**：_gather64 随机往返断言未过、fast_etl.py:871 对 Counter 的 int 值多套 len() 报 TypeError（04:05:00 一次启动因此退出）。fast_etl.py 于 04:05:29 刚保存修改，trajectory 5s 前活跃；当前无 ETL 在跑，clean/buckets/packed 仍 0 文件，待单测过即启 8 worker。
- 空闲内存 19.45GB。模型实际训练 Token 数仍=0，20 亿为目标配比，11.5 研发目标未达标。

## [2027-01-01 04:11:54]
- **高速 ETL 定版开跑（04:09:09，健康满载）**：_gather64 与 Counter len 已修好。418 个任务（clean_books=3244）分给 8 worker（每人 51-53 任务），主 PID 16640，worker CPU 各 ~100-115s、err 0B。前 22 个书籍任务仅 12 秒完成；当前推进至 task 25-31，各 worker 已筛 31M~53.7M 训练 Token（8 人合计约 3.4 亿 Token 清洗语料）。已建 data/fast_train_shards 与 fast_val_shards 中转目录，待合并成 63 物理桶。日志 train_tok_M 是清洗收集量非训练消耗。
- **C++ 训练/基线并行写**：新增 tools/common/sxpl_tool_common.hpp（21KB），主代理正在写三个 C++ 程序，其中含约 50 行基于 bmm_nt/bmm_nn/softmax_rows/slice_last/concat 的标准多头因果 Transformer 基线，同样用 BLAPO（梯度写 dw_f32）保证公平对比、零 ADA。
- 模型底座稳定（OASP 后 36.65ms 单步、.sxw 误差 0）；空闲内存 17.96GB。实际训练 Token 数仍=0，20 亿为目标配比，11.5 研发目标未达标。

## [2027-01-01 04:17:42]
- **C++ 训练器与基线代码落盘**：model_train.cpp（26.6KB）+ baselines.cpp（14.3KB，标准自注意力基线，同用 BLAPO 梯度写 dw_f32 零 ADA）+ hpp，公共头定版 22KB。主代理核对 TrainOut 字段与词表路径后即将编译。
- **ETL 5/8 完成，产出 2.63GB 训练二进制分片**：fast_train_shards 1490 文件/2.628GB（tokens.u16+offsets.u32+ast.u8 直读格式），fast_val_shards 1290 文件/103.4MB。已完成 5 worker 各收 94.8M-120.4M Token（dup_skipped 5.1k-10.1k）并写出 fast_etl_res_*.json；剩 w2/w5/w7 在跑（w2 04:17:15 刚刷新 104.5M，CPU 380-404s 正常）。
- **🔴 独立监控抓到隐藏 IndexError（主代理只看尾行未见）**：多个 worker 在 parquet_range 任务报 fast_etl.py:613 `bands[bi % 3]` IndexError: tuple index out of range（bands 不足 3 项），TASK ERROR 被捕获跳过继续下一任务，导致部分维基/SkyPile 等 parquet 数据漏收。已在简报给修法（bi % len(bands)），建议合并后查 TASK ERROR 数与 general/knowledge_sci 桶缺口并增量补跑失败任务。
- 实际训练 Token 数仍=0（上文 Token 均为清洗库存），20 亿为目标配比，11.5 研发目标未达标。

## [2027-01-01 04:24:15]
- **C++ 训练/推理/评估三 exe 全部编译成功**：sxpl_train.exe（04:22:43 EXIT=0，2.05MB，仅修 Autograd::Var 一处命名空间）、sxpl_eval.exe（04:23:03，2.14MB）、sxpl_infer.exe（04:23:04，1.91MB），加 sxpl_tok.exe 全齐。model_train.cpp 39.8KB、model_eval.cpp 66.3KB、model_infer.cpp 12.9KB。
- **ETL 8/8 完成（668.9s），63 物理桶全非空落盘**：buckets_train 63 目录全有数据、共 3.258GB / 916,403,496 训练库存 Token / 322.98 万 docs；buckets_val 252MB / 85.63M 验证 Token。schedule_train.tsv 56 个激活采样格，容量约束 IPFP（ref=12亿，max_epochs=6）精确保持 zh/en/other=55/40/5 与内容 30/20/15/10/10/10/5 边际（误差 5.55e-17）；batch_purity 确认每 batch 内 B 条全来自单一 (lang,content,sigma) 桶。
- **🔴 精确根因定位：StarCoder 代码几乎全丢（51 个 parquet_range TASK ERROR 全是 starcoder）**：fast_etl.py:606 bands 每项是 2 元组 (lo,hi)，第 613 行误写 bands[bi%3][2]（在 2 元组上取索引 2 必越界，本意是写 σ 档号 bi%3）。导致每个 starcoder 文件切第一段即抛 IndexError 整任务丢弃：8.63GB 代码库只入桶约 938 万 Token（zh 7.87M / en 1.51M / other 仅 1,690 Token，而 other/code 排程权重 0.0053 对应 12 亿预算下重复 3,781 遍）。修复：613 行改 bi % 3，只增量补跑 starcoder 任务。另 books 入桶偏薄（zh 5.64M / en 10.55M / other 2.70M，zh 需 23.3 epochs > 6 上限）。建议先跑 sxpl_train Gate/吞吐扫描不等数据，并行增量补 StarCoder。
- 模型实际训练 Token 数仍=0，20 亿为目标配比预算，11.5 研发目标未实测。空闲内存 19.40GB。

## [2027-01-01 04:30:26]
- **首轮吞吐 sweep 跑过并触发 OOM，主代理正在改 C++ 提速+防 OOM**：B=8 L512 seg2 ok（226.1ms，18,113 tok/s，VRAM 6.83GB），B=16 seg2 ok（404.5ms，20,252 tok/s，VRAM 12.82GB），BLAPO 稳定 1.78ms；seg4/8 超配触顶 19.98GB 后进程 FATAL OOM（04:24:43）。主代理正在改两处：① train_step/micro_step 几十次零散 D2H 合并为单次打包 D2H+复用缓冲；② Arena 按 StepOutput 峰值自校准、换配置先释放旧 arena 按空闲显存限额分配 + try/catch 防崩。
- **增量补丁 ETL 后台运行（PID 10980，6 worker）**：04:28:12 启动，w0/w1/w3 已 DONE，新增约 1.5-1.9 亿书籍 Token（无损追加设计，随后做 2B 规模/最多6 epochs/<3M 格归零容量 IPFP）。
- **🔴 抓到补丁脚本严重静默 bug（StarCoder 代码 100 个任务全被空跑跳过，repos=0）**：patch_etl.py:298 把 'starcoder_patch' 传给 make_parquet_tasks 的 schema 参数，而 fast_etl.py:797 硬编码 task['kind']='parquet_range'；patch_etl.py:83 只按 task['kind'] 分发，匹配不上 starcoder_patch 也匹配不上 books_full_patch 直接 return。铁证：所有 parquet_range 行 added_train_tok_M=0.0 elapsed=0s，已 DONE 的 w0/w1/w3 全部 repos=0，补丁只补了书籍没补代码！修法：生成 sc_tasks 后加 `for _t in sc_tasks: _t['kind']='starcoder_patch'`（或第 83 行按 schema 判断），注意重跑只跑 starcoder 任务避免书籍重复追加。另 <3M 格归零保护能防止 other/code(1690 tok) 3771 次过拟合，但需核对 code 列边际。
- 正式训练 Token 数仍=0，20 亿为目标配比，11.5 未达标。空闲内存 19.58GB，K 盘剩约 650GB。

## [2027-01-01 04:36:31]
- **显存泄漏真凶找到并修复**：memory.cpp 中 Arena::init/release 每次 BackendFactory::create(HIP) 新建 HipBackend（含 rocBLAS handle 工作区）从不 delete，扫配置泄漏十几套句柄导致显存从 7GB 涨到 14.6GB、arena cap 被压到 3.87GB（连 12MB 都分不出）。已改为进程级共享单 Backend，sxpl_train.exe 04:35:30 重编成功。sweep2（04:32:06）36 组配置已做到超配安全记 ok=0 不崩进程，最高吞吐 B=32 nch=16 L=512 seg=4 达 22,303 tok/s（734.6ms，BLAPO 1.84ms）。
- **内层计算瓶颈定位中**：吞吐随 n_chunks 严格线性（B=16 nch=4/8/16 约 103/201/402ms），有效算力仅约 2.4 TFLOPS，非 D2H/启动开销而是内层串行反向计算。主代理已跑 SXPL_NODE_PROF backward_profiled 逐算子剖析（prof_trace.log 04:35:41，inner_bwd 多块 16.8-40ms，acc_to_outer 0.2-21ms）与 lr_scan（最佳 lr=0.01，tail LM 10.045，diverged=0，2.9s）。
- **书籍补丁完成、StarCoder 专用补采真跑通**：patch_etl_done.json 训练库存从 9.164 亿升至 11.00 亿（zh/books 5.64M→31.28M，en/books 10.55M→144.95M，other/books 2.70M→26.40M；val 1.034 亿）。主代理确认我上轮报告的 kind/schema 错位 bug（实测代码质量通过率 188/201=93.5%），另写 patch_etl_code.py（PID 6368，04:34:03，8 worker 104 任务）后台运行——开跑 90s 已补约 2.4 亿+ 代码 Token（各 worker 28-33M，repos 2.3-5.5 万/人），仍在快速增长。注意旧 3M 一刀切阈值误伤了 other/structured(2.54M)，主代理已知会改按实际预算算 epochs；04:30 版 realized code 份额 0.0256 待代码入库后重算排程修复。
- 正式预训练 Token 仍=0（上述为吞吐/LR 试验探针），20 亿为目标配比，11.5 未达标。空闲内存 18.23GB。

## [2027-01-01 04:42:40]
- **数据侧圆满收官（04:39:25 manifest）**：训练库存 1,413,059,604（14.13亿 Token），验证库存 171,729,464（1.72亿），去重 GitHub 仓库 415,626 个。代码桶 en/code 1.51M→257.6M、zh/code 7.87M→44.6M、other/code 1,690→20.1M。语言边际精确 zh0.55/en0.40/other0.05，内容边际精确 30/20/15/10/10/10/5%！P2 1亿预算下各格 epoch 全在 0.015–0.49（<0.5遍，不靠刷重复凑比例）。首轮书籍偏薄原因查明为 chunk_doc 的 used>20 硬截断，已由补丁补全。末尾 write_sources_md 报 KeyError 仅影响文档生成（发生在排程/manifest 落盘之后，主代理已手动补好 DATA_SOURCES.md）。
- **速度真相实证：之前 22K tok/s 是异步队列计时假象**：sweep micro_step read_losses_flag=false 末尾不同步，ms_sum 只算 CPU 入队时间；run3 的 blapo=60-107ms 是替积压 GPU kernel 同步结账。改首尾各 synchronize() 后干净环境（CPU 无 ETL 抢占、GPU free 19.27GB）实测：nch=32 B=16 L=1024 seg=16 得 827.8ms/step、19,793 tok/s（fwd 216.6/bwd 825.8/BLAPO 2.01ms，lm=9.153）；nch=16 B=16 seg=16 得 846.6ms、9,676 tok/s（BLAPO 1.99ms）。结论：BLAPO 真实仍约 2ms 不慢，瓶颈在内层串行反向计算本身。
- **🔍 假 OOM 规律定位（sweep_clean_sxpl 24 组仅 seg=16 两组过）**：失败 arena 的 cap 只随 u=B*seg 变（u=32 cap=156.36MB、u=64 cap≈279MB、u=128 cap≈524.8MB、u=256 cap≈1016MB 刚好够过），斜率约 3.83MB/u 略小于实际消耗（差最后 3-33MB 尾部 tensor），明明 free_b=19.27GB 预算 15.42GB 也报 Arena OOM。建议该子池容量系数加 20-30% 余量或加 OOM 自动翻倍重试。
- 正式训练 Token 仍=0，20 亿为目标配比预算，11.5 未达标。空闲内存 18.47GB，GPU 当前无残留训练占用。

## [2027-01-01 04:48:58]
- **真同步吞吐峰值 23,003 tok/s**：sweep_clean_sxpl（04:47:31）29 组中 18 组 ok、11 组超预算预检安全跳过（零崩溃）。最佳 B=64 nch=16 L=512 seg=2 达 23,003 tok/s（1424.5ms，显存 12.11GB）；B=32/64 多组在 20.1k–22.9k tok/s。BLAPO 含影子权重刷新真同步实测 1.81–2.13ms，完全不慢。
- **显存泄漏根治 + ig 子池原因闭环**：free_b 每档稳定回 19.27GB。假 OOM 出在 inner_grad_（跨 chunk 共享、peak_ig 统计曾归零、按 3MB/u 只配了约 156MB），主代理已按 ia 同量级配足并改超预算提前跳过。
- **新追踪现象：特定 (B,seg,nch) 组合慢 6-13 倍（确定性复现）**：如 B=16 seg=4 在 nch=8 为 203.6ms（20.1k tok/s），nch=16 突跳到 2369.4ms（3457 tok/s），nch=32 又线性为 4717.8ms；B=32 seg=2 在 nch=8 为 383.9ms，nch=16 为 5163.5ms（3173 tok/s）。我对比两次独立进程发现这些慢耗时两次精确一致到 <0.1ms，排除随机抢占/降频，指向特定尺寸的 kernel occupancy/shared-mem 阈值或 O(N²) 分支。主代理正在查 GPU 频率与快慢配置对比。基线 baseline_self_attn（44.81M 参数，同 BLAPO）首组因基线池差 40MB 报 OOM，主代理正在修基线 logits 显存公式。
- 数据底盘稳定（14.13 亿库存、精确边际），正式训练 Token 仍=0，20 亿为目标配比，11.5 未达标。空闲内存 21.20GB。

## [2027-01-01 04:54:44]
- **速度慢配置谜团彻底破解：不是模型慢，是内层梯度池 ig 容量配小**！主代理从受控 OOM 精确反推出 ig 峰值严格随 B 线性：约 41.5 MB×B（实测成功运行 pk_ig B=16=729MB、B=32=1458MB，即 45.6MB/B，与 seg 无关）。e_ig 按 pk_ig*1.12（初值 47MB/B）+128MB 配足后，原先慢 6-13 倍的配置全部恢复高速：iso4 #1 B=16 nch=16 seg=4 从 2369ms→403.0ms（20,329 tok/s），#2 B=32 nch=16 seg=2 从 5163ms→733.5ms（22,336 tok/s）。iso4 通过配置全部在 20,329–23,012 tok/s（最高 B=64 nch=16 L512 seg2 为 23,012 tok/s、1424ms、VRAM 10.83GB），BLAPO 含影子刷新 1.81–1.89ms。
- **工具链全量重编通过**：sxpl_train.exe（04:52:56，含 SXPL_ARENA_BUDGET_GB 环境变量调预算与 e_ig 精确公式）、sxpl_eval.exe、sxpl_infer.exe（04:51:16）均 EXIT=0。查明 WDDM 异步回收显存需 1-2s（导致紧接的新进程误见 free_b=12.85GB），已在隔离进程间加 2s sleep；iso3 曾有一处字符串替换没匹配跑旧 32MB 二进制，iso4 已确认新代码生效。iso4 #6-11（B64seg4/B128/B256）因 req_total>10.92GB 预算预检 arena_configure_failed 安全跳过（干净 free_b 下提高 BUDGET_GB 并减小 seg 即可跑）。
- 下一步：跑同参数 44.81M 标准 Transformer 基线吞吐对比 → 定 batch/LR → 启动正式训练。数据库存稳定 14.13 亿，正式训练 Token 仍=0，20 亿为目标配比，11.5 未达标。空闲内存 20.58GB。

## [2027-01-01 05:00:55]
- **正式训练满速证据扎实：独立干净进程 B16→B128 全部 20.3K–23.0K tok/s**。arg_shared_fast 专测 B=64 nch=16 seg=1 得 22,722 tok/s（1442ms，VRAM 8.60GB）；arg_shared_slow 专测 B=128 nch=16 seg=1 得 22,774 tok/s（2878ms，VRAM 15.35GB）。而同进程连跑 14 组 arena 反复重建后的 sweep_final_sxpl 里 B=128 seg=1 掉到 8,133 tok/s（8058ms）。GPU Process Memory 计数器显示 Shared 分页占用全程 0 GB——排除 WDDM 显存溢出换页，证实慢是同进程反复多 GB hipMalloc/hipFree 重建后的状态退化（正式训练固定配置单进程常驻不受影响）。另查明 hipMemGetInfo 在 hipFree 后首次读返回陈旧值（12.85GB 隔几毫秒变 19.35GB），已加 hipDeviceSynchronize+双读 max 修正。BLAPO 全程 1.80–2.00ms。
- 基线 baseline_self_attn（44.81M，同 BLAPO）吞吐尚未测出：sweep_final_base 首组 B=16 L512 池 2.5218GB 差最后 8MB OOM（主因 V=24000 logits 张量及其梯度）。主代理正在按精确 logits 公式配基线分池，随后测基线吞吐并定 SXPL 正式训练档（B=64 nch=16 seg=1/2 约 22.8–23K tok/s）开正式训练。
- 估算参考：按 23K tok/s，P2 1亿 Token 约 72 分钟、20亿目标预算约 24 小时（纯时间估算非已训）。PROGRESS.md 已 1.5h 未更新（仍 03:35:36），已在简报提醒主代理补记。正式训练 Token 仍=0，11.5 未达标。空闲内存约 20.85GB，GPU 已空闲。

## [2027-01-01 05:07:50]
- **主代理 05:07 权威里程碑同步入库**：数据定稿严禁重跑追加（训练打包 14.13亿 Token / 验证 1.72亿，语言精确 55/40/5、内容精确 30/20/15/10/10/10/5，P2 1亿各格 epoch 0.0155–0.4947；代码 415,626 GitHub 去重仓库；中文书 418 本；5% 结构化 711,501 条来源占比 program .2688 / natural_extract .2024 / manual .3079 / real_kg .2208，OOD 13,999 条零泄漏审计通过；DATA_SOURCES.md 已由主代理重写 36,058 字符）。P0 19/19 PASS，.sxw diff=0，SXPL 44,203,377 vs 基线 44,809,728（4层12头d=768），全用 BLAPO 25261214。
- **BLAPO 严格同步计时稳定 1.80–2.00ms（<0.2%）证实用户判断**，4 个底层 bug 闭环（Backend 泄漏→共享单例 free_b 回 19.3GB；sweep 异步假吞吐→三点同步；peak_ig 被 reset 清零→跨 chunk 峰值记录 pk_ig≈45.6MB*B、pk_ia≈20.86MB*(B*seg)；hipMemGetInfo 陈旧值→同步双读 max）。SXPL 干净独立进程甜区 B=64 nch=16 seg=1 达 23,020 tok/s（VRAM 8.60GB），B=128 seg=1 22,940，支持原生梯度累加 a 等效 B=128/256 不掉吞吐。基线纯 LM 达 122,941 tok/s（B16 L256）/102,396 tok/s（B8 L512）快约 5 倍属架构单 token FLOPs 差异（SXPL sx_wide=2048, prop_iters=4 每 token 约 1 GFLOP 级）。
- **基线 loss_lm 上报漏除 valid（本代理独立核实 kernel 源码）**：loss_sum 未乘 inv_count（梯度缩放正确），34756≈4096*8.49 正常初始 CE；若不修会触发 1e4/50 发散阈值跳过全部 BLAPO 更新，主代理正在改 baselines.cpp 上报均值不动梯度。
- **🚨 关键预警：主代理以为正在跑的 SXPL LR 扫描 PID 20160 已于 05:06:50–05:07:07 静默退出**（lr_scan_results.json 0B、out.log 仅 162B 两行初始化、err.log 0B、shared_init.sxw 05:05:49 后进程消失，约第40–55步附近）。stdout 块缓冲吞掉了崩溃前 printf 日志。已在 LATEST.md 顶部标红提醒主代理查 step~50 验证/周期存档路径并加 fflush(stdout) 重跑，当前 GPU 与 sxpl_train.exe 均空闲可重编。正式训练 Token 仍=0（20亿为目标预算，P2 计划先 50M–100M 验证 + RegMix struct_mult 对照），11.5 未达标。

## [2027-01-01 05:13:48]
- **后台跨会话长跑存活验证 100% 成功（关键工程里程碑）**：bg_survive_test（PID 16740，Start-Process 起 15 步 mode=train）父 PowerShell 退出后仍存活跑完 [TRAIN DONE]，生成 train_done.json（run_tokens=491,520，nan_skips=0，speed_alert_count=0）与 ckpt/final.sxw。B=64 L=512 seg=1 实测 loader 精确 lang=[0.55,0.40,0.05] struct=0.05，eff_tok/step=32,768，wall_tok/s 22,914–22,995、BLAPO 1.84ms、VRAM 8.60GB；LM 10.0842→9.8381，step15 验证 val_lm_ce=9.7822、val_ppl=17,714.7（低于随机 PPL 24,000）。
- **LR 扫描进展**：前台 lr_scan_c1（60步×lr 0.002/0.005）EXIT=0，tail_mean_lm 分别 9.869 / 9.540（lr=0.005 更优，last_lm 9.478 min 9.350）。证实模型本身几十步不崩，早先 PID 20160 死因为特定后台启动/异常路径（未走末尾 std::exception catch 与 fflush）。当前新一轮 lr_scan_c2（PID 13344，05:12:49 起）状态：ALIVE (CPU=58.8s, WS=234MB)。
- **PROGRESS.md 已于 05:08 刷新**：补全 14.13 亿配比数据、4 个速度 bug 闭环、23K tok/s、流形固定状态容量 794,112 bytes/序列（~0.794MB，与上下文长度无关）等规格。baselines.cpp 已在 05:07:09 改好 loss_lm 除以 valid（待统一重编进 sxpl_train.exe）。
- 口径精确化：正式 P2 预训练未启动（正式 P2 Token=0），20 亿为目标预算；但工程验证与 LR 扫描已真实更新权重消耗 Token（bg_survive_test 0.49M + lr_scan_c1 3.93M，各 LR 候选均从共享初始快照重载不跨分支累加）。11.5 仍为未达标研发目标。

## [2027-01-01 05:19:31]
- **LR 扫描 6/8 档完成且全部零发散（前台分批策略 100% 稳定，每档 60 步约 86.6s）**：从共享 shared_init.sxw 起跑（各分支只训 60 步=196.6 万 Token 不累加）。tail_mean_lm：0.002→9.869，0.005→9.540，0.01→8.858，0.02→8.488（min 7.897），0.04→8.473（当前最佳，min 7.513），0.08→8.585（单步 min 7.427 但均值回升，甜区在 0.02–0.04）。last_lm 在 0.02/0.04 已降到 8.76/8.74（初始 10.084）。最后两档 0.15、0.3（lr_scan_c4 PID 11436）05:19:05 开跑，预计 05:22 出结果。
- 观察项：部分日志 loss_ast/loss_cons 为 0（lm/rec/stab 正常下降），主代理正在查 stage_lw_by_name 阶段损失权重表确认正式训练五损失配比设置。正式 P2 预训练 Token 仍=0（20亿为目标预算，P2 先 50M–100M），11.5 研发目标未达标。下一动作：定 LR→重编含基线 loss 均值修复→基线 LR 扫描→启动 P2 正式训练与基线/RegMix 对照。

## [2027-01-01 05:25:18]
- **🎉 SXPL BLAPO LR 扫描全部完成并选定正式 lr=0.04**：共测 9 个 LR 点（各从 shared_init.sxw 独立起跑，单支 60 步=196.6 万 Token）。tail_mean_lm：0.002→9.869，0.005→9.540，0.01→8.858，0.02→8.488，0.03→8.485，**0.04→8.473（最佳选定）**，0.08→8.585，0.15→8.759，0.3→10.508（last 反弹至 9.499 过冲失稳）。甜区平台 0.02–0.04 非常平坦。
- sxpl_train.exe 于 05:24:06 重编纳入基线 loss_lm/valid 均值修复。主代理查到 val_batches 默认=6 只测前 6 个中文通用验证桶（偏窄），计划设为全量验证排程条目（schedule_val.tsv 非注释 20 条，run_val 固定种子）。stage_lw_by_name 位于 tools/common/sxpl_tool_common.hpp:527。
- **当前卡点（05:24:47 GPU 空闲）**：基线 L=512 公平对比 LR 扫描（计划 B=16,a=4 → 32,768 Token/步 与 SXPL 严格同预算，网格 0.005–0.3 八档）第一发即 EXIT=2 失败：arena_configure_failed（act 7603+grad 8038=15.27GB > budget 14.32GB）及内部 2GB cap Arena OOM。已在简报中提示可用已验证跑通的 B=8,L=512（102,396 tok/s）配 a=8 保持同样 32,768 Token/步。
- 正式 P2 Token 仍=0（20亿为目标配比预算），11.5 研发目标未实测达标。

## [2027-01-01 05:31:16]
- **重大破案：此前后台 lr_scan（PID 20160）无声死亡根因确认非后台机制，而是 >60 步区间的 0xC0000005（-1073741819 访问违例）硬崩溃！** 证据：主代理跑基线 200 步 lr_scan（0.006 档）在 60–200 步间退出码 -1073741819 崩溃，res.json 0B（05:28:27）；而所有 <=60 步的 lr_scan（含前台/后台 15+ 分支）全部 EXIT=0。主代理正查崩溃模块（Windows Application Error 日志未收录）。
- **基线 BLAPO LR 扫描（60步）完成**：Arena 预算检查 bug（旧 3GB arena 未释放先查 free_b 导致自卡退回默认 2GB arena）已修，基线 L=512 B=16 吞吐 117,135 tok/s（BLAPO 1.78ms，lm_probe 均值 8.856 修复生效）。每步 32,768 Token（B=16,a=4）与 SXPL 严格相等：tail_mean 0.005→8.047, 0.01→7.941（甜区最佳，比 SXPL 0.04 更低更窄）, 0.02→8.056, 0.03→8.143, 0.05→8.288, 0.08→8.176, 0.15→8.447, 0.3→9.069。细测发现 0.008 在第 49 步突然 -nan 发散（diverged=1），0.012→7.998。主代理因此谨慎拒绝直接用 60 步临界 LR 跑长训。
- **train_180_verify 正在跑**：SXPL train 模式 180 步验证（PID 3688，05:29:33 启动，lr=0.04 余弦，预计 05:34 左右完成），截至 05:30:41 到 step 46/180、lm_win=8.586、22,761 tok/s、BLAPO 1.82ms、nan_skips=0——将直接验证 train 主循环跨 step 60 是否也触发 0xC0000005。
- **五损失权重表查明**（sxpl4d_model.hpp:26-28）：warmup={1,0,0,0,0.1}（故早期 loss_ast/cons=0 为设计如此非 bug），struct={1,0.1,0.05,0.05,0.1}，joint={1,0.2,0.1,0.1,0.1} 五损失全开。
- 正式 P2 预训练 Token 仍=0（20亿为目标预算），11.5 研发目标未达标。

## [2027-01-01 05:37:23]
- **崩点精确锁定到 BLAPO 段（train 模式同样会崩，步数不固定，退出码 0xC0000409 __fastfail）**：
  - train_180_verify（SXPL train 模式，lr=0.04）顺利跑完 step 60 验证——**真实 val_lm_ce=8.54316、val_ppl=5,131.52（对比随机 PPL 24,000 降了约 4.7 倍，15 步时为 17,715）、struct_val_ast_top1=0.0816**——但随后在 step 61 于 05:31:10 无声死亡（无 train_done.json，约消耗 200 万 Token）。
  - 带 [DBG-SYNC] 逐步 GPU 同步打印的 test_largeine 在 step 56 死亡：日志最后一行停在 step=56 BLAPO step kernel DONE, entering refresh_bf16_shadows，证明该步前反向已完成，崩点在 BLAPO kernel 尾部/影子权重刷新附近。LargeINE 与 Small 两条 BLAPO 路径均崩，故障在二者共享的描述符 I/X/H/F 或 S_partial 工作区/分组参数层。
  - 崩溃码出现 0xC0000409（__fastfail 绕过 SEH 和 WER），导致 Application 和 System 事件日志（含 AMD amdkmdag/TDR 驱动超时记录）完全查不到错误——排除显卡 TDR 超时，指向主机/内核安全检查或内存写坏后的快速失败。
- 源码审计线索（只读 blapo_ffi.cpp / r4_blapo.py）：PROVENANCE.md 要求小参数打包块长 >=1024（本地 blapo.cpp 对 1D 传 k_override=1024，正核对 norm/bias 打包填充）；blapo_ffi.cpp:1198 注释自述 S_partial 在 exclusive 模式下可能越界覆盖后随张量导致 rgroup NaN（_excl = blapo_grid(total_blocks)==W）；共享内存 sm[5][256] 硬编码 5 组。主代理正编写原生 CreateProcess 调试器（StackWalk64+SymFromAddr+llvm-symbolizer）抓 0xC0000409 第一现场调用栈。
- 当前 GPU 空闲，正式 P2 Token 仍=0（20亿为目标配比预算），11.5 研发目标未达标。坚持只用 BLAPO 25261214 不回退 ADA，不动只读 SNOR-optimizer 目录。

## [2027-01-01 05:43:14]
- **🎯 无声秒杀机制彻底破案（自研 mini_dbg.exe 原生调试器抓栈实锤）**：进程并非被外部杀死或显卡 TDR——真实异常链为：①第一异常：SXPLModel::train_step 内调用 HipBackend::copy_h2d（hipMemcpyAsync 或 hipStreamSynchronize）返回 HIP 错误 → HIP_CHECK 抛出 std::runtime_error；②栈展开（__FrameHandler3::FrameUnwindToState）途中执行局部 RAII 析构（RawGuard / FreeGuard → free_raw → hipFree）**再次抛出异常**（hip_backend.cpp:73 的 free_raw 用了会 throw 的 HIP_CHECK）→ C++ 析构默认 noexcept 触发 **std::terminate → abort → __fastfail(0xC0000409)**，在抵达 main 的 catch 之前秒杀进程（解释了无 [FATAL]、无 stdout flush、无 Windows WER 日志；部分情况内存已坏则表现为 0xC0000005）。
- 关键定位事实：第一异常点在 **train_step 内部**（+0x8dcc，候选 pit/pjt copy_h2d 或 idt/act_idx copy_h2d，非外部 db.upload），崩溃步数每次不同（23、56、61、87），属特定条件触发而非固定步数。
- 高嫌疑点（主代理核查中）：train_step 第 987 行 FreeGuard 对 {dlog_buf.ptr, loss_f.ptr, pred_t.ptr} 直接调 free_raw(hipFree)，需核实这三个指针是否是 arena 子分配而非 hipMalloc 独立分配（若把 arena 子块指针传给 hipFree 必报 hipErrorInvalidValue），以及第 341 行手动 free_raw 与析构是否重复释放。下一步用 mini_dbg 读取 std::runtime_error 的 what() 错误字符串确认第一层 HIP 错误名。
- 好消息：dbg_mini（stage_lw=joint）跑到 step 76 时 loss_lm_win 已降到 8.2266、top1_lm=0.0419，速度 22,605 tok/s、BLAPO 2.17ms、nan_skips=0；顺带观察 joint 下 status 里 loss_ast/loss_cons 仍显示 0 待后续确认。正式 P2 Token 仍=0，11.5 研发目标未达标。

## [2027-01-01 05:49:03]
- **🎉🎉 终极根因 100% 实锤并修复：cons.u16 对数单位换算漏乘 sizeof(uint16_t)=2！** 原 PhysicalBucket 把每对 2×512 个 uint16（2048 字节/对）按 bytes/1024 计算 n_pairs，导致对数虚大 2 倍。全库仅 10 个桶有 cons 对（c=5 对话 1 桶 + c=6 结构化 9 桶，如 0,5,0 真实 1098 对 vs 错误 2196 对；0,6,0 真实 181484 对 vs 错误 362968 对，全部与 schedule_train.tsv 和文件字节数核实吻合）。一旦采样命中这些桶（use_cons 分支），rng()%n_pairs 有 >50% 概率抽出 mmap 末尾之外的“幽灵对”：越界落未映射页→model_train.cpp:245 put_row 宿主 CPU 段错误 0xC0000005（mini_dbg_train3.log 精确抓到）；落相邻映射页→读出高达 65535 的垃圾 token ID 超词表 24000→GPU 内核越界污染 HIP 流上下文→后续 copy_h2d 同步抛异常 + 析构 free_raw 二次抛异常→0xC0000409 fastfail 秒杀！完美解释了步数漂移（23/49/56/61/87）、train/lr_scan/基线全中招、BLAPO 各路径均“崩”的假象——BLAPO 本身完全清白（1.8–2.5ms/步稳定，60 步验证 PPL 从 24000 降到 5131.5）。
- 额外抓到 build.ps1 头依赖扫描漏 tools/ 目录导致改 hpp 不重编旧 .obj 的坑：已修 build.ps1 依赖目录并强删 7 个核心 .obj 干净重编，sxpl_train.exe（05:47:56）、sxpl_eval.exe / sxpl_infer.exe（05:48:07）全部 rc=0 重编成功（且带 PDB）。三层加固：①n_pairs=/2048 + 越界兜底；②free_raw 永不抛异常；③train 微批循环外显式 try/catch 明文打印 HIP 错误。
- 当前修复验证跑 verify_cons_fix_150（PID 21220，05:48:19 启动，150 步≈491.5 万 Token）正在 GPU 上运行（8.74GB 显存），预计约 05:52 完成。正式 P2 Token 仍=0（20亿为目标配比预算），11.5 研发目标未达标。

## [2027-01-01 05:53:37]（收到主代理权威状态同步，并以现场实测核准）
- **SXPL 150 步修复压测（verify_cons_fix_150）100% 满分通过**：05:48:19–05:52:05 完整跑完，EXIT=0，train_done.json done:true、steps_run=150、tokens_trained_total=4,915,200、nan_skips=0、speed_alert_count=0，ckpt/final.sxw 已保存。20 个验证桶完整验证：val_lm_ce 从初始 ~10.08 降到 step 75 的 8.4878（val_ppl=4855.27）再到 step 150 的 8.42576（val_ppl=4563.12，比随机 PPL 24000 降约 5.3 倍）；struct_val_ast_top1 从 0.0396 升至 0.0420。稳态吞吐 22,500–22,960 tok/s、BLAPO 1.82–2.16ms、显存稳定 8.60GB。
- 崩溃根因已由主代理正式归档为 cons.u16 对数 bytes/1024 漏乘 sizeof(uint16_t)（n_pairs 虚大 2 倍）+ 幽灵对越界触发 CPU 段错误或 GPU 垃圾 token 污染上下文 + free_raw 二次抛异常触发 0xC0000409 fastfail。五项修复（n_pairs=/2048、micro_step 空桶安全跳过及末位 label=-1 防跨句、free_raw 不抛异常、train try/catch 明文报错、build.ps1 纳入 tools 依赖重编全部 3 个 exe）已全部生效。BLAPO 完全清白，全程 ~1.8ms。
- **当前最新现场（系统实测时钟 05:53:10）**：SXPL 压测已交棒，基线正在跑 lr=0.01（余弦至 0.0088）200 步稳定性验证 baseline_lr001_verify（PID 3208，05:52:59 启动），step 26 时 lm_win=8.295、显存 16.62GB、BLAPO 1.81ms，墙钟平均约 10.9 万 tok/s，预计约 05:54 完成。**正式 P2 首阶段（100M Token，纯 BLAPO lr=0.04）由主代理在基线验证后立刻启动**，主代理稍后将发确切 out_dir 和 PID。严格口径：正式 P2 Token 截至本简报仍为 0/刚起步，不编造百分比；20 亿为目标混合配比而非已训 Token；压测与 LR 扫描 Token 全部归为工程验证消耗；11.5 研发目标未实测达标。

## [2027-01-01 06:00:05]
- 基线 200 步随机桶验证 baseline_lr001_verify 满分跑完（05:52:59–05:54:03，6,553,600 Token、nan_skips=0、EXIT=0，crash 修复对基线同样有效）；验证 CE 在 step 100（8.0723, PPL 3204.6）至 step 200（8.1492, PPL 3460.5）徘徊。struct_val_ast_top1=-1 为基线无 AST 头的正常哨兵值。
- **重大架构健康发现（固定单批过拟合对照 overfit_fixed=1）**：
  - 基线 overfit_base_001（lr=0.01，150 步，1.23M Token）：LM 10.22→0.90、top1 82.7%（status 末窗口 1.497/68.0%）——证明标签对齐、CE、梯度回传和 BLAPO 优化器 100% 健康。
  - **SXPL overfit_sxpl_004（lr=0.04，110 步，3,604,480 Token，正常 TRAIN DONE）**：LM 从 10.084 降到约 7.43 后卡死，**top1 从 step 11 到 step 110 恒等于 0.0562134 一丝不变**！
- **本监控独立验算实锤**：1842/32768 = 0.0562133789，精确四舍五入即 0.0562134！说明 SXPL 在固定 batch 的 32,768 个位置上**每个位置都预测同一个恒定 token ID，100 步零翻转**，7.43 的 loss 只是背下了 unigram 单字频率分布（熵 ~7.4、最高频词概率 5.6%）——上下文盲（context-blind unigram 平台）。这也解释了随机训练 LM 在 8.4 附近打转的现象。
- 只读源码线索（compute_slp_logits, sxpl4d_model.cpp:264-285）：q_lm 经 w_slp_out(带 bias b_slp_out)+双重 rmsnorm 后乘 0.08 再乘绑定 w_emb。提出“b_slp_out 公共偏置在 rmsnorm 下导致 q_lm 方向坍缩 + scale 0.08 压制上下文梯度/绑定嵌入更新”机制假说；tape 拓扑上 H_prev 与 v_t_c 均连通未 detach（Var(H_cur_t, pH_outer)）。建议主代理一行诊断 q_lm 跨位置余弦相似度与 b_slp_out/特征范数比。正式 P2 因此主动暂缓（正式 P2 Token 仍=0），先打通上下文学习信号再烧预算，非常明智。

## [2027-01-01 06:06:42]
- 第一处乘数 bug 修复：compute_slp_logits 中 `scale(q_lm, 0.08f)`（对比温度 tau 误乘，比基线无缩放 `linear(hf, w_emb)` 小 12.5 倍）改为可配环境变量 `SXPL_LOGIT_SCALE` 默认 1.0，06:01:42 重编。固定批复测 overfit_sxpl_ls1（lr=0.04, 120 步, 393.2 万 Token 正常完成）：top1 不再死锁 0.0562（在 0.0403–0.0629 波动），最低单步 LM 降到 7.024（step 101），但 lr=0.04 出现过冲（step31 lm 冲至 ~10.0），整体仍在 7.0–7.7 平台。ga_sxpl 梯度审计显示 w_slp_q grms=5.2e-6、w_slp_in grms=2.2e-4 非零但偏小。
- **重大接线断线实锤（本监控独立只读 sxpl4d_model.cpp 核实）**：seg_chunks=1 时（n_segs=16 每段仅 1 chunk），①第 728/739-744 行 seg>0 时 pH_outer 保持 -1；②第 781 行 logits_c 在 carry 更新（831-832 行）之前计算，只读旧 H_{c-1} 不读本块 bH(H_c)；③recover CE（811 行）也复用同一个 logits_c；④每段末（852 行）就 backward 并在段尾（917-924 行）copy_d2d 到 carry_H detach。结果：seg_chunks=1 下跨 chunk 的 LM/recover 梯度 100% 为 0，本块 bH 只被 stable_mean_sq（权重 0.1 的均值收缩正则）引用（bP/bZ 桥接回调根本不被触发），内层流形传播网络（prop_iters=4, sx_wide=2048）从未收到任何 LM 梯度！唯一活的上下文通路 ev.v_t 只来自当前 32-token 块的 dwconv(k=4)+块内 causal_scan（跨块扫描状态不传），导致模型只能学局部/unigram/bigram，精准解释 7.43 loss 与 5.62% top1 平台。
- 已给出零代码改动立验方案：设 seg_chunks=n_chunks=16（n_segs=1 全序列精确 BPTT、无段间 detach），配 B=16,a=2（等效 32,768 Token/步不变，pk_ia 约 5.3GB 可装下，避开 B=64,seg=16 的 ~21.4GB）跑 overfit_fixed=1 验证 LM 能否持续降到 3–4 以下。正式 P2 Token 仍=0，11.5 未达标。

## [2027-01-01 06:12:22]
- **🎉 SXPL 走出 unigram 平台，固定批过拟合反超基线！** 三因素联合打通：①SXPL_LOGIT_SCALE 从错误的 0.08 改为默认 1.0（消除 12.5 倍 logit 压缩）；②stage_lw=warmup 纯 LM（关闭在同一份 logits_c 上叠梯度的 recover 损失，joint 下 rec 与 lm 同步震荡互搏是主因之一）；③LR 从 0.04 降到 0.01（logit 尺度放大 12.5 倍后 0.04 过冲导致 loss 弹到 10.0）。
- 实测数据：warmup 纯 LM lr=0.005 60 步 LM 5.31/top1 20.5%；lr=0.01 60 步 LM 4.90/top1 22.8%；**lr=0.01 200 步跑到 step 141 时窗口 LM 已降到 0.4346、top1_lm 达 91.19%**（超过基线固定批 0.90/82.7%），吞吐 22,939 tok/s、BLAPO 2.02ms、显存 8.60GB、零 nan/告警，预计约 06:13:20 跑完（ov_warm_lr001_200，PID 21220）。
- 跨块 BPTT 核查结论（主代理确认）：单次 train_step 内通过 bH 桥 + run_bridge_once 的 acc(pH_outer, iag->nodes[0..3].grad) 正确接通，段间 carry detach 属于有意的 T-BPTT 截断设计；seg_chunks=1 意味着 T-BPTT 窗口为 32 token，后续长程结构任务可对比更大 seg_chunks。
- 正式 P2 仍未启动（Token=0，20 亿为目标混合配比预算，11.5 研发目标未达标；固定批 91% top1 属于单批背熟能力验证，不能当开放集泛化成绩）。下一步：随机桶纯 LM lr=0.01 验证泛化下降→立即启动正式 P2 首阶段 100M Token。

## [2027-01-01 06:18:05]
- **双喜临门，模型学习链彻底打通并展现强泛化**：
  1. ov_warm_lr001_200（固定批纯 LM warmup、lr=0.01、logit_scale=1.0）06:13:19 满分收官（200 步、6,553,600 Token、nan_skips=0、ckpt/final.sxw）：**最终窗口 LM = 0.05396 nats，top1 = 98.62%**（大幅优于基线固定批 0.90/82.7%），吞吐稳定 ~22,780 tok/s、BLAPO ~1.83–2.13ms。
  2. **随机 60 桶真实语料试点 p2_pilot_warm_150**（150 步、4,915,200 Token、warmup 纯 LM、lr=0.008 余弦）：20 个完整验证桶实测 val_lm_ce 从 ~10.08 降至 step 75 的 8.08715（PPL 3252.39）再到 step 150 的 **7.99102（val_ppl=2,954.3）**，验证 top1 升至 0.03497；即便 warmup 下 AST 权重为 0，struct_val_ast_top1 也自发升至 **0.14685**。对比旧 0.08/joint 配置同 150 步预算（PPL 4563），验证 PPL 暴降 35.3%！吞吐 23,080 tok/s、BLAPO 1.89ms、显存 8.60GB、零 NaN。
  3. sxpl_eval.exe 与 sxpl_infer.exe 已于 06:13:25 重编带上相同 SXPL_LOGIT_SCALE 逻辑，train/eval/infer 三端口径一致。
- 源码观察（供后续 recover/joint 课程参考）：model_train.cpp:258-265 put_row 在掩码概率命中时原地改写输入 t[dst]=4（mask ID）并把原 token 写入 r[dst]，未命中处 r 保持与 l（LM target）相同，导致 recover 与 LM 目标高度重合且在相同 logits_c 上叠梯度并共享受损输入——后续进 joint 前需优化 recover 权重或独立视图。
- 正式 P2（100M Token 首阶段）处于即将启动节点（正式 P2 Token 仍=0，不混入试点 Token；20 亿为目标混合配比预算，11.5 研发目标未达标）。预计正式 P2 一旦启动约 72 分钟跑完 100M Token（按 23K tok/s 估算）。

## [2027-01-01 06:23:53]
- 数据调度改进（落实用户分场景/σ 分组不混池铁律）：主代理发现 pick_bucket 每 1.4 秒跨桶轮换导致步间分布剧烈跳变、单步 loss 因桶间天然熵差异在 7.8–9.5 乱跳掩盖学习曲线，新增 `fix_bucket`（固定桶）与 `bucket_persist`（按分组桶驻留连续训练 N 步再切组）参数（代码已编译进新二进制）。
- 确认 σ 含义：σ=0 短局部场景（<450 字符）、σ=1 中跨距（450–1150）、σ=2 长跨距（≥1150），recover 遮蔽率绑定为 0.08/0.15/0.22（即 put_row 中的 pm）；短文档桶随机 512 窗口跨多篇短文档也推高初始 CE。
- **单桶对照 S1_sxpl_fixB22 完成**（fix_bucket=22 英文通用 σ=1，lr=0.01，warmup 纯 LM，180 步 = 5,898,240 Token，06:23:32 done:true，0 NaN）：本桶训练窗口 LM 降到 **6.566**（top1 8.15%），但跨语言 20 桶混合验证 val_lm_ce=8.9166（val_ppl=7454.5，step 90 为 8597.4）——说明纯英文单桶导致多语言偏科（对比混合 60 桶 150 步的 val_ppl=2954）。支持采用“分组块驻留但组间保持均衡配比”的 bucket_persist 策略做正式 P2。
- 当前 GPU 短暂空闲，主代理正排 SXPL vs 基线“同桶同 Token（32,768 Token/步）同 lr=0.01”约 300 步干净对照及 bucket_persist 混合配比验证，随后启动正式 P2 100M Token。正式 P2 Token 仍=0，11.5 研发目标未达标。

## [2027-01-01 06:24:36]（收到主代理权威状态同步 + 现场队列实测）
- 主代理正式确认双层问题已闭环：①cons.u16 对数越界+free_raw 二次异常崩溃已根治，train/eval/infer 长程 0 崩溃；②卡 unigram 瓶颈破案为 compute_slp_logits 的 scale(q_lm,0.08)（logit 比基线小 12.5 倍）+ lr=0.04 过冲 + joint 早期辅助目标干扰。SXPL_LOGIT_SCALE 默认已改 1.0 且三个 exe 全部重编一致；P2 基础预训练按 §12.2 以纯 LM（stage_lw=warmup）为主、lr 选 0.008–0.01。固定批 SXPL 200 步 CE 10.24→0.054、top1 98.6%（step 111 已 1.05），优于基线 0.90/82.7%。
- 当前正跑后台 A/B 诊断队列（PID 2000，runs/diag_queue_status.txt，截至 06:24:20 正在跑 qtp_sxpl_B64_seg4，首项 qtp_sxpl_B64_seg1 15 步已完成 pure_tok/s=21,994）：
  - qtp_sxpl 吞吐矩阵（seg ∈ {1,4,8,16} × B=64/128，回应按最优吞吐选 B）；
  - S2_base_fixB22 基线同桶对照；
  - S3_sxpl_persist20_warm / S4_sxpl_persist20_joint / S5_sxpl_persist45_warm 分组块驻留（bucket_persist=20/45）对照，严格保持每 micro-batch 单桶纯净、按场景/σ 分组驻留，测试减少跨 60 桶高频跳变对验证 CE 的改善。
- 正式 P2 预训练截至本简报 Token 仍 = 0；主代理预计 15–20 分钟诊断队列出结果后选定 B/seg/bucket_persist/lr/阶段权重，以脱离对话独立进程启动正式 P2（首阶段 100M Token 起步按验证扩训），随后发确切 out_dir/PID/速率/ETA。20 亿为目标混合配比规模（当前数据打包 14.13 亿库存非已训），11.5 研发目标未达标。

## [2027-01-01 06:30:54]
- **诊断队列中段状态与新异常**：
  - 吞吐矩阵 qtp 测完：B=64,seg=1（wall ~22,494 tok/s，VRAM 8.60GB）为最优甜区；B=64,seg=4（wall ~22,673 tok/s 零提速但显存翻倍到 16.27GB）；B=128,seg=1（wall ~22,439–23,001 tok/s，VRAM 15.35GB）；B64 seg8/16 及 B128 seg4/8 全部 size_sx_arenas 超限失败（req 24.98–49.67GB > 16.50GB）。seg 加大只涨显存不涨吞吐。
  - S2_base_fixB22 基线对照 1 秒失败未训练：队列误传 B=64 导致基线 arena 需求 61.6GB > 17.19GB 预算（L=512 基线应传 B=16, a=4，实测 117K tok/s）。
  - **S3_sxpl_persist20_warm 与 S4_sxpl_persist20_joint 双双在 step 76 之后、step 90 第一次验证之前退出**（train_done 无、val_log 0B、console 无 [FATAL] 或 try/catch 文本），Windows System 日志无 TDR/驱动报错、LiveKernelReports 无 dump。关键：二者同为默认 seed=20261214 + bucket_persist=20，桶访问序列相同，step 61 同现反常高 LM 尖峰（10.34 / 11.19 > ln(24000)=10.09），并死在同一 step 77–89 窗口——高度确定性地可复现！已向主代理强烈建议用 mini_dbg 包 S3 命令直接抓第一现场 PDB 行号，或打印 step 77–90 每步 entry_idx 判断是特定桶数据问题还是 step90 run_val 问题。
  - S5_sxpl_persist45_warm（PID 3668，06:29:46 启动）正在跑，桶序列已错开，可作对照。队列主进程 PID 2000 存活。
- 正式 P2 预训练尚未启动（正式 P2 Token = 0；20 亿为目标混合配比预算，14.13 亿为数据库存打包量；11.5 研发目标未实测达标）。

## [2027-01-01 06:37:12]
- **S3/S4 神秘退出根因实锤并修复（mini_dbg 立功）**：mini_dbg_S3.log 抓到 0xC0000005 读违例，fault addr=0xffffffffffffffff，崩在 Engine::micro_step（model_train.cpp:202，由 model_train.cpp:649 验证 lambda 在 step 90 调用）。原因是新增 bucket_persist 分支未区分训练/验证 loader，把训练桶索引（21/22）用到只有 20 条的 val_loader.entries 上越界，野 pb 解引用 -1；硬件 SEH 所以 catch(std::exception) 抓不住、无 [FATAL]。已修：验证用 val_loader.fixed_entry_idx 显式轮询，persist/fix_bucket 仅限 train_loader_ref==&loader 且双校验 entries.size()，已重编。
- S5 在 06:30:10 于 step 16 后停止系主代理主动停旧队列腾 GPU 给 mini_dbg 复现，非新崩溃。
- 修正版队列 2（diag_ab_queue2.ps1，PID 19896）于 06:34:04 启动，6 项同预算（32,768 Token/步，180 步）对照：S6(rr1,joint)、S7(rr1,warmup)、S3b(persist20,joint)、S4b(persist20,warmup)、B6 基线(B=16,a=4,rr1)、B3 基线(persist20)。当前 S6（PID 18616）已过 step 90 验证（val_lm_ce=8.69267, PPL=5959.1）推进至 step 106，BLAPO 1.85ms，0 NaN。估算全队列约 06:55–07:00 完成，随后选定参数启动正式 P2（100M Token 首阶段）。
- 吞吐矩阵结论定稿：SXPL 最佳 B=64, seg=1（~22.5K–23K tok/s，VRAM 8.60GB），加大 seg 只涨显存不涨吞吐。
- 来源诚实口径补充：红楼梦正本未入桶（入桶为续书《補紅樓夢》gid 25202），三国(23950)/水浒(23863)/西游(23962)正本均入桶；DATA_SOURCES.md 已由主代理精修至 38,924 字符（本代理只读未改）。
- 正式 P2 预训练 Token 仍为 0（当前均为诊断验证；20 亿为目标配比预算，14.13 亿为数据库存打包量）。

## [2027-01-01 06:37:38]
- 收到主代理官方事实同步并逐条核实一致：旧队列 1（PID 2000）与 S5 已彻底停止（实测进程列表无 PID 2000），`runs/diag_queue_status.txt` 作废；当前唯一训练诊断队列是队列 2（PID 19896，`runs/diag_queue2_status.txt` 追加写）。选桶优先级 ① fixed_entry_idx → ② train_loader_ref==&loader 时 fix_bucket/bucket_persist → ③ pick_bucket()，run_val 加 ms.finite 保护。
- S6_sxpl_rr1_joint_lr001 现场刷新至 step 121/180（tokens 3,964,928，loss_lm_win 8.879，blapo 1.81ms，nan_skips=0，ETA ~88s），已过 step 90 验证（val_lm_ce=8.69267, PPL=5959.1）。正式 P2 尚未启动（Token=0）。继续 300 秒不间断汇报。

## [2027-01-01 06:43:16]
- 队列 2 前两项实测出方向性结论：
  - S6_sxpl_rr1_joint_lr001 完成（exit=0, 180 步, 5,898,240 Token, sec=284.0, nan_skips=0）。验证：step90 val_lm_ce=8.69267/PPL 5959.1，step180 val_lm_ce=8.56899/PPL 5265.81（struct_val_ast_top1 15.85%）。
  - S7_sxpl_rr1_warm_lr001（同 lr=0.01、同 persist=1，但 warmup 纯 LM）当前在跑至 step 151/180（PID 21216，BLAPO 1.82ms，VRAM 8.60GB，nan_skips=0），其 step 90 验证已达 val_lm_ce=8.14054 / PPL 3,430.76——比 S6 在同样 90 步的 PPL 5,959 低 42.4%！证明 P2 阶段 warmup 纯 LM 远优于 joint（符合 §12.2）。
- 队列 2 主控 PID 19896 正常，后续 S3b/S4b（persist=20 joint/warm）→ B6/B3 基线（B=16,a=4,seg=16，joint 轮询/驻留）。预计 06:55–07:00 跑完，随后启动正式 P2（100M Token 首阶段）。
- 主代理推导 P5 严格同数据对齐配置：SXPL B=64,a=1,bucket_persist=1 对 基线 B=16,a=4,bucket_persist=4（每 64 行才 pick_bucket 一次且 deficit 不耗 rng，非 cons 下逐 token 数据与 mask 一致）。
- 正式 P2 Token 仍为 0（20 亿为目标配比预算，14.13 亿为库存打包量；11.5 研发目标未实测达标）。

## [2027-01-01 06:49:05]
- 队列 2 已完成 3 项（均 exit=0、0 NaN、修复后 persist 完全跑通验证）：
  - S6（persist=1, joint）：step90 PPL 5959.1 → step180 val_lm_ce=8.56899 / PPL 5,265.8。
  - S7（persist=1, warmup 纯 LM）：step90 PPL 3430.8 → step180 val_lm_ce=8.03646 / PPL 3,091.65（纯 LM 比 joint 同预算 PPL 低 41.3%，P2 用 warmup 铁证）。
  - S3b（persist=20, joint）：step90 PPL 5041.8 → step180 val_lm_ce=8.45156 / PPL 4,682.36（比 joint 轮询 PPL 低 11.1%，ast_top1 18.18% vs 15.85%，joint 下 persist=20 有增益）。
- 当前 S4b（persist=20, warmup）06:48:12 起跑（PID 12088），step 16+，预计 06:52:55 出最终结果，直接对决 S7 决定 p2_bp；随后 B6/B3 两组基线，预计队列 2 于 06:56–06:58 全部完成。
- 正式总控 run_master_stage_suite.py 已写好并通过纯 CPU 自测：独立后台 Python 进程，每 5 秒原子更新 runs/master_suite_status.json（含 formal_token_accounting 分类记账）。计划：① P5_base_100M 基线 B=16,a=4,seg=16,bp=4*p2_bp, warmup, lr=0.01, 3052 步（精确 100,048,896 Token）；② P2_sxpl_100M（B=64,a=1,seg=1,bp=p2_bp, warmup, lr=0.01, 3052 步，估算纯训 ~72 分钟）；③ Gate A–D + OOD + 2K needle 评估（配套 build_eval_sets.py / score_ood_needle.py）；④ RegMix 2%/5%/10% 三臂（struct_mult=0.387755/1.0/2.111111，从 P2-100M 起新 BLAPO，joint，各 450 步=14.75M Token）；⑤ P3 结构训练（从 P2-100M 续 BLAPO 状态，joint，lr=0.005，915 步~30M Token）。
- 正式 P2 Token 截至当前仍为 0（20 亿为目标配比预算，14.13 亿为库存打包量）。

## [2027-01-01 06:55:32]
- **队列 2 全部 6 项于 06:54:48 满分收官（ALL_QUEUE2_DONE，6/6 exit=0、0 NaN，每项 5,898,240 Token）**：
  - SXPL 纯 LM：S7（persist=1, warmup）step90 PPL 3430.8 → step180 CE 8.03646/PPL 3,091.7/top1 3.75%（全场最佳）；S4b（persist=20, warmup）PPL 4858.6 → 4,168.7（CE 8.3354）。
  - SXPL joint：S6（persist=1）PPL 5959.1 → 5,265.8（CE 8.5690）；S3b（persist=20）PPL 5041.8 → 4,682.4（CE 8.4516, ast_top1 18.18%）。
  - 基线（B=16,a=4,seg=16；joint 对基线 aux 全 0 实质纯 LM）：B6（persist=1）PPL 3725.7 → 3,470.8（CE 8.1521, top1 3.49%）；B3（persist=20）PPL 5224.8 → 4,558.3（CE 8.4247）。
  - 硬结论：① P2 用 warmup 纯 LM 远胜 joint；② 纯 LM 下 persist=1 均衡轮询远胜 persist=20 驻留（SXPL 3,092 vs 4,169 低 25.8%，基线 3,471 vs 4,558 也一致）——单 micro-batch 单桶纯净 + 相邻步均衡配比是最佳解，--p2-bp 1 对应基线 bp=4 还恰好满足逐 token 同数据对齐；③ 早期 5.9M 同预算下 SXPL S7（PPL 3,092）小幅优于基线 B6（PPL 3,471），但双方均处 unigram 向上下文学习过渡期，不作全程外推。
  - 墙钟速度：SXPL ~22.5K–23.3K tok/s（VRAM 8.60GB）vs 基线 ~109,800 tok/s（VRAM 16.62GB，快 ~4.8 倍）。
- 正式 P2 Token 截至 06:55:07 仍为 0，总控 master_suite 尚未启动（主代理刚读完队列 2 结果，即将启动）。20 亿为目标配比预算，14.13 亿为数据库存打包量。

## [2027-01-01 07:01:18]
- 正式总控尚未启动：主代理先跑 smoke_eval_infer.py 对 S7 和 B6 检查点做 eval/infer/续训全链路冒烟测试（PID 9916），sxpl_eval.exe（PID 20484）正在跑 run_cpu_parity=1（CPU 满负荷计算中，非卡死）。
- 冒烟已出实测：Gate A pass=1（emb_PR=335.18, top10_share=0.056, cross_std=0.0013）；Gate B token×token bmm=0、固定状态 794,112B；Gate C 因果 diff=0.000000/argmax 一致 100%，状态敏感度 64/256/1k/2k=0.0211/0.0405/0.0548/0.4796，grad_cos=0.9301，.sxw roundtrip diff=0。2 验证桶快测 ce=7.744（非全量 20 桶口径）。
- 主代理修补总控细节：Popen 参数统一转 key=value 并加偶数断言、stop_tok=14；发现 OOD long_range_ref 有 2162 token 样本超基线 max_seq=2048，核实基线 generate_step_tokens 会自动左截断保留末 2048 token 不崩（SXPL 流式全量保留），报告需如实写明此差异。
- 队列 2 最优结论已定：warmup + persist=1（S7 全量 CE 8.0365/PPL 3,091.7），早期同预算略优于基线 B6（CE 8.1521/PPL 3,470.8）。正式 P2 Token 截至当前仍为 0。

## [2027-01-01 07:06:55]
- 冒烟卡点已查明并提速重跑：CPU 参考后端为纯单线程标量矩阵循环，原 128 token 全模型前向烧 528s CPU 未跑完（会撞 900s timeout）。主代理核实 SXPL 512 节点维计算与 token 数无关，1 个 chunk（32 token×24000=76.8 万 logits）即 100% 覆盖全部算子与全部 512 节点，故给 model_eval.cpp 加 cpu_parity_nch（默认 1）重编 sxpl_eval.exe，并同步进 master suite 参数。
- 旧冒烟进程（9916/20484）由主代理精确核对命令行后停止；07:06:06 重启新版冒烟（PID 21440，sxpl_eval PID 19492，cpu_parity_nch=1），Gate A/B/C 再次通过，正在 CPU parity 计算中。
- OOD 精确长度核对：共 154 条固定 OOD prompt，仅 3/154 超过 2048 token（最大 2162），基线左截断保留末 2048、SXPL 流式全量保留，报告将如实注明。
- 正式 P2 Token 截至当前仍为 0（master_suite 未启动，等冒烟通过后点火）。

## [2027-01-01 07:12:38]
- SXPL 冒烟 eval 完整跑完写出有效 JSON（EVAL DONE）：cpu_hip_parity 通过（1 chunk，mean_abs_diff=0.00025，max_abs_diff=0.0625，argmax 一致率 100%）。Gate A pass=1（emb_PR 335.18）；Gate B token×token bmm=0、固定状态 794,112B vs 2K 4层 KV cache 25,165,824B（小 31.7 倍）；Gate C 因果 diff=0、argmax 一致 100%、跨块梯度范数 4.035（非零跨块回传）、T-BPTT(seg4) vs 全量 BPTT 余弦 0.930。
- OASP/AGE 真实收益核查（主代理承诺不造假）：OASP 共享使锚点算子行数 256 vs 1024（结构性 -75%），但端到端 step 时间 on/off=222.5/220.3ms 打平（AGE on/off 也近持平）。Gate D 若端到端加速 <10% 将如实报未达标，结构行数收益与墙钟速度分开写。
- 早期模型开环生成 OOD 仍为重复标点 EM=0（S7/B6 仅 5.9M token，符合早期状态，如实交代）。
- 基线 sxpl_eval 末尾 speed benchmark 撞 Arena OOM（1.6GB cap），主代理正在给 model_eval.cpp 加 skip_speed_bench 开关：基线训练速度取 train_log 墙钟，推理速度用独立 sxpl_infer mode=speed 进程测。独立 infer 已测通（短序列 greedy SXPL 2.70ms/tok，基线 3.18ms/tok，正式以 mode=speed 为准）。
- 正式 P2 Token 截至当前仍为 0，主代理正在改完最后一处即启动 master suite。

## [2027-01-01 07:15:01]
- **正式流水线已点火（07:13:57）**：独立常驻总控 `python run_master_stage_suite.py --p2-bp 1`（PID 20284，记录于 master_suite.pid）启动，master_suite_status.json 每 5 秒原子刷新，state=RUNNING，speed_alerts 空。11 阶段顺序 P5_base_100M → P2_sxpl_100M → Eval_P2/Base → RegMix 2/5/10% → Eval_RegMix → P3_30M → Eval_P3 → P4_microbench（预估全程 3.5–4.5 小时）。
- 当前第 1 阶段 P5_base_100M 在跑（sxpl_train PID 340）：B=16,a=4,seg=16,bucket_persist=4,stage_lw=warmup,lr=0.01(min_lr_ratio=1.0 恒定),val_every=150,allow_cons=0。实测 wall ~109.9K–116.1K tok/s（11万+ tok/s 甜区正常），BLAPO 1.80–1.90ms，VRAM 16.62GB，0 NaN；2027-01-01 07:15:01 已到 step 121/3052（run_tokens 3,964,928），train_status ETA ~859s（预计 ~07:30 跑完并接棒正式 P2）。
- 正式 P2_sxpl_100M 当前仍 PENDING（正式 P2 Token = 0），预计 ~07:30 启动、~08:50 完成 100,048,896 Token。formal_token_accounting 在阶段完成落盘 train_done 后才累加，进行中实时量以 train_live.run_tokens 为准。
- 队列 2 于 06:54:48 正常全部完成（不再更新非异常）。汇报继续每 300 秒严格覆盖 LATEST、追加 HISTORY。

## [2027-01-01 07:20:35]
- 总控 PID 20284 正常 RUNNING（0/11 完成，speed_alerts 空）。第 1 阶段 P5_base_100M（PID 340）推进至 step 1336/3052，run_tokens=43,778,048（约 43.78M Token）；wall ~115.3K tok/s（全程 110K–115.6K 甜区），BLAPO ~1.85–1.89ms，VRAM 16.62GB，0 NaN。train_status ETA ~530s，预计 ~07:30 完成后自动接棒 P2_sxpl_100M。
- 如实记录基线验证曲线（每 150 步，20 桶）：step 150 CE 8.3604 → 300 8.4157 → 450 8.3354 → 600 8.3718 → 750 8.4983 → 900 8.4425 → 1050 8.3390 → 1200 8.6518（PPL ~5720）。基线恒定 lr=0.01 下近 1,050 步验证 CE 在 8.34–8.65 区间震荡，暂未跌破 8.0（对照 S7 在 5.9M Token 时 val CE 8.0365 / PPL 3092；基线后程及同预算最终对比仍待观察）。
- 正式 P2_sxpl_100M 仍 PENDING，正式 P2 Token=0（formal_token_accounting 各字段完成才累加故当前全 0 属正常）。

## [2027-01-01 07:23:32]
- **重大状态变更（主代理主动暂停，非崩溃）**：07:21:46 主代理主动终止首次 master 总控 PID 20284 及 P5 子进程 PID 340（二者均已退出，核实无进程残留）。原因：P5 在 lr=0.01 恒定下 val_lm_ce 持续震荡恶化（150:8.360 → 450:8.335 → 900:8.442 → 1050:8.339 → 1200:8.652 → 1350:8.519 → 1500:8.728，top1 3.59%→1.87%）。源码破案两根因：① Baseline 分支梯度未乘 lw_scale=1/a 导致 a=4 梯度为 4 倍和（有效步长放大 4 倍）；② min_lr_ratio=1.0 恒定不衰减。已修复 Baseline 梯度按 lw_scale 原地乘 1/a 并重编 sxpl_train.exe，run_master_stage_suite.py 开放 min_lr_ratio/decay 每阶段可配。
- **当前唯一活跃负载 = LR 校准队列 v2**：脚本 scripts/lr_sweep_v2.ps1，PowerShell PID 19592（07:22:27 起跑），状态文件 runs/lr_v2_status.txt。7 臂统一 warmup 纯 LM、300 步（9.83M Token）、全新初始化、每 100 步验证：前 4 个 Baseline（B_lr002_cos, B_lr004_cos, B_lr001_const, B_lr008_cos005，已修复梯度平均）预计 ~07:29–07:30 跑完；后 3 个 SXPL（S_lr003_cos, S_lr006_cos005, S_lr015_cos）预计 ~07:50–07:55 完成。
- 当前第 1 臂 B_lr002_cos（lr=0.002, min_ratio=0.1, cosine）实测 step 126/300：step 100 val_ce=8.4294（top1 4.05%），训练窗口 LM 7.838，wall ~113.9K tok/s，BLAPO 1.81ms，VRAM 16.62GB，0 NaN，余弦退火正常生效。
- runs/master_suite_status.json 目前是 07:21 停止后的静态残留（updated_at=2027-01-01 07:21:42），已不作为实时心跳；当前实时看 lr_v2_status.txt 与 runs/lr_v2/* 日志。正式 P2 仍未启动、正式 P2 Token=0。

## [2027-01-01 07:26:15]
- **校准参考基线精确落地（主代理 07:25 同步）**：20 桶验证窗（163,840 token）精确参考：均匀随机 CE 10.0858（PPL 24000）、unigram 词频 CE 8.1878（PPL 3597）、插值 bigram CE 6.4755（PPL 649）。旧 P5 val 8.335–8.728 连 unigram 都没稳定打过，根因为 Baseline a=4 梯度未除 4（等效 lr≈0.04 过冲）+ 恒定 LR。
- **BLAPO 机制解释**：实测 grms≈2e-6 → 矩阵 vhat≈4e-12 远小于默认 eps=1e-8 → s_mul≈1/√(2eps)≈7071 近常数，BLAPO 在此梯度尺度近似无方向动量归一化的原始梯度缩放步（吻合 README lr=1e-3 量级），不能照搬 Adam 大 LR 直觉。
- **v2 实测进展（PID 19592 正常）**：B_lr002_cos 完成（95.2s exit=0，CE 8.4294→8.2975→8.2621）；B_lr004_cos 表现突出，CE step100=8.2765 → step200=**8.1577**（PPL 3490、top1 4.09%，**已跌破 unigram 基线 8.1878**），step300 CE = 8.09895。Baseline 吞吐 ~112K tok/s 无损，BLAPO 1.8–1.9ms，0 NaN。4 个 Baseline 臂预计 ~07:28:47 完，3 个 SXPL 臂（0.003/0.006/0.015）预计 ~07:50–07:55 完。
- **v3 精修守护已挂载**：`run_lr_refine_v3.py` Python PID 21076（07:25:08 启动），状态 `REFINE_V3_WAITING_FOR_V2`（runs/lr_v3_status.txt）。自动等 v2 全完后串行跑 3 个 600 步 cosine(min_lr_ratio=0.03) 精修臂：最优 Baseline LR、0.5×LR、最优 SXPL LR。
- 正式 P2 Token 仍为 0，精修确认后立即重启 11 阶段 master suite。

## [2027-01-01 07:31:52]
- **LR 校准 v2 前 4 个 Baseline 臂全部完成（全部 exit=0、0 NaN）**：
  - 🥇 B_lr004_cos（0.004→0.0004）：CE 8.2765 → 8.1577 → **8.0990**（PPL 3291，top1 4.27%，显著低于 unigram 8.1878）；
  - 🥈 B_lr008_cos005（0.008→0.0004）：CE 8.1992 → 8.1603 → **8.1436**（PPL 3441）；
  - 🥉 B_lr002_cos（0.002→0.0002）：CE 8.4294 → 8.2975 → **8.2621**（PPL 3874）；
  - 4. B_lr001_const（0.001 恒定）：CE 8.7817 → 8.4164 → **8.2959**（PPL 4007）。
  - 梯度平均修复后 4 臂验证曲线全部稳定下降（不再有旧 lr=0.01 的震荡发散），呈 lr=0.004 甜点倒 U 型。吞吐稳定 ~112K–114K tok/s，BLAPO ~1.86ms。
- 当前第 5 臂 S_lr003_cos（SXPL lr=0.003）运行中：step 101/300，step100 val CE=8.26629，wall ~23350.1 tok/s（~2.34 万，高于此前 22.5K），VRAM 8.60GB，BLAPO 1.88ms，0 NaN。预计 S_lr003 ~07:36:20 完，S_lr006 ~07:44 完，S_lr015 ~07:51:30 完。
- v3 守护（PID 21076）心跳正常（REFINE_V3_WAITING_FOR_V2），等 v2 完成后自动跑 3 个 600 步 cosine(0.03) 精修臂（最优 Baseline LR、0.5×LR、最优 SXPL LR），若全自动跑完预计 ~08:13–08:16。master_suite_status.json 仍为 07:21:42 静态残留。
- 正式 P2 已训 Token 仍为 0。

## [2027-01-01 07:37:23]
- **SXPL 校准第 1 臂 S_lr003_cos 收官（exit=0，458.2s，0 NaN）**：val CE 8.2663（step100）→ **7.9809**（step200，PPL 2925，top1 3.97%）→ **7.9249**（step300，PPL **2765**，top1 **4.56%**）。大幅跌破 unigram 基线 8.1878（CE 低 0.263、PPL 低 23.1%）。
- **同 Token 预算对比（均 300 步 × 32,768 Token/步、seed=20261214 同序列预算）**：SXPL S_lr003（PPL 2765）明显优于 Baseline 组最优 B_lr004_cos（PPL 3291），CE 领先 0.174 nats。吞吐 ~23.1K tok/s，VRAM 8.60GB，BLAPO 1.82ms。
- 当前第 6 臂 S_lr006_cos005（lr=0.006, min_ratio=0.05）已于 07:36:25 起跑（PID 20448，当前 step 26），预计 ~07:44:03 完；随后 S_lr015_cos 预计 ~07:51:40 完（v2 全收官）。v3 守护（PID 21076）继续心跳等待（2027-01-01 07:25:08 REFINE_V3_WAITING_FOR_V2 / 2027-01-01 07:30:40 REFINE_V3_WAITING_FOR_V2），之后自动跑 3 个 600 步深退火精修臂（若全自动预计 ~08:13–08:16 完）。正式 P2 Token 仍为 0。

## [2027-01-01 07:43:07]
- **S_lr006_cos005（lr=0.006）中期战绩领先**：val CE step100=**8.1035**（已破 unigram 8.1878）→ step200=**7.8852**（PPL **2657.7**，top1 **4.20%**）。同 step 200 比 S_lr003（7.9809）低 0.096 nats，且已优于 S_lr003 的 300 步终值 7.9249。当前推进至 step 251/300，wall ~23.2K tok/s，BLAPO 1.90ms，VRAM 8.60GB，0 NaN。
- **v3 守护进程状态核实**：旧 PID 21076 已于 07:30:40 被主代理重启的新实例替代，当前存活实例为 Python **PID 6224**（运行 `run_lr_refine_v3.py`）。源码核实：等待循环内每 15s sleep 且不打日志，故 `lr_v3_status.txt` 自 07:30:40 后无新行属正常静默，非卡死。
- 源码细节记录：当前 `run_lr_refine_v3.py` 第 2 个基线精修臂实际参数为 `best_b_lr*1.5`（目录前缀 `B_refine_mid_lr`，与 07:25 文字同步的 0.5× 不同；若 best=0.004 则第 2 臂测 0.006），输出目录 `runs/lr_v3_refine/`，三臂均为 600 步 `cosine, min_lr_ratio=0.03`。
- 正式 P2 Token 仍为 0，master_suite_status.json 仍为 07:21:42 静态残留。

## [2027-01-01 07:48:35]
- **S_lr006_cos005 完美收官（exit=0，458s，0 NaN）**：val CE 8.1035（step100）→ 7.8852（step200）→ **7.81215**（step300，PPL **2470.43**，top1 **5.20%**）。`ckpt/final.sxw` 已落盘。大幅优于 S_lr003（7.9249）和同预算 Baseline 最佳 B_lr004_cos（8.0990 / PPL 3291）——同预算 PPL 低约 25%，CE 低 0.287。
- 最后一臂 **S_lr015_cos**（lr=0.015, min_ratio=0.1）已于 07:44:03 起跑（PID 20460），step100 val CE=**8.1274**（PPL 3386，略逊于 0.006 的 8.1035，甜点倒 U 区间初步锁定在 0.006 附近）。当前推进至 step 176/300，wall ~23.3K tok/s，预计 ~07:51:40 完成并落盘 ALL_SWEEP_V2_DONE。
- v3 守护 PID 6224 存活正常，待 v2 全完后自动在 `runs/lr_v3_refine/` 串行跑 3 个 600 步 cosine(min_lr_ratio=0.03) 精修臂（按现趋势预计 best_b_lr=0.004、第2臂 mid=0.006、best_s_lr=0.006，全自动跑完预计 ~08:14 前后）。正式 P2 Token 仍为 0。

## [2027-01-01 07:54:03]
- **v2 全部 7 臂收官（07:51:41 ALL_SWEEP_V2_DONE，全 exit=0、0 NaN）**：S_lr015_cos 终值 val CE 7.82262（step100 8.1274 → step200 7.8990 → step300 7.8226，PPL 2496）。SXPL 三档排名 0.006（7.812）> 0.015（7.823）> 0.003（7.925），甜点宽平台落在 0.006–0.015；Baseline 最佳 0.004（8.099）。
- **精修 v3 已自动点火（07:52:00）**：守护 PID 6224 在 v2 完赛后 19 秒内自动触发，写入 V2_FINISHED_REFINE_START，自动选定 best_b_lr=0.004、best_s_lr=0.006。产物目录 runs/lr_v3_refine/。
- 当前第 1 精修臂 B_refine_lr0.0040_600（PID 7200，lr=0.004, min_ratio=0.03, cosine, 600步）已跑到 step 376/600：val CE step100=8.2786 → step200=8.1896 → step300=8.1313（深退火主段在 step 400–600）。wall ~113.8K tok/s，BLAPO 1.87ms，0 NaN。
- 后续：第 2 臂 Baseline lr=0.006（best*1.5）预计 ~07:55:05→~07:58:10；第 3 臂 SXPL lr=0.006（600步）预计 ~07:58:10→~08:13:40（ALL_REFINE_V3_DONE）。主代理确认后重启正式 master suite（当前 master_suite_status.json 仍为 07:21:42 残留）。正式 P2 Token 仍为 0。

## [2027-01-01 07:59:52]
- **精修 v3 第 1 臂 B_refine_lr0.0040_600 完成（exit=0，186.1s，0 NaN）**：val CE 曲线 8.2786 → 8.1896 → 8.1313 → **8.0684**（step400 最低）→ 8.0833 → **8.0751**（step600 终值，PPL 3213，top1 4.20%，深退火到 lr0=0.00012 后在 8.07–8.08 微幅震荡）。对比 SXPL S_lr006 仅 300 步就 7.8122，SXPL 小预算优势明显。
- 当前在跑精修第 2 臂 B_refine_mid_lr0.00600_600（Baseline lr=0.006，PID 20840），step 100/200 val CE = step 100 CE 8.26598 → step 200 CE 8.26495（0.006 对 Baseline 明显不如 0.004）。因主代理 07:56:55 在 GPU 上并行启动了分语言评测 `eval_per_language.py`（PID 11396），该训练臂墙钟暂时掉到 ~10K tok/s（GPU 算力抢占，非故障或 BLAPO 变慢，评测完即恢复）。
- 分语言评测（zh/en/other）已出 Baseline 600 步结果：zh CE **8.3013**（PPL 4029）、en CE **7.7272**（PPL 2269）、other CE **8.2781**（PPL 3937）——英文已较低，中文和 other 偏高拉高总均值。SXPL 300 步（lr=0.006）分语言评测正在进行中（en 子进程 PID 17160 已起跑，zh 结果写简报时状态：⏳ 评测进行中/排队）。
- 正式 P2 Token 仍为 0，master_suite_status.json 仍为 07:21:42 静态残留。

## [2027-01-01 08:05:41]
- **正式 11 阶段 master suite 二次点火（08:05:07）**：新总控 Python **PID 20276**（master_suite.pid=20276），master_suite_status.json 恢复每 5 秒刷新（updated_at=2027-01-01 08:05:37，state=RUNNING）。08:05:06 落盘正式超参 chosen_master_hparams.json：P5_base lr=0.004 (min_ratio 0.05 cosine warmup 20)、**P2_sxpl lr=0.006 (min_ratio 0.05 cosine warmup 20)**、RegMix 三臂 lr=0.003 (min_ratio 0.1)、P3 lr=0.003 (min_ratio 0.05，原 0.005 下调并加退火)。P4 微基准描述含 bench_wgrad 融合 GEMM 对比。
- 清场交接（非崩溃）：主代理在 08:04:24 精修第 2 臂 B_refine_mid（Baseline lr=0.006，终值 CE 8.10845，train_done/final.sxw 均已落盘，弱于 lr=0.004 的 8.0751）完成后，于 08:05 启动总控前主动停掉精修守护 PID 6224（未跑第 3 个 SXPL 精修臂）与分语言评测 PID 11396（Baseline zh/en/other=8.301/7.727/8.278 已存盘，SXPL 评测提前终止未出汇总）。控制台证实此前降速系评测抢卡（07:58:30 后 fwd 回 21ms、bwd 回 48ms、wall 回 11.2 万 tok/s）。
- 当前第 1 阶段 P5_base_100M 全新开跑（子进程 PID 18528，lr=0.004 cosine）：2027-01-01 08:05:41 到 step 106/3052（run_tokens=3,473,408），wall ~114268 tok/s，BLAPO ~1.89ms，VRAM 16.62GB，0 NaN。预计 ~08:20:30–08:21:30 完并自动启动正式 P2_sxpl_100M（预计 ~09:35–09:40 完）。
- 正式 P2 Token 当前仍为 0。

## [2027-01-01 08:06:31]
- **主代理 08:05 口径更新与分语言新字段上线**：① 精确 Token 修正为 3052×32768 = **100,007,936**（P5 与 P2 相同；旧 100,048,896 作废；RegMix 每臂 450×32768=14,745,600，P3 915×32768=29,982,720）。② sxpl_train 重编新增 val_lm_ce_w（按训练分布加权 CE）、val_ce_zh、val_ce_en、val_ce_other——解释原等权 val_lm_ce 中 other 占 7/20=35%（训练仅 5%）导致偏高。
- 当前 P5_base_100M（PID 18528，lr=0.004 cosine）实测：step 241/3052，run_tokens=7,897,088（7.897M），wall ~112627 tok/s，BLAPO 1.80ms，0 NaN。首个验证点 step150：val_lm_ce=**8.19559**（优于旧坏基线同 step150 的 8.3604 达 0.165），val_lm_ce_w=**8.19955**，zh=8.52714、en=7.86543、other=8.24157，top1=3.52%。
- 主代理预估节点：P5 ~08:21 → P2 ~09:35 → P2/P5评测+RegMix ~10:30 → P3 ~10:56 → 终验与P4微基准（含 bench_wgrad）~11:20。正式 P2 Token 当前仍为 0。

## [2027-01-01 08:12:33]
- 正式总控 PID 20276 稳定 RUNNING（0/11，speed_alerts 空）。P5_base_100M（PID 18528）推进至 step 1456/3052（run_tokens 约 47.71M），wall ~114005 tok/s，BLAPO ~1.85ms，0 NaN；当前 lr0 退火至 ~0.00223，ETA ~481s，预计 ~08:21 完并接棒 P2_sxpl_100M（lr=0.006）。
- 源码确认 run_val 每次用固定 20 桶顺序 + 每批固定种子（model_train.cpp:659-664），验证集 100% 不变。基线前 8 次验证（step 150→1200）如实记录：等权 CE 8.1956/8.2138/8.2115/8.3551/8.2122/8.3589/8.2392/8.3480，呈 ~8.21↔~8.35 震荡（英文在 7.80–8.18 间摆动，中文 8.40–8.76），说明模型当前 lr（~0.0025–0.004）下参数仍在多域间拉锯，未像 300 步快速退火臂那样早收在 8.099。后程余弦退火段能否收敛下行待观察。
- 正式 P2 Token 仍为 0（目标精确 100,007,936 Token）。

## [2027-01-01 08:18:03]
- P5_base_100M 冲刺至 step 2536/3052（run_tokens 约 83.1M，83.1%），wall ~113.8K tok/s 稳定，BLAPO 1.80ms，0 NaN；lr0 已退火到 0.00045，纯训练 ETA ~151s，预计 ~08:21:20 完成并自动交接 P2_sxpl_100M。
- 基线 step 1950–2400 验证 CE 仍在 8.195/8.186/8.227 区间（最低 step 2250 为 8.18584、加权 8.18141，仅刚触 unigram 8.1878 线；zh ~8.42–8.52、en ~7.87–7.98、other ~8.24–8.31），深退火最终几步结果待 ~08:21 落盘。
- 正式 P2 Token 仍为 0（下一轮进入正式 P2 实时计数）。正式 P2 参数确认：lr=0.006, min_lr_ratio=0.05, cosine, warmup=20，max_steps=3052（100,007,936 Token），预计 ~09:35 完成。

## [2027-01-01 08:23:39]
- **正式 P2 预训练已点火（08:20:33）！** 第 1 阶段基线 P5_base_100M 于 08:20:33 圆满 DONE（wall_s=925.7s，tokens_trained=**100,007,936**，nan_skips=0，speed_alert_count=0，final.sxw/final.blapo 已落盘）。formal_token_accounting.P5_baseline_tokens 已累加为 100,007,936。
- 基线 P5 最终验证（step 3052）：等权 val_lm_ce=**8.19816**（PPL 3634，top1 3.87%），加权 val_lm_ce_w=**8.17637**，zh=8.43585、en=7.92209、other=8.27050——英文已低于 unigram，中文仍在 unigram 上方，总体贴近 unigram 线。
- **第 2 阶段正式 P2_sxpl_100M 正在跑**：子进程 PID **6020**，B=64,a=1,seg=1,bucket_persist=1,stage_lw=warmup,lr=0.006 (min_lr_ratio=0.05 cosine), ckpt_every=300。2027-01-01 08:23:39 已到 step 121/3052，正式 P2 实时已训 Token=**3,964,928**（~3.965M），wall ~22246 tok/s（22.5K 甜区），BLAPO ~1.82ms，VRAM 8.60GB，0 NaN。预计 ~09:40 前后完成并进入 Eval_P2_100M。

## [2027-01-01 08:29:14]
- **正式 SXPL P2 早期曲线显著领先基线！** P2_sxpl_100M（PID 6020）推进至 step 346/3052，已训 Token **11,337,728**（~11.34M），wall ~22668 tok/s（23.3K 甜区），BLAPO 1.81ms，VRAM 8.60GB，0 NaN。
- 同 step、同 20 桶验证样本直接对比：
  - step 150：SXPL CE **8.0194**（加权 7.9042，zh 8.125、en 7.752）vs 基线 CE 8.1956（zh 8.527）→ SXPL 领先 0.176 且跌破 unigram；
  - step 300：SXPL CE **7.8956**（PPL 2685，加权 7.7859，zh 8.055、en 7.508、other 8.147，top1 4.53%）vs 基线 CE **8.2138**（PPL 3690，zh 8.421、en 7.947）→ **CE 领先 0.318、PPL 低约 1005（25%）**，三语言全面领先。
- 已存 ckpt_step300，预计 ~09:35 完成正式 P2，随后自动进入 Eval_P2_100M 与 Eval_Base_100M。

## [2027-01-01 08:34:46]
- **正式 SXPL P2 step 450 突破 CE 7.61，领先基线同点 0.60！** P2 推进至 step 571/3052（__PCT__%），已训 Token **18,710,528**（~18.71M），wall ~23018 tok/s，BLAPO 1.84ms，VRAM 8.60GB，0 NaN。
- 最新验证（step 450）：SXPL `val_lm_ce`=**7.61255**（PPL 2,023，加权 7.5274，zh 7.8206、en 7.1833、other 7.8635，top1 5.18%）；基线同点 CE=8.21153（zh 8.5625、en 7.8754）→ **ΔCE = −0.599（PPL 低约 45%）**。SXPL 曲线 8.019→7.896→7.613 加速下探，三语言均已低于 unigram。
- 预计 ~09:35 完成正式 P2，随后自动进入 Eval_P2_100M。

## [2027-01-01 08:40:13]
- **正式 SXPL P2 step 750 CE 降到 7.295，领先同点基线 0.917！** P2 推进至 step 781/3052（__PCT__%），已训 Token **25,591,808**（~25.59M），wall ~22944 tok/s，BLAPO ~1.88–2.12ms，VRAM 8.60GB，0 NaN。
- 验证曲线持续单调下降：150→750 为 8.0194 → 7.8956 → 7.6126 → 7.3470 → **7.2951**（加权 7.1657，PPL 1,473，zh 7.4104、en 6.8932、other 7.5982，top1 6.29%）。基线同点（step 750）CE 8.2122（PPL 3,688）→ SXPL 领先 **0.917 nats**（PPL 低 **60%**），英文 CE 已破 7.0 逼近插值 bigram 参考线 6.48。
- 预计 ~09:36 完成正式 P2，随后进入 Eval_P2_100M。

## [2027-01-01 08:45:39]
- **正式 SXPL P2 step 900 CE 7.128、加权 CE 6.977 双破关口！** P2 推进至 step 1006/3052（__PCT__%），已训 Token **32,964,608**（~32.96M），wall ~22916 tok/s，BLAPO ~1.95ms，VRAM 8.60GB，0 NaN。
- 6 次验证连续单调下降：8.0194 → 7.8956 → 7.6126 → 7.3470 → 7.2951 → **7.1281**（PPL 1,246，加权 6.9775，zh 7.2636、en 6.6823、other 7.4578，top1 7.06%）。基线 step 900 CE 8.3589（PPL 4,268）→ SXPL 领先 **1.2308 nats**（PPL 低 **70.8%**）。英文 CE 6.682 距插值 bigram 参考线 6.475 仅差 0.21。预计 ~09:36 完成正式 P2。

## [2027-01-01 08:51:05]
- **正式 SXPL P2 跌破 CE 7.0（step 1050 = 6.9515，step 1200 = 6.9307）！** P2 推进至 step 1231/3052（__PCT__%），已训 Token **40,337,408**（~40.34M），wall ~22744 tok/s，BLAPO 1.83ms，VRAM 8.60GB，0 NaN。
- 8 次验证连续单调下降，最新 step 1200 加权 CE 6.8566（PPL 1,023），英文 CE 6.504–6.522（几乎贴上插值 bigram 参考线 6.4755），中文 7.153、小语种 7.149，Top-1 ~7.97%。基线同点 CE 8.348 → SXPL 领先 **1.417 nats**（PPL 低 **75.8%**）。近段降幅有所放缓（-0.177→-0.021），后续看中后段余弦退火能否带动中文继续下钻。预计 ~09:36 完成正式 P2。

## [2027-01-01 08:56:32]
- **正式 SXPL P2 近半：step 1350 CE 6.806（PPL 903），中文破 7、英文超越 bigram！** P2 推进至 step 1456/3052（__PCT__%），已训 Token **47,710,208**（~47.71M），wall ~22929 tok/s，BLAPO ~1.9ms，VRAM 8.60GB，0 NaN。
- 第 9 次验证继续单调下降（6.931 → **6.806**，单段 -0.125）：加权 6.7646，zh **6.9937**（破 7），en **6.4236**（低于插值 bigram 参考线 6.4755），other 7.0279，top1 **8.78%**。基线同点 CE 8.2533（PPL 3,840）→ SXPL 领先 **1.447 nats**（PPL 低 **76.5%**）。预计 ~09:36 完成正式 P2。

## [2027-01-01 09:02:02]
- **正式 SXPL P2 过半（Token 破 5,400 万），step 1500 CE 6.6253（PPL 754）！** P2 推进至 step 1666/3052（__PCT__%），已训 Token **54,591,488**（~54.59M），wall ~22895 tok/s，BLAPO 1.83ms，VRAM 8.60GB，0 NaN。
- step 1500 验证 CE 大降 0.181 至 **6.62526**（加权 6.5752，zh 6.782、en 6.252、other 6.864，PPL 754），基线同点反弹至 8.4795（PPL 4,815）→ SXPL PPL 比基线低 **84.3%**。step 1650 微浮至 6.6269（+0.0016 正常小波动），other 进一步降到 6.798，top1 9.83%（逼近 10%）。基线 step 1650 为 8.2588，SXPL 仍领先 1.632 nats（PPL 低 80.4%）。预计 ~09:36 完成正式 P2。

## [2027-01-01 09:07:30]
- **正式 SXPL P2 step 1800 突破 Top-1 10%，CE 6.522（PPL 680）！** P2 推进至 step 1891/3052（__PCT__%），已训 Token **61,964,288**（~61.96M），wall ~22798 tok/s，BLAPO 1.82ms，VRAM 8.60GB，0 NaN。
- step 1800 验证 CE **6.52219**（加权 6.49691 破 6.5，PPL 680.1），zh **6.716**、en **6.170**、other **6.708**，Top-1 **10.17%**（首破 10%），总 CE 距插值 bigram 参考线 6.4755 仅差 0.047。基线同点 CE 8.2896（PPL 3,982）→ SXPL 领先 **1.767 nats**（PPL 低 **82.9%**）。训练窗 LM loss 已降至 5.82。预计 ~09:36 完成正式 P2。

## [2027-01-01 09:12:57]
- **正式 SXPL P2 总 CE 6.353 击败 bigram 参考线（6.4755），英文破 6！** P2 推进至 step 2116/3052（__PCT__%），已训 Token **69,337,088**（~69.34M），wall ~22830 tok/s，BLAPO ~1.9ms，VRAM 8.60GB，0 NaN。
- step 1950 CE 6.45591（破 bigram），step 2100 进一步降到 **6.35257**（PPL **574**，加权 6.3615，zh 6.630、en **5.998**（破 6）、other **6.469**（也破 bigram），Top-1 **11.14%**）。基线同点 CE 8.19535（PPL 3,624）→ SXPL 领先 **1.843 nats**（PPL 低 **84.2%**）。剩余不足 24 分钟，预计 ~09:36 完成正式 P2 进入 Eval_P2_100M。

## [2027-01-01 09:18:26]
- **正式 SXPL P2 达 76%，step 2250 CE 6.3146（PPL 553），中文逼近 bigram！** P2 推进至 step 2326/3052（__PCT__%），已训 Token **76,218,368**（~76.22M），wall ~22812 tok/s，BLAPO ~1.9ms，VRAM 8.60GB，0 NaN。
- step 2250 验证 CE 续创新低 **6.31457**（加权 6.3094，单段 -0.038），zh **6.5197**（距 bigram 6.4755 仅差 0.044）、en **5.9655**、other **6.4878**，Top-1 **11.60%**。基线同点 CE 8.18584 → SXPL 领先 **1.871 nats**（PPL 低 **84.6%**）。总曲线趋缓但中文仍稳步下探。预计 ~09:36 完成正式 P2 进入 Eval_P2_100M。

## [2027-01-01 09:23:55]
- **正式 SXPL P2 达 83%（8,310 万 Token），step 2400 CE 6.3032，只剩 ~12.8 分钟！** P2 推进至 step 2551/3052（__PCT__%），已训 Token **83,591,168**，wall ~22820 tok/s，BLAPO 1.90ms，VRAM 8.60GB，0 NaN。
- step 2400 验证 CE **6.30324**（加权 6.2844，PPL 546，单段 -0.011 进入深度收敛区），zh **6.512**（距 bigram 仅差 0.036）、en **5.952**、other **6.476**，Top-1 11.48%。基线同点 CE 8.2266（PPL 3,739）→ SXPL 领先 **1.923 nats**（PPL 低 **85.6%**）。当前 lr 已退到 0.00070，预计 ~09:36 完成并交接 Eval_P2_100M。

## [2027-01-01 09:29:26]
- **三语言全线击败 bigram！step 2700 中文 CE 6.449 破线，总 CE 6.252（PPL 519），只剩 ~7 分钟！** P2 推进至 step 2776/3052（__PCT__%），已训 Token **90,963,968**（~90.96M），wall ~22716 tok/s，BLAPO 1.84ms，VRAM 8.60GB，0 NaN。
- 尾段退火再发力：step 2550 CE 6.2655（zh 6.4787 首破 bigram），step 2700 CE **6.25214**（加权 6.2366，PPL **519.1**，**zh 6.4491、en 5.8868、other 6.4487——三条语言线 CE 全部低于插值 bigram 6.4755！**，Top-1 **11.83%**）。基线同点 CE 8.19296 → SXPL 领先 **1.941 nats**（PPL 低 **85.6%**）。lr 已退到 0.00043，预计 ~09:36 收官并自动进入 Eval_P2_100M。

## [2027-01-01 09:34:53]
- **正式 P2 只剩最后 ~98 秒，step 2850 Top-1 破 12%！** P2 推进至 step 2986/3052（__PCT__%），已训 Token **97,845,248**（~97.85M），wall ~22864 tok/s，BLAPO 1.87ms，0 NaN。预计 09:36:31 收官。
- step 2850 验证 CE **6.23491**（加权 6.2234，PPL 510），zh 6.4359、en 5.8721、other 6.4254（三线全部 < 6.44），Top-1 **12.03%**。基线同点 CE 8.1956 → SXPL 领先 **1.961 nats**（PPL 低 **85.9%**）。下一轮将报 P2 最终 step 3052 收官数据与 Eval_P2_100M 首批结果。

## [2027-01-01 09:40:16]
- **正式 SXPL P2 圆满收官（09:36:19，精确 100,007,936 Token，wall 4546.3s，0 NaN，0 速度告警）！** 终点 step 3052 验证：`val_lm_ce`=**6.21659**（PPL **500.99**），加权 **6.21028**，zh **6.4173**、en **5.8576**、other **6.4035**（三线全低于 bigram 6.4755），Top-1 **12.11%**。基线 P5 终点 CE 8.19816（PPL 3634.3）→ SXPL CE 低 **1.9816 nats**（PPL 低 **86.2%**）。`formal_token_accounting.P2_sxpl_formal_pretrain_tokens` 已正式累加为 **100,007,936**（与 P5 合计 200,015,872 Token）。
- **Eval_P2_100M / Eval_Base_100M 在 master 中被标 FAILED（非模型/GPU/BLAPO 故障）**：已只读核实日志，根因是 master 未预建 `eval/` 目录，`sxpl_infer` 写 OOD jsonl 报 `[FATAL infer] Cannot open input/output JSONL`（rc=2），`sxpl_eval` 在跑完 Gate C 后写 `gates_P2_100M.json.roundtrip.sxw` 报 `Cannot write .sxw file`（FATAL）。主代理已纯 CPU 补建全部 6 个 eval/ 目录（已实测全部存在），后续 Eval_RegMix_arms/Eval_P3_final 将正常；P2/Base 完整评测将由主代理在全部 master 跑完 GPU 干净后用 `scripts/recover_eval_p2_base.py` 补跑（不覆盖 master_suite_status.json）。
- **崩前控制台已跑出真实先行指标**：独立 sxpl_eval 复测 P2 CE 6.2154（PPL 500.4，top1 12.65%）；Gate A pass=1（PR 121.79）；Gate B bmm=0，fixed_state 794,112B；Gate C causal_diff=0，grad_cos=0.9275，state_sens(64/256/1k/2k)=0.0322/0.0452/0.0898/0.1447（长程状态累积显著）。速度测试：SXPL decode 128→2048 恒定在 2.99→2.87ms/tok，2K prefill 17,510 tok/s，固定状态 0.794MB；基线全量重算 decode 在 2K 为 10.21ms/tok（SXPL 比全量重算快 3.55 倍，KV 缓存口径待另测），KV cache 25.17MB（31.7 倍体积）。Gate D 因崩在前面尚未测到，保持“未实测”。
- **当前正在跑 RegMix_struct2pct**（第 5 阶段，PID **20672**，09:37:07 起跑）：B=64,a=1,stage_lw=joint,lr=0.003,min_lr_ratio=0.1 cosine,struct_mult=0.387755，从 P2 final.sxw 加载 + 全新 BLAPO。2027-01-01 09:40:16 推进至 step 121/450（26.9%），已训 ~3.96M Token，wall ~22578 tok/s，预计 ~09:48:14 完成。

## [2027-01-01 09:45:57]
- **RegMix_struct2pct 接近收官（剩 ~3 分钟）**：step 346/450（76.9%），已训 ~11.34M / 14.75M Token，wall ~22673 tok/s，BLAPO ~1.91ms，0 NaN。预计 ~09:48:32 完，随后自动跑 RegMix_struct5pct。
- **joint 联合损失早期特征清晰**：LM 验证 CE 从 P2 起点的 6.2166 → step 150 短暂抬升至 6.3838（联合目标+全新 BLAPO 再适应）→ step 300 收复至 **6.2291**（仅高 P2 0.0125 nats）；结构化验证 AST Top-1（`struct_val_ast_top1`）从 **5.83% 翻倍升至 11.89%**！`train_log` 的 `loss_ast` 显示 0 与队列 2 `joint` 现象一致（AST 精度实涨，属日志字段记录口径而非损失未生效）。预计 P2/Base 完整评测待 master 完后用 recover_eval_p2_base.py 补跑。

## [2027-01-01 09:51:45]
- **RegMix_struct2pct DONE（09:48:33）**：wall 685.2s，精确 14,745,600 Token，0 NaN，`RegMix_total_tokens` 正式累加 14,745,600。终点 step 450：等权 CE **6.21081**（PPL 498.1）、加权 **6.18947**（优于 P2 起点的 6.21659 / 6.21028！），zh 6.4532 / en 5.8470（降）/ other 6.3669（降），LM Top-1 11.85%，`struct_val_ast_top1` **11.42%**。
- **重要纠偏**：核查 P2 `val_log.jsonl` 发现其自带 `struct_val_ast_top1`（终点 **13.05%**，全程 6.5%–16.1% 波动）。故 RegMix 2% 的 AST Top-1 从 step150 5.83% → step300 11.89% → step450 11.42% 是 joint 初期下冲后的恢复，**尚未超过 P2 起点 13.05%**，更正 09:45 简报“翻倍”的初步表述。2% 臂在 LM 上无损微升，但低份额 joint 未提升 AST Top-1，等 5%/10% 臂与 `Eval_RegMix_arms` 判定配比效应。
- **RegMix_struct5pct 接棒（09:48:33，PID 19960）**：CMD 核实同从 P2 `final.sxw` 出发（全新 BLAPO），`struct_mult=1.0`（5% 份额），其余超参与 2% 臂完全一致。当前 step 121/450（3.96M Token），wall ~22671 tok/s，预计 ~09:59:40 完。

## [2027-01-01 09:57:13]
- **RegMix_struct5pct 中段进展（剩 ~178 秒，预计 ~10:00:11 完）**：step 346/450（11.34M Token），wall ~22684 tok/s，0 NaN。
- **RegMix 剂量效应显现（同 P2 起点 / 同 lr=0.003 / 同步数对比）**：
  - step 150：2% 臂 CE 6.3838 / AST Top-1 **5.83%** vs 5% 臂 CE 6.4385 / AST Top-1 **14.22%**（5% 高 +8.39pp）；
  - step 300：2% 臂 CE 6.2291 / AST Top-1 **11.89%** vs 5% 臂 CE 6.2527 / AST Top-1 **12.82%**（5% 高 +0.93pp，代价是 LM CE 仅 +0.0236）；
  - 参照：P2 纯 LM 终点 CE 6.2166 / AST Top-1 **13.05%**。结构指标随配比单调改善、LM 代价极小，5% 终点深退火后能否突破 13.05% 与 10% 臂表现待测。

## [2027-01-01 10:02:41]
- **RegMix_struct5pct DONE（09:59:59）双赢收官**：wall 685.1s，精确 14,745,600 Token，0 NaN，`RegMix_total_tokens` 正式累加为 **29,491,200**。终点 step 450：等权 CE **6.19327**（PPL 489.45，全场最低，优于 P2 6.21659 和 2% 臂 6.21081！）、加权 CE **6.19555**（优于 P2 6.21028），zh 6.4279（≈P2 6.4173）/ en 5.8447（优于 P2）/ other 6.3408（明显优于 P2 6.4035），LM Top-1 11.97%，**结构 AST Top-1 13.52%（超过 P2 的 13.05% 和 2% 臂的 11.42%）**！对比 2% 臂（AST 11.42%）与 P2（13.05%），5% 臂实现了 LM 与 AST 同步改善。
- **RegMix_struct10pct 接棒（09:59:59，PID 18792）**：CMD 核实 `struct_mult=2.111111`（10% 份额），其余起点/超参同前两臂。当前 step 106/450（~3.47M Token），wall ~22664 tok/s，预计 ~10:10:59 完，随后进入 `Eval_RegMix_arms` 评测组。

## [2027-01-01 10:08:09]
- **RegMix_struct10pct 进展（预计 ~10:11:29 完）**：step 316/450（10.35M Token），wall ~22553 tok/s，0 NaN。
- **10% 臂验证呈非单调，提示单点 AST Top-1 噪声大**：step 150 CE **6.34063**（三臂同期最低）、AST Top-1 11.89%；step 300 CE **6.22186**、AST Top-1 **9.32%**（低于同刻 5% 的 12.82% 与 2% 的 11.89%）。鉴于 P2 纯 LM 训练时该指标本身就在 6.5%–16.1% 大幅摆动，不宜据单点给配比下结论，重点等紧随其后的 `Eval_RegMix_arms` 独立评测组结果。

## [2027-01-01 10:14:34]
- **RegMix_struct10pct DONE（10:11:23）+ RegMix 满配收官**：本臂 14,745,600 Token（wall 685.1s，0 NaN），终点等权 CE **6.1904**（PPL 488.0，三臂最低）、加权 6.20785、zh **6.4048** / en 5.8519 / other 6.3451、LM Top-1 **12.15%**、单窗 AST Top-1 10.26%。`RegMix_total_tokens` 正式满配 **44,236,800**；P5+P2+RegMix 已落盘正式训练 Token 合计 **244,252,672**（2 亿基础 + 44.24M 消融分支）。
- **`Eval_RegMix_arms`（10:11:23–10:12:35，标 DONE）有重要隐患——`SCORE_FAIL` ×3**：
  - 好消息：预建 `eval/` 生效，3 个臂各 154 条 OOD 开环生成 `sxpl_infer` 全部 `rc=0`（24s/臂，avg decode ~2.96–3.07 ms/tok），`runs/RegMix_*/eval/ood_pred_*.jsonl` 全部真实落盘。
  - 坏消息：总控内嵌 `score_ood_needle.py` 三次 `rc=1`（`SCORE_FAIL` 不置 stage 为 FAILED，故状态仍显示 DONE）：读 JSONL 报 `UnicodeDecodeError`（`0x84`/`0xb2`）。已核实根因：生成了孤立字节 `0xb2`（`b'"pred_raw":"\xb2\xef\xbc\x88...'`），C++ `jesc`（`sxpl_tool_common.hpp:119`）对 `>=0x20` 字节原样透传不校验 UTF-8。
  - **给主代理的关键建议（已写进 LATEST 顶部）**：① 改 `score_ood_needle.py:63` 为 `encoding='utf-8', errors='replace'` 后纯 CPU 重跑 3 条 `score_cmd`（<1s，不占 GPU）即可补齐 `ood_score_*.json`；② `model_eval.cpp:960` 也用 `jesc(raw)` 写 `pred_raw` 进 `gates_*.json`，下游 Python 读 `gates_*.json` 也必须加 `errors='replace'`；③ `Eval_P3_final` 末尾也带 `infer_ood_subs` 的同一 `score_cmd`，不修第 63 行则 P3 的 OOD/needle score JSON 也会失败。
  - **OOD 开环生成质量抽样（如实泼冷水）**：多条样本呈短语/标点循环重复（如“在上午，上午，在上午…”），尚不能正确回答复杂结构化推理问题（100M–115M Token 训练预算的真实边界，验证 CE 6.19 不等于开环 OOD 已会推理）。另外核实 `Eval_RegMix_arms` 只含 `sxpl_infer` OOD 生成，不含 `sxpl_eval` Gate A–D（Gate D 看后续 `Eval_P3_final` 与 P2/Base 补跑）。
- **阶段 9 `P3_sxpl_struct_30M` 已开跑（10:12:35）**：CMD 确认 `lr=0.003`（`chosen_master_hparams.json` 覆盖默认 0.005）、`min_lr_ratio=0.05` cosine、`warmup=20`、`joint`、`struct_mult=1.0`、`val_every=75`（每 75 步一验），915 步目标 **29,982,720 Token**，**带 `init_blapo_state=P2 final.blapo` 续了优化器状态**（日志确认 Resumed BLAPO state）。当前 step 61/915（2M Token），wall ~22752 tok/s，预计 ~10:35:10 完。

## [2027-01-01 10:20:52]
- **重大源码根因确认（主代理审计 + 后续 A/B 复证计划）**：`model_train.cpp:213 / 288–298` 中 `joint` 阶段 `use_cons=1` 时整批改用 cons 配对半句填充且 `put_row(ap=nullptr)`，9 个 `c==6` 结构桶 `n_pairs` 全 `>=129>=8` 导致 `use_cons` 在结构桶微步 **100% 触发** → AST 标签全 -1、`loss_ast` 恒 0、**`lw.ast=0.2` 对 AST 分类实际未生效**！这统一解释了 RegMix/P3 中 `loss_ast=0` 与单窗 AST Top-1 不涨的现象。当前 `P3_sxpl_struct_30M` 也带 `allow_cons=1`，同样受此影响。主代理将在干净 GPU 上跑 `allow_cons=1 vs 0`（各 200 步，不改二进制）做 A/B 复证。
- **OOD 打分脚本已修复并补齐三臂分数**：主代理 10:14:46 前已将 `score_ood_needle.py` 改为 `utf-8 errors='replace'` 并纯 CPU 补算出三份 `ood_score_RegMix_*.json`（我核实均已落盘，后续 P3 与补跑打分将直接受益）。三臂 154 题结果一致：**严格 EM = 0、contains = 0**，char3-F1 分别为 2%=0.0161、5%=0.0130、10%=0.0185（贪心开环陷重复循环，当前训练预算+AST 未生效下的真实结果，待 P2/P5 同口径对照与冷评）。下游读取含 `pred_raw` 的 `gates_*.json` 仍需加 `errors='replace'`。
- **独立 watcher `PID 3344`（`post_master_gpu_chain.py`）已建立**：等 master 与所有 GPU exe 退出后，在干净 GPU 串行执行：补 P2/P5 评测（含 Gate A–D 等原配置）→ 冷启动 LM 评测 → 256-token 续写 → AST `allow_cons` A/B 复证 → 汇总刷草稿。
- **P3 实时进展（2027-01-01 10:20:52）**：step 316/915（10.35M / 29.98M Token），wall ~0 tok/s，BLAPO ~1.85ms，0 NaN，预计 ~10:36:21 完。验证：step 75 CE 6.3746（AST 13.99%）→ step 150 CE 6.3362（AST 8.16%）→ step 225 CE 6.3477（AST 10.49%）；因 LR 从 P2 末段 0.0003 重新抬到 0.003 且切 joint，语言 CE 尚在 6.35 平台整理，看后半段 cosine 退火回落。当前 GPU 仅有 P3 训练（PID 16144），无并行评测抢卡。

## [2027-01-01 10:26:20]
- **P3 进展（57.5%，预计 ~10:36:25 完）**：step 526/915，run_tokens=17,235,968（~17.24M Token），wall ~0 tok/s，BLAPO ~2.05ms，0 NaN。
- **语言 CE 随退火回落**：val_lm_ce 在 step 300 微冲 6.387 后连续回落：step 375 **6.27345** → step 450 **6.23990**（加权 6.23858，距 P2 的 6.2166 仅差 0.023）；zh 6.481 / en 5.877 / other 6.396，LM Top-1 11.62%，当前 lr 已降至 0.00136（后续退到 0.00015）。单窗 AST Top-1 近期 7.2%–8.4% 低位（与 use_cons 覆盖 AST 标签根因一致，待 A/B 复证）。

## [2027-01-01 10:31:50]
- **P3 尾段退火创全场最低 CE**：step 721/915（24.12M Token，预计 ~10:36:27 完）。step 600 等权 CE **6.18135** 首次跌破 P2；step 675 等权 CE 进一步降至 **6.16368（PPL 475.17，项目历史最低）**、加权 **6.17680**、zh **6.4117**（优于 P2 6.4173）/ en **5.8316**（优于 P2 5.8576）/ other **6.2832**（大幅优于 P2 6.4035），**三条语言线首次全部优于 P2 起点**，LM Top-1 **12.14%**（>P2 12.11%）。单窗 AST Top-1 10.26%（仍受 use_cons 覆盖影响）。

## [2027-01-01 10:37:25]
- **P3_sxpl_struct_30M DONE（10:36:30）创全场最佳语言成绩**：wall 1435.4s，精确 **29,982,720 Token**，0 NaN，`P3_sxpl_structural_tokens` 正式累加 29,982,720（四类正式训练 Token 合计 **274,235,392 ≈ 2.74 亿**）。终点 step 915：等权 `val_lm_ce` **6.14464**（PPL **466.21**，历史最低）、加权 **6.15186**，zh **6.3804** / en **5.7999** / other **6.2873**（三条语言线全部优于 P2 起点），LM Top-1 **12.24%**（独立 `sxpl_eval` 复测 CE 6.1446 / top1 12.89% 吻合）。单窗 AST Top-1 9.09%（use_cons 覆盖根因未改）。
- **`Eval_P3_final` 进行中（10:36:30 起）——预建 `eval/` 目录修复彻底生效**：`gates_P3_30M.json.manifold.json`（576KB）已成功落盘，`eval_P3_final.log` 显示：
  - Gate A `pass=1`（emb_PR 105.55，top10_share 0.132）；Gate B `token_x_token bmm = 0`（fixed_state 794,112 B）；**Gate C `causal_diff=0`、`argmax_same=1`、`grad_cos=0.9370`（优于 P2 0.9275），`state_sens` 64/256/1k/2k = 0.0380/0.0574/0.1184/0.1893（2K 比 P2 的 0.1447 提升约 31%）**；`.sxw roundtrip max diff = 0`。
  - 当前 `sxpl_eval.exe`（PID 20752）继续跑 Gate D / OOD / parity 等，后续还有 speed、infer_ood、infer_needle（打分脚本已修好）。

## [2027-01-01 10:38:00]
- **主代理官方口径同步与精确化（全部采信并核实）**：
  - P3 正式训练 DONE（`10:36:30` STAGE_DONE）：915 步、精确 **29,982,720 Token**、0 NaN、BLAPO ~1.97ms、wall 1435.4s（中位 ~22.7K tok/s，瓶颈在反向节点传播 GEMM 而非优化器）。训练内末点 CE macro **6.14464** / w 6.15186 / zh 6.38042 / en 5.79991 / other 6.28728（**属带近因效应的训练内 run_val，非冷启动权威**；权威冷启动 60 桶/加权多批次 CE 将由 `run_cold_lm_eval.py` 统一测 6 模型）。
  - **AST 饿死根因精确版（严禁说 AST 已正常回传）**：`model_train.cpp:213/270/288-298`，`joint` 下只要 `n_pairs>=8` + `allow_cons=1` + `B` 偶 + `L_seq<=512` 则 `use_cons` 恒 true（命中 9 个 c==6 结构桶【n_pairs 最小 129】+ 1 个 NLI 桶，共 10 桶）→ 整批填 cons 半句、`put_row(...,nullptr)` 置空 AST 标签 → RegMix/P3 结构桶 AST 监督微步数为 0，`loss_ast=0`、`loss_cons` 非零仅 ~1e-4。`struct_val_ast_top1` 在 7%–14% 波动是**未训练分类头漂移**；**RegMix 改 `struct_mult` 实际调的是 cons 配对分支频率而非 AST 监督强度**。
  - 154 题贪心 OOD 三臂 RegMix 严 EM 均 0%（开环与教师强制必须分开）。
  - **master 结束时 `state` 必为 `DONE_WITH_FAILURES`**（只因保留初跑 `Eval_P2_100M`/`Eval_Base_100M` 缺目录失败的历史标签），后续干净 GPU 补跑，非模型训坏。
- **watcher `PID 3344`（`watch_master_and_launch_post.py`）6 步串行链**：等 master 与所有 `sxpl_*.exe` 全退出后跑 `post_master_gpu_chain.py`：① `recover_eval_p2_base.py` 补 P2/Base 全评测 → ② `verify_and_fix_missing_evals.py` 查漏 → ③ `run_cold_lm_eval.py`（6 模型冷启动 60 桶权威 CE） → ④ `continuation_probe.py`（P2/P3/P5 256-token 续写，greedy + temp0.8/k40） → ⑤ `ast_starvation_ab_audit.py`（`allow_cons` 1 vs 0 各 200 步 = 各 6.55M Token，P2 权重+新 BLAPO） → ⑥ 汇总指标与 Gate/§12.2/§11.5 初判。
- **判分与终稿流程**：`gate_abcd_assess.py` 已收紧（Gate B#5 改 PARTIAL、去硬编码 256/1024/75%、补 Gate D#11 AGE 活跃宽度减 75%≥50% 与 #12 同等质量延迟目标判 NOT_MET 等），`build_final_report.py` 自检通过。post-chain 完后由主代理人工阅读续写/OOD 原文写 `final_qualitative_notes.json`，再 compile→gate→build `--final` 产出 `reports/FINAL_REPORT.md`，连同 `reports/DATA_SOURCES.md` 用 `present_files` 交付。主代理明确：在其发最终交付消息前我继续每 ~5 分钟汇报绝不停止。

## [2027-01-01 10:43:48]
- **P3 `gates_P3_30M.json` 完整落盘（10:43:04）——Gate D 与 OOD 硬结果出炉（含未达标项，如实记录）**：
  - 通过项：独立复测 CE **6.14465**（PPL 466.22，Top-1 **12.89%**）；Gate A pass=1（emb_PR 105.55）；Gate B bmm=0（0.794MB）；Gate C causal=0、grad_cos=**0.9370**、state_sens 64/256/1k/2k=0.038/0.057/0.118/**0.1893**；roundtrip diff=0；**CPU-HIP parity argmax 一致率 100%**（mean diff 0.004，max 0.0625）。
  - **Gate D / OASP/AGE 未达标（负加速）**：OASP 行数 **256 vs 1024**（结构 -75% 达成），但 **fwd+bwd 开 -5.48 比 = 229.82ms vs 关 217.89ms（慢了 5.47%，负加速）**；AGE 开 225.69ms vs 关 226.95ms（仅快 0.55%）。AGE 行为真实（turnover 0.897 vs 0、64-chunk 节点覆盖 97.85% vs 25%），但未转化为墙钟加速。
  - **OOD 与 AST 结果**：13,999 严格 OOD 教师强制（430 样本）答案 CE **6.7248**（PPL 832.8，token Top-1 **8.26%**，序列 EM 0）；OASP 开/关 CE 几乎无差（6.725 vs 6.728），AGE 开比关好 0.019 nats（6.725 vs 6.744）。240 条开环贪心 **EM 0/240、contains 0/240**（模板循环）；`ast_relation_7class` Top-1 **8.04%**（低于随机 14.3%，AST 监督饿死所致）。
  - `Eval_P3_final` 继续跑 `speed` → `infer_ood`（含已修复打分）→ `infer_needle`（将首次出 needle_score） → `P4_gates_microbench`（`test_model_gates` + `bench_wgrad`） → master 预期 `DONE_WITH_FAILURES` 收尾 → watcher `PID 3344`（已核实存活）在干净 GPU 自动串行跑 6 步接力。

## [2027-01-01 10:49:50]
- **Master 11 阶段全部走完（10:44:13 `SUITE_END`）**：最终 `state=DONE_WITH_FAILURES` 仅保留初跑 `Eval_P2_100M`/`Eval_Base_100M` 两条历史 FAILED 标签。`Eval_P3_final` DONE（wall 453.3s，所有子任务与打分 `rc=0`），`P4_gates_microbench` DONE（wall 9s，两个 exe `rc=0`）。
- **P3 首份 2K needle 与 OOD 分数落盘**：`needle_score_P3_30M.json` 40 条 **strict 密码准确率 = 0%、digit 准确率 = 0%**（128/512/1024/1800 四个位置段全 0，即便平均距离仅 156 token 也没复现出来；prefill 118.95ms，decode 2.93ms/tok）。`ood_score_P3_30M.json` 154 题严 EM 0%、contains 0%、char3-F1 0.0139（打分修复完全生效，`SCORE_DONE rc=0`）。独立速度：2K prefill 121.5ms（16,858 tok/s），decode 3.00→3.38 ms/tok（固定状态 0.794MB）。客观解读：Gate C 的 `state_sens` 证明状态编码了远端信息，但精确检索/密码复现与开环推理由此阶段训练预算决定尚未形成，二者分开写。
- **P4 微基准硬数据（`test_model_gates` + `bench_wgrad` 均 rc=0）**：
  - `[OP-PROF]` 定位训练反向瓶颈：`lin_wgrad_mid_2048x2048` **3.048ms** vs `lin_dgrad` **0.142ms**（慢 21.5 倍）；`lin_wgrad_dn_768x2048` **1.199ms** vs `dgrad` **0.022ms**（慢 54 倍）；`linear_wgrad_accum_768` 0.555ms vs `linear_wgrad_fast_768` **0.059ms**（fast 快 9.4 倍）。BLAPO 优化器只占 ~1.9ms/步（0.13%），瓶颈在 F32 wgrad GEMM。参数分布 `embed` 24.58M（占 55.6%）。
  - `bench_wgrad`：**BF16-C(b0)+add_to_F32** 相对 F32b1 精度 `relL2=0.000615`（可用），微基准提速 **2.5×–24.8×**（w_sx_mid 3.147→0.127ms 快 24.8×；w_sx_dn 1.051→0.046ms 快 22.8×；w_fc1 0.53→0.031ms 快 17.1×；w_emb 2.14→0.65ms 快 3.3×）。而朴素 `swap dwT+addT` 在 `w_emb` 暴雷至 **20.18ms**。口径：单次 GEMM 微基准，不等于整步同比提速。
- **干净 GPU 接力链已自动点火（10:45:23）**：watcher `PID 3344` 落盘 `post_master_chain.launched`，启动 `post_master_gpu_chain.py`（PID `20124`）→ 第①步 `recover_eval_p2_base.py`（PID `10936`）正在补跑 P2 `gates_P2_100M.json`（`sxpl_eval` PID `16640` 已过 Gate A/B/C 和 roundtrip=0，继续 Gate D/OOD/parity）。

## [2027-01-01 10:55:43]
- **Post-chain 第①②步完成（全 `rc=0`）**：`recover_eval_p2_base.py` 10:53:01 结束（wall 457.9s），P2 与 Baseline 的 `gates_*.json`、`speed_*.json`、`ood_score_*.json`、`needle_score_*.json` 全部落盘且打分 `score_rc=0`（09:36 的目录缺失问题彻底补平）。`verify_and_fix_missing_evals.py` 0.1s 完成，全部 `ALREADY_OK`。
- **P2 vs Baseline 补跑对照**：独立 Val CE P2 **6.2154** vs Base **8.1912**（低 1.976 nats）；Gate A 两者都 pass（SXPL emb_PR=121.8 无坍缩，Base emb_PR=333.6）；Gate B SXPL token×token bmm=0、固定状态 0.794MB vs Base bmm=48、外部 KV 25.17MB；P2 Gate C 因果/partial diff=0、roundtrip=0、parity argmax 100%。P2 Gate D OASP 开 226.8 vs 关 219.1ms，AGE 开 226.1 vs 关 239.6ms（波动量级）。AST 7 分类 P2 **8.08%**（低于随机 14.3%）。
- **开环 OOD 与 needle 三家对照**：P2、P3、Baseline 在 154 题 OOD（严 EM 均 0%，char3-F1 分别 0.0079 / 0.0139 / 0.0100）与 40 题 2K needle（严密码、纯数字准确率**全部为 0%**）上完全一致——当前训练量下开环结构化推理与精确密码检索能力均未涌现，不包装成达成。
- **decode 速度诚实对照**：2K needle 任务平均 decode：SXPL P2 **2.95ms/tok** / P3 2.93ms vs 基线（全量重算）**11.76ms/tok**（SXPL 快约 4 倍，且状态恒定 0.794MB vs 2K KV 25.17MB）；独立 speed L=2K decode：SXPL 3.04ms vs 基线 full-recompute 10.09ms（快 3.3×）；但短上下文 L=128/512 基线全量重算 decode（1.80/2.90ms）快于或与 SXPL（2.89/3.22ms）相当。基线 `decode` 必须标注 full-recompute 口径。
- **第③步 `run_cold_lm_eval.py` 正在跑（PID 3820，10:53:01 起）**：每模型 5 个口径（`macro20` 60 桶、`lang_w200` 边际加权 200 桶、zh/en/other 各 3 遍）。P2 已出：`macro20` CE **6.19836**（top1 12.55%），`lang_w200` CE **6.17007**（PPL 478.2，top1 13.23%），`zh` CE **6.38999**（top1 12.44%，已低于 bigram 6.4755）；正在跑 P2 `en`，6 模型预计 ~11:06–11:08 跑完。

## [2027-01-01 10:57:44]
- **主代理 10:58 同步（本机实测 10:57–10:58 交叉核实）融入汇报**：
  - Post-chain 第①②步全 `rc=0`（主代理再次确认 8 类文件非空、打分全过）。P2/P3/Baseline 的 `mask_recover` 口径明确：P3 遮蔽恢复 top1 **5.57%** vs P2 **2.77%**（翻倍，recover 辅助头确实学到东西）；Baseline 的 `mask_recover=-1` 是“未启用该辅助头”哨兵值（非负精度），终稿如实写未启用。
  - 三家 2K needle 严格密码全 0%（对照 §11.5 ≥85% 研发阈值一律判 `NOT_MET`）；OOD 严 EM 全 0，char3-F1 基线 1.0% / P2 0.79% / P3 1.49%。
  - `DATA_SOURCES.md` 已完成终稿精修（实测 67,881 字节，6 章）：含精确 slug、415,626 去重仓库与 26 parquet 修复、418 本公版书全列+25 本代表、第六章结构化 6+1 能力×4 来源实测矩阵（program 236,182 / natural_extract 183,451 / manual 126,293 / real_kg 165,575）、2B 目标 vs 已训 274,235,392 Token 严格区分及 3 个超 `max_epochs=6` 格子提示。
  - `use_cons` AST 饿死根因做实确定性证据：`schedule_train.tsv` 第 8 列核实 **9 个 `c==6` 桶（n_pairs 129–181,484）+ 1 个 `l=0,c=5,sigma=0` 对话桶（n_pairs=1098）= 共 10 桶**满足 `n_pairs>=8`；抽中 `c==6` 必触发 `use_cons` 把 AST 标签抹成 -1（RegMix 5% 22 次、10% 45 次、P3 46 次全被抢占），正式日志 `loss_ast>0` 行数为 **0**；实测 `loss_cons>0` 的步 100% 落在 deficit 模拟的 `use_cons` 步集合内（如 P3 step391 为 `b=15` 对话配对桶，`loss_cons=9.077e-5, ast=0`）。
- **冷启动 CE 实时进展（实测 `cold_lm_summary.json`）**：P2 五项全齐——`macro20` **6.19836**、`lang_w200` **6.17007**、`zh` **6.38999**、`en` **5.80496**、`other` **6.47065**；P3 已出 `macro20` 冷启动 CE = **6.12635**（比 P2 低 0.072 nats，继续改善），正在跑 P3 后续子集，随后 P5 与 RegMix 三臂。主代理预计整条 post-chain 还需约 35–50 分钟完成。

## [2027-01-01 11:03:44]
- **第③步冷启动 LM 评测接近收官（已到 RegMix 5%→10%）**：
  - 已全齐 5 项的 SXPL 模型冷启动 CE：
    - P2：`macro20` **6.19836**（top1 12.55%）、`lang_w200` **6.17007**（top1 13.23%），zh/en/other = 6.3900 / 5.8050 / 6.4707。
    - P3：`macro20` **6.12635**（top1 12.77%）、`lang_w200` **6.11140**（PPL 450.97，top1 13.51%），zh/en/other = **6.3487 / 5.7391 / 6.3615**（三线全部低于 bigram 6.4755！）。
    - RegMix 2%：`macro20` **6.19155**、`lang_w200` **6.15680**，zh/en/other = 6.4257 / 5.7860 / 6.4388。
    - RegMix 5%：`macro20` **6.17593**（其余正在跑），RegMix 10% 待跑。
  - **P5 基线冷启动**：`macro20` **8.18047**（top1 3.85%）、`lang_w200` **8.16726**（top1 4.49%）；P5 只跑这两项是脚本 `full=False` 的显式设计（`zh/en/other` 仅对 `full=True` 的 5 个 SXPL 模型跑，修正前次说的分语言 18 批笔误：实际 zh 18 批、en 21 批、other 21 批）。
  - **核心横向差**：同 1 亿 Token 冷启动 `lang_w200`：P2 比基线低 **1.997 nats**（6.1701 vs 8.1673）；P3 比 P2 再低 **0.059 nats**（6.1114 vs 6.1701）。遮蔽恢复 top1：P2 2.70% → P3 5.41%（RegMix 2% 5.21%），recover 头学到真实能力。基线 `-1` 为未启用哨兵。
- 下一步第④步 256-token 双模式自然文本续写、第⑤步 `allow_cons` AST A/B 各 200 步干净 GPU 因果对照（诊断 Token 单列）。

## [2027-01-01 11:09:55]
- **第③步冷启动 LM 全部 `rc=0` 收官（11:08:33，wall 932.4s）**：`lang_w200` 冷启动边际加权 CE 最终全表——基线 P5 **8.16726**（top1 4.49%）、P2 **6.17007**（13.23%，比基线低 **1.997 nats**）、P3 **6.11140**（13.51%，P3 的 zh/en/other 冷测 6.3487/5.7391/6.3615 全部低于 bigram 6.4755）、RegMix 2% **6.15680**、RegMix 5% **6.15715**、RegMix 10% **6.17149**（RegMix 三臂差距仅 0.015 nats，且均不及 P3）。`macro20`：基线 8.1805、P2 6.1984、P3 6.1264。遮蔽恢复 top1：P2 2.70% → P3 5.41%、RegMix 5.21%–5.52%。
- **第④步 256-token 自然文本续写已出 4/6 组（16 题多领域 prompt，P3 两组在跑）**：
  - **P5 基线**：greedy `loop_rate=0%`、unique_ratio 0.2545、mean_tokens 172.75；t08_k40 `loop_rate=0%`、unique_ratio 0.4962。但读原文发现输出是**跨语言高频碎片/符号拼接的词沙拉**（如 `E 逆回 L标签 S 脊P ... 项目 on the ...`），不成句——`loop_rate=0` 只是因为近似均匀采样难出周期块，绝非质量好。
  - **P2 SXPL**：greedy **`loop_rate=100%`（16/16 全陷重复循环）**、`mean_unique_token_ratio=0.0634`（原文如 `，在上午的，在上午的…`、连续 `”“”“”` 标点自锁）；**t08_k40 后 `loop_rate` 大幅降到 18.75%（3/16）**、`unique_ratio` 升到 **0.345**，能生成局部像样中文短句片段（但语义松散、仍混有 URL/数字代码段或段尾引号循环）。说明 SXPL 教师强制 CE 优势未转化为稳健自回归长程生成（局部搭配吸引子强、全局篇章规划弱），与 OOD/needle 开环 0% 同属一个层面的短板。

## [2027-01-01 11:15:41]
- **第④步 256-token 续写全部 6/6 组 `rc=0` 完成（11:09:48，wall 75.0s）**：
  - P3 greedy：`loop_rate=87.5%`（14/16）、unique_ratio 0.0635、mean_tokens 224.31（原文仍见 `想想想想…你你你`、`中国经济发展发展` 与引号自锁）；
  - P3 `t08_k40`：**`loop_rate=6.25%`（仅 1/16 循环，SXPL 最低）**、unique_ratio 0.3435、mean_tokens 238.5——15/16 不陷硬循环，能生成中文口语句法片段，但语义松散、仍混浮点数字串或局部标点重复。
  - 对比全表循环率：基线 greedy/t08 均 0%（但原文是跨语言碎片词沙拉）、P2 100%→18.75%、P3 87.5%→**6.25%**（P3 在两种解码下循环率均比 P2 再降 12.5 个百分点）。
- **第⑤步 AST 饿死因果 A/B 开跑（PID `20584`，11:09:48 起）**：
  - 两臂统一从 P2 `final.sxw` + 全新 BLAPO 起步，`stage_lw=joint, lr=0.003, min_lr_ratio=0.2, cosine, warmup_steps=10, struct_mult=1.0, B=64, max_steps=200`（各 6,553,600 Token），`seed=20261214`，唯一变量 `allow_cons`。
  - **第一臂 `audit_ast_joint_consON`（`allow_cons=1`）已跑完 200/200 步**（wall 312.7s，22,756 tok/s，BLAPO ~1.9ms，0 NaN）：**41/41 个 `log_every=5` 记录点 `loss_ast` 全部为 `0`**；`loss_cons>0` 仅 step 151 一次（`0.000161`）；终点训练内 val `CE=6.2273, struct_ast_top1=8.16%`（与正式 P3/RegMix 的 AST 饿死现象完全一致）。
  - 第二臂 `allow_cons=0` 随后自动开跑，用于验证关掉 cons 抢占后 `loss_ast` 恢复非零。诊断 Token（每臂 6,553,600）单列，不并入正式预训练账本 `274,235,392`。
- 主代理于 11:14:10 刷新 `final_artifact_verification.json` 与 `final_self_check.json` 并行验证报告链路。

## [2027-01-01 11:21:48]
- **Post-Chain 自动链 100% 完成（11:20:51 `ALL_POST_MASTER_CHAIN_DONE`）**：`ast_starvation_ab_audit.py` rc=0（wall 663.0s）后，`compile_final_report_metrics.py`、`gate_abcd_assess.py`、`build_final_report.py` 全部秒级 rc=0；健康检查 `total_checked=22, missing=[]`。当前所有 GPU exe 与 post-chain Python 进程已全部退出，GPU 空闲干净，进入主代理人工审阅与最终交付阶段（主代理未发结束指令前我们继续 300s 汇报循环）。
- **AST 饿死因果 A/B 正式判定 `SUPPORTED`（因果铁证闭环）**：
  - 统一从 P2 `final.sxw` + 全新 BLAPO 起步各 200 步（各 6,553,600 Token，0 NaN）。`consON`（`allow_cons=1`）41 个日志点 `loss_ast` 全为 0；`consOFF`（`allow_cons=0`）在 step 151（当批抽中结构 AST 桶的同一采样点）得到 `loss_ast=1.9443, loss_cons=0`（而 `consON` 同一 step 151 是 `loss_ast=0, loss_cons=0.000161`）——因日志 `loss_ast` 为单批微步瞬时值，只在 AST 标签桶非零，单点受控对比极其干净。
  - 验证集 AST Top-1：`consON` 5.59%→10.49%→8.62%→**8.16%**（低于随机 14.29%）；`consOFF` 9.32%→**21.68%**→18.18%→**17.95%**（全程高于随机）。终点差 **+9.79pp**，且 `consOFF` 的 LM CE 更好（6.2154 vs 6.2273）。证明默认 `use_cons` 挤占 AST 监督，且关掉 cons 后 AST 立刻可学。
- **收紧版 Gate 最终判分（`gate_assessment.json`）**：Gate A–D 共 33 项 = **25 PASS / 3 PARTIAL / 5 NOT_MET / 0 缺失**。3 个 PARTIAL 为 Gate B#5（AST 传播机制在、正式训练监督被饿死）、C#2（续写——主代理人工亲读覆写为 PARTIAL，不采纳只看长度/周期率的自动 PASS）、D#7（CPU/HIP parity 过，CUDA 无硬件实测）；5 个 NOT_MET 为 C#3（短文本关系）、C#4（多步逻辑）、C#6（2K needle 检索）、D#10（内核融合加速比仅 1.057x）、D#12（同等质量下推理延迟优势未达 10%）。§12.2 三项全 PARTIAL。§11.5 十项研发目标 = 0 PASS / 8 NOT_MET / 2 未验收（改写/摘要无专项测试集不编造分数）。
- **终稿产物状态**：`final_qualitative_notes.json`（主代理 11:14:10 手写）与最新指标全部合入 `FINAL_REPORT_DRAFT.md`（11:20:51，128,365 B，自检 0 缺判、0 残留标记、6 模型冷启动齐全）。等主代理审阅后跑 `--final` 出终稿 `FINAL_REPORT.md` 并连同 `DATA_SOURCES.md` 交付。
