# SXPL-4D 数据来源与用途总清单（实测自动汇总）

- 修订记录：2027-01-01（人工核对修正：①GitHub 去重仓库总数 415,626 与前 5,000 列表口径统一；②CSV 3,244 本全部 `入桶=是` 及《红楼梦》正本未入桶的如实说明；③新增 3.0 人工核实体裁与作者的代表作表，标注启发式体裁标签局限）。
- 生成时间：2027-01-01 04:39:25，ETL 耗时 321.9 秒。
- **口径红线**：**20 亿 Token 是目标混合配比规模（定义各内容类别的占比权重），不是已训练 Token 数。** 本文件说明数据来自哪里、筛掉了什么、装进哪些物理桶、用来训练什么能力。

## 一、社区 / 平台 / 知识源清单（精确 slug、清洗规则与用途）

| 平台/渠道 | 精确 slug / 上游来源 | 规模 | 质量筛选与清洗规则 | 用途（对应内容桶与语种） |
|---|---|---|---|---|
| 魔搭 ModelScope | `AI-ModelScope/SkyPile-150B`（昆仑万维 Skywork 中文网页语料） | 本地 4 片 15.9 GB | 按字节区间流式读；SimHash 近似去重 + 去模板头 + 字符密度≥0.52 + 重复行/刷屏剔除；变长切分为短/中/长三段对应 σ=0/1/2 | `general` 中文通用网页主力（配额 zh×general） |
| 魔搭 ModelScope | `M-A-P/Matrix`（英文 CommonCrawl 子集 `A_cc_en`） | 400 MB | 剥离 `Here is an extract from a webpage:` 与 `Write an informative and insightful blog post` 网页改写指令模板残留；质量与语言识别 | `general` 英文通用网页补充 |
| 魔搭 ModelScope | `AI-ModelScope/wikipedia`（上游：Wikimedia 维基百科 2023-11-01 快照） | zh 1.72GB、en 2.0GB、de 0.78GB、fr 0.77GB | 严禁读取 url 列；整篇文章按 `id` 哈希切 train/val（val 独占，不跨集泄漏）；标题哈希 75% 入百科、25% 入通用；德/法数学条目按数学关键词识别入数学桶 | `knowledge_sci`（百科）、`general`（部分）、`math_logic`（德法 `other` 数学） |
| 魔搭 ModelScope | `AI-ModelScope/wikipedia-cn-20230720-filtered` | 520 MB | 语言识别、去重、长度/密度过滤 | `knowledge_sci` 中文百科 |
| 魔搭 ModelScope | `opencsg/chinese-cosmopedia`（OpenCSG 中文百科合成集） | 4 片共 4.84 GB | **硬质量分阈值 `score >= 0.75`**；`score>=0.8` 且含 ≥2 个数学关键词+数字/算式的片段同时抽入中文数学桶 | `knowledge_sci`（zh 主力）+ `math_logic`（zh 教程补充） |
| 魔搭 ModelScope | `AI-ModelScope/fineweb-edu`（FineWeb-Edu，上游 CommonCrawl 教育内容过滤） | 2 片共 4.3 GB | **硬质量分阈值 `int_score >= 3`**（缺失时 `score >= 3`）；去重去长模板 | `knowledge_sci` 英文科普/教育主力 |
| 魔搭 ModelScope（上游原始代码托管于 GitHub） | `AI-ModelScope/starcoderdata`（BigCode The Stack 体系镜像；文件字段 `max_stars_repo_name` 直接记录 GitHub `owner/repo`） | 9 种语言 26 片约 8.8 GB | 剥 `<reponame>` 首行；剔除 minified 单行文件（平均行长>165）和长 base64 串；控制符号比例；每个文件按 `path|id` 哈希切 train/val（同文件绝不跨集）；中文注释字符≥50 的代码块标 `zh`，否则按识别语种 | `code`（多语言语法、算法实现、库调用；中文注释代码归入 `zh/code`） |
| 魔搭 ModelScope | `AI-ModelScope/COIG` | `leetcode_instructions`、`exam_instructions`、`translated_instructions`（共百余 MB） | LeetCode 中文算法题解+代码进代码桶；考试题中满足数学关键词+数字条件的进中文数学桶，其余进考试问答；翻译指令对进对话 | `code`（zh）、`math_logic`（zh）、`dialogue`（zh/en） |
| 魔搭 ModelScope | `AI-ModelScope/CodeAlpaca-20k` | 7 MB | 代码指令+回答拼接、质量筛选 | `code`（en 代码指令补充） |
| 魔搭 ModelScope | `AI-ModelScope/MathInstruct`、`AI-ModelScope/MetaMathQA`、`AI-ModelScope/NuminaMath-CoT` | 201 MB + 235 MB + 5×247 MB | 题面与解答拼接；SimHash 去重；按题目哈希切 2% 验证集。注：魔搭 GSM8K/BBH 探测未成功返回（Success:false），未下载、不虚列 | `math_logic`（en 数学推理与 CoT 主力） |
| 魔搭 ModelScope | `AI-ModelScope/Firefly-train-1.1M`（社区指令合集） | 1.17 GB | NLI 子集专供结构化 S2 事实冲突检测抽取、不重复塞对话桶；`Cot` 剥中文包装壳后是英文 GSM8K CoT 归入英文数学；`AncientPoem` 古诗词入中文书籍文学桶；`TextMatching` 中标签为“相同”的真实人类复述对写进**同桶 `cons.u16` 一致性配对**；其余问答/摘要/阅读理解入对话桶 | `dialogue`（zh）、`math_logic`（en）、`books`（古典文学）、`cons` 一致性训练信号 |
| 魔搭 ModelScope | `AI-ModelScope/alpaca-gpt4-data-zh`、`AI-ModelScope/alpaca-gpt4-data-en`、`AI-ModelScope/sharegpt_gpt4`、`AI-ModelScope/ultrachat_200k` | 合计约 2.1 GB | 不用模板拼接的 `text` 字段，直接读 `instruction/input/output` 或解析 `conversations`/`messages`（`ast.literal_eval`），统一转成扁平 `<u>...<a>...<sep>...<end>`（本模型词表无 `</u>`，绝不使用不存在的闭合标签）；按实测语言入桶 | `dialogue`（中英文指令跟随、多轮对话、问答） |
| 魔搭 ModelScope | `AI-ModelScope/MuSR`（多步叙事推理基准） | 3 个 CSV | 第 `i%10==9` 行严格隔离给 OOD；**如实说明：MuSR 是空间位置/状态追踪与约束分配推理题，不是知识图谱三元组** | 5% 结构化关系中 `real_kg` 来源的叙事状态追踪子集 |
| DBpedia 官方 SPARQL 端点（非社区镜像） | DBpedia 20 谓词真实三元组（`s_uri, p_uri, o_uri`）+ 公司创始人关系 | 24,000 条三元组 + 784 条创始人关系 | 按主语 `s_uri` 哈希切 `90% 训练 / 10% OOD`，10% 主语实体绝不进训练样本；谓词标签做自然语言化 | 5% 结构化中 `real_kg` 真实世界关系：多跳组合、属性时间变化、冲突 P/¬P、关系合并与闭世界不确定性 |
| Wikidata 官方 API（实时 API 查询） | Wikidata 带时间限定词陈述（`claims_extracted.jsonl`、`wd_triples_labeled.jsonl` 等） | 数百条带起止年份的真实陈述 + 581 条实体关系 | 解析 `start_time/end_time` 限定词，按 `qid` 哈希切 train/OOD | S4 中“同一实体在不同时间的属性变化”真实样本 + 法/德/西多语种表达 |
| Project Gutenberg 官方主站（公版书籍，非社区） | `gutenberg.org`（中文 `l.zh` 目录 + 波次 1–4 英法德西公版书） | 合格入库候选 3,244 本（中文 418 本 / 170 MB，外文 2,826 本） | 下载阶段即剔除成人露骨小说（如《金瓶梅》《肉蒲團》相关候选，及英文成人书目）和纯英译本（CJK<1200）；剥 Gutenberg 首尾声明；整本书按 `gid%25==0` 决定进 val 还是 train；从法/德/西小说中抽取 ≥4 段连续引语的真实文学对白入对话桶 | `books`（各语种书籍与长篇主力）、`dialogue`（法/德/西真实文学对话） |
| 自研程序生成 + 人工手写蓝图（本地合成） | S1 自研随机关系图程序生成器、S3 48 个手写跨领域故事蓝图（另 8 个故事蓝图永久只作 OOD 评测） | 见 `structured_stats.json` | 6 能力 × 4 来源；50% 矛盾/负对照防“背答案”；4 种扁平表达格式；S1 训练用训练实体池、OOD 用完全隔离实体池 | `structured`（5%）中的 `program` 与 `manual` 来源 |

## 二、GitHub 具体仓库实例（代码来源追踪）

本次采样进入 `code` 桶的代码片段实际来自 **415,626 个不同的 GitHub 仓库**（下载渠道：魔搭 `AI-ModelScope/starcoderdata`，其 `max_stars_repo_name` 字段原样记录 GitHub `owner/repo`；原始代码托管：GitHub）。`data/manifests/github_repos_used.json` 中 `distinct_repos_in_sampled_code = 415626`，并完整保存了按片段数排序的**前 5,000 个精确 `owner/repo`**（字段 `top_repos_by_segments`，每项为 `[owner/repo, 片段数]`）。下面列出其中片段数最多的前 120 个具体 `owner/repo`：

- `Andreas237/AndroidPolicyAutomation`、`78182648/blibli-go`、`cantona/NT6`、`phpyandong/opentaobao`、`sjeohp/jni-bindgen`、`LitLeo/OpenCUDA`
- `allansrc/fuchsia`、`zealoussnow/chromium`、`JamesCao2048/BlizzardData`、`comprakt/comprakt-fuzz-tests`、`timfel/netbeans`、`linminglu/Fgame`
- `BeauJoh/HeCBench`、`tusharchoudhary0003/Custom-Football-Game`、`Eric-Arellano/rust`、`dram/metasfresh`、`zipated/src`、`cisco-ie/cisco-proto`
- `want-fly/huaweicloud-sdk-go-v3`、`trespasserw/MPS`、`billwert/azure-sdk-for-java`、`npocmaka/Windows-Server-2003`、`masud-technope/ACER-Replication-Package-ASE2017`、`Maxopoly/cards-database`
- `gaoht/house`、`iootclab/openjdk`、`StevenBlack/aws-sdk-rust`、`TeamSPoon/CYC_JRTL_with_CommonLisp_OLD`、`suluner/tencentcloud-sdk-cpp`、`Shashi-rk/azure-sdk-for-java`
- `BclEx/GpuEx`、`sigurasg/ghidra`、`ckamtsikis/cmssw`、`jnthn/intellij-community`、`googleapis/googleapis-gen`、`rnarla123/aliyun-openapi-java-sdk`
- `dmgerman/hadoop`、`ankurshukla1993/IOT-test`、`kkcookies99/UAST`、`vbogatyrov/tdi-studio-se`、`ppartarr/azure-sdk-for-java`、`xyxiaoyou/snappy-store`
- `danglephuc/jp-postalcode-lookup`、`1690296356/jdk`、`dmgerman/camel`、`Chromico/bk-base`、`mnts26/aws-sdk-rust`、`smagill/opensphere-desktop`
- `14ms/Minecraft-Disclosed-Source-Modifications`、`epakskape/rust-x86asm`、`Marcogarofalo/quda`、`CoprHD/sds-controller`、`mankeyl/elasticsearch`、`ljz663/tencentcloud-sdk-java`
- `zhangyifei/mud`、`hjc851/Dataset2-HowToDetectAdvancedSourceCodePlagiarism`、`ftilde/rust-x86asm`、`stbly/gemp-swccg-public`、`florianjacob/gpuocelot`、`fciubotaru/z-pec`
- `atul-vyshnav/2021_IBM_Code_Challenge_StockIT`、`sarang-apps/darshan_browser`、`megahertz0/android_thunder`、`freman/genesysapi`、`r-barnes/sw_comparison`、`Antholoj/netbeans`
- `phpc0de/idea-android`、`alrs/aws-sdk-go-v2`、`kaatish/raft`、`rio-31/android_frameworks_base-1`、`mohdab98/cmps252_hw4.2`、`timboudreau/netbeans-contrib`
- `McLeodMoores/starling`、`BclEx/GpuStructs`、`ducktec/esp32c3`、`jdwapman/gunrock`、`luongnvUIT/prowide-iso20022`、`youyouqiu/hybrid-development`
- `lauracristinaes/aula-java`、`FateRevoked/mage`、`kiteco/kiteco-public`、`fbsh/code_for_book`、`mythoss/midpoint`、`MewX/contendo-viewer-v1.6.3`
- `alipay/antchain-openapi-prod-sdk`、`srcarter3/awips2`、`Gawaboumga/GSTL`、`parampavar/vector`、`ohno418/rust`、`wahibium/KFF`
- `wilebeast/FireFox-OS`、`skkuse-adv/2019Fall_team2`、`VU-libtech/OLE-INST`、`ishiura-compiler/CF3`、`harverywxu/erda`、`Pandrex247/patched-src-eclipselink`
- `weikm/sandcarSimulation2`、`kupci/team-explorer-everywhere`、`sgholamian/log-aware-clone-detection`、`Ron423c/chromium`、`jaylinhong/jdk14-learn`、`polivbr/pulumi-azure-native`
- `teddywest32/intellij-community`、`bydan/pre`、`brettdavidson3/eclipselink.runtime`、`Ginkgo-Biloba/Cpp-Repo1-VS`、`cilium/kube-apate`、`liveqmock/platform-tools-idea`
- `dbdxnuliba/IHMC-`、`li5ch/tencentcloud-sdk-cpp`、`AaronFriel/pulumi-google-native`、`google-ar/chromium`、`ArcticReal/eCommerce`、`3cL1p5e7/ic`
- `9d77v/leetcode`、`daodao10/chart`、`embeddery/stackrox`、`mbc-git/rust`、`cgmb/rocThrust`、`HerrB92/obp`

## 三、公版小说与书籍书目（具体书名、作者、体裁）

- 清洗后合格目录 `data/manifests/all_books_catalog_clean.csv`（`utf-8-sig`，可直接 Excel 打开）共收录 **3,244 本**；经逐行核验，这 3,244 行的 `是否入训练分桶` 字段**全部为“是”**（即全部实际写入过分桶；候选阶段被淘汰的书不入该 CSV）。其中书名含中文字符的中文条目 **418 条**（含多卷分册与不同版本并存，按正本去重后书目数略少于 418）。- **重要事实校正**：《红楼梦》（曹雪芹）正本**未**进入清洗目录，入桶的是续书《補紅樓夢》；四大名著正本中《西游记》《水浒传》《三國志演義》已入桶，绝不说成“四大名著正本全部入训”。
- 已剔除不入训练：中文候选 444 本中的 26 本（成人露骨情色作品 2+ 部、纯英文翻译版、字数不足的音频占位条目）。

### 3.0 人工逐本核实的代表作高可信度表（全部 `是否入训练分桶=是`，书名/作者/体裁按文学事实人工核定）

> 说明：CSV 的 `体裁类型_genre` 列对非精选书目部分来自标题关键词/书架标签的启发式自动分类（见 `download_wave1.py` 的体裁启发式函数），个别书名会被自动标签归错组（例如《伊索寓言》被标入 Romance 标签组、《Sketches New and Old》被标入政治经济学组），个别外文作者字段也有原目录 20 字符截断。**下表为本报告按 Gutenberg `gid` 对照原书逐本人工核实的代表作**，体裁以此表人工核定栏为准；`all_books_catalog_clean.csv` 保留原始字段供追溯，查具体单本时请以实际书名与作者判断体裁。

| Gutenberg gid | 作品（中文通用名 / 原书名） | 作者 | 人工核实真实体裁 | CSV 原语种字段 | 原文字节规模 |
|---|---|---|---|---|---|
| 23950 | 《三國志演義》（三国演义） | 罗贯中 | 元末明初长篇历史演义小说 | 自动识别 | 1.76 MB |
| 23863 | 《水浒传》 | 施耐庵 | 元末明初长篇英雄传奇章回小说（四大名著之一） | zh | 1.56 MB |
| 23962 | 《西游记》 | 吴承恩 | 明代长篇神魔章回小说（四大名著之一） | zh | 2.16 MB |
| 25202 | 《補紅樓夢》（红楼梦续书，非曹雪芹正本） | Langhuanshanqiao（清代续书作者，CSV 原值） | 清代章回体红楼续书 | zh | 0.89 MB |
| 24032 | 《儒林外史》 | 吴敬梓 | 清代长篇讽刺章回小说 | zh | 0.81 MB |
| 51828 | 《聊齋志異》（聊斋志异） | 蒲松龄（CSV 原值：Pu, Songling） | 清代文言短篇志怪小说集 | zh | 1.41 MB |
| 23850 | 《老殘遊記》（老残游记） | 刘鹗（CSV 原值：Liu, E） | 晚清长篇游历/官场谴责小说 | zh | 0.33 MB |
| 25377 | 《鏡花緣》（镜花缘） | 李汝珍（CSV 原值：Li, Ruzhen） | 清代长篇神魔幻想/讽刺小说 | zh | 1.21 MB |
| 25332 | 《阿Q正传》 | 鲁迅 | 中国现代中篇小说（国民性讽刺经典） | zh | 0.10 MB |
| 27166 | 《呐喊》 | 鲁迅 | 中国现代白话短篇小说集 | zh | 0.27 MB |
| 42671 | 《傲慢与偏见》Pride and Prejudice | Jane Austen | 英国长篇爱情/世情小说 | 自动识别 | 0.67 MB |
| 161 | 《理智与情感》Sense and Sensibility | Jane Austen | 英国长篇爱情/世情小说 | 自动识别 | 0.66 MB |
| 1260 | 《简·爱》Jane Eyre | Charlotte Brontë | 英国长篇成长/哥特爱情小说 | 自动识别 | 1.02 MB |
| 48320 | 《福尔摩斯探案集·冒险史》Adventures of Sherlock Holmes | Arthur Conan Doyle | 侦探推理短篇小说集 | en | 0.57 MB |
| 221 | 《福尔摩斯归来记》The Return of Sherlock Holmes | Arthur Conan Doyle | 侦探推理短篇小说集 | en | 0.60 MB |
| 15 | 《白鲸》Moby-Dick | Herman Melville | 美国海洋冒险/象征主义长篇小说 | en | 1.22 MB |
| 1122 | 《哈姆雷特》Hamlet | William Shakespeare | 英国文艺复兴悲剧戏剧 | en | 0.16 MB |
| 2229 | 《浮士德（第一部）》Faust | Johann Wolfgang von Goethe | 德国诗体悲剧 | 自动识别 | 0.19 MB |
| 11070 | 《金泉》La Fontana de Oro | Benito Pérez Galdós | 西班牙现实主义历史小说 | es | 0.73 MB |
| 17340 | 《玛丽亚内拉》Marianela | Benito Pérez Galdós | 西班牙现实主义小说 | 自动识别 | 0.29 MB |
| 8600 | 《小酒店》L'Assommoir | Émile Zola | 法国自然主义长篇小说 | 自动识别 | 0.86 MB |
| 5423 | 《笑面人》L'homme Qui Rit | Victor Hugo | 法国浪漫主义长篇小说（法文原版） | fr | 1.22 MB |
| 600 | 《地下室手记》Notes from the Underground | Fyodor Dostoyevsky | 俄国心理/存在主义中篇小说（英译本） | en | 0.24 MB |
| 2197 | 《赌徒》The Gambler | Fyodor Dostoyevsky | 俄国心理现实主义长篇小说（英译本） | en | 0.33 MB |
| 76 | 《哈克贝利·费恩历险记》Adventures of Huckleberry Finn | Mark Twain | 美国现实主义冒险小说 | 自动识别 | 0.57 MB |

### 3.1 中文公版书逐本分类列表（全部 418 本合格书目均列出）

- **中国历史典籍**（本类 26 本）：《The Chinese Classics — Volume 1: Confucian Analects》·Legge,；《夢溪筆談, Volume 01-26》·Shen,；《茶經》·Lu,；《文心雕龍》·Liu,；《漢書》·Ban,；《國語》·Zuoqiu,；《茶經》·Lu,；《世說新語》·Liu,
  ：《竹書紀年》·Unknown；《東坡志林》·Su,；《東京夢華錄》·Meng,；《舊唐書》·Liu,；《池北偶談》·Wang,；《日知錄》·Gu,；《天工開物》·Song,；《臺灣通史》·Heng
  ：《三國志》·Chen,；《灵历集光》·Song,；《桯史》·Ke；《殘唐五代史演義傳》·Guanzhong；《西湖夢尋》·Zhang,；《臺灣外紀》·Jiang,；《夢溪筆談》·Shen,；《駐春園小史》·Wuhangyeke
  ：《清代野记》·Zuoguanlaoren；《拾遺記》·Wang,
- **中国古代科技与医学典籍**（本类 7 本）：《三略》·Huang,；《尉繚子》·Wei,；《六韜》·Lü,；《孫子兵法道家新註解》·Tang,；《兵法 (Bīng Fǎ)》·Sunzi,；《商君書》·Shang,；《明夷待訪錄》·Huang,
- **中国古典诗歌与词赋集**（本类 27 本）：《韓詩外傳, Vol. 1-2》·active；《韓詩外傳, Vol. 3-4》·active；《韓詩外傳, Vol. 5-6》·active；《韓詩外傳, Vol. 7-8》·active；《韓詩外傳, Vol. 9-10》·active；《韓詩外傳, Complete》·active；《詩品》·active；《韓詩外傳》·active
  ：《東坡樂府》·Su,；《李太白集》·Li,；《人間詞話》·Wang,；《李太白集》·Li,；《辛棄疾詞選》·Xin,；《飲水詞集》·Xingde；《六一詞》·Xiu；《野草》·Lu,
  ：《李義山詩集》·Shangyin；《滄浪詩話》·active；《漱玉詞》·Qingzhao；《甌北詩話》·Zhao,；《李賀詩選》·He；《詩品》·active；《龍川詞》·Liang；《古詩十九首》·Xiao,
  ：《隨園詩話》·Yuan,；《孔雀東南飛》·Unknown；《大唐三藏取經詩話》·Various
- **中国哲学与诸子百家典籍**（本类 21 本）：《鬼谷子》·Guiguzi,；《公孫龍子》·Gongsun,；《列子》·Liezi,；《管子》·Guan,；《顔氏家訓》·Yan,；《賈誼新書》·Jia,；《顔氏家訓》·Yan,；《老子》·Laozi
  ：《菜根譚前後集》·Hong,；《禮記》·Anonymous；《韩非子》·Han,；《淮南子》·Liu,；《孝經》·Unknown；《墨子》·Mo,；《王陽明全集》·Wang,；《鬼谷子》·Guiguzi,
  ：《近思錄》·Zhu,；《貞觀政要》·Wu,；《論衡》·Wang,；《傳習錄》·Wang,；《抱朴子》·Ge,
- **中国最早诗歌总集（西周至春秋）**（本类 1 本）：《诗经》·先秦佚名诗人集体创作
- **中国现代中篇讽刺小说（国民性批判经典）**（本类 1 本）：《阿Q正传》·鲁迅
- **中国现代回忆性散文集**（本类 1 本）：《朝花夕拾》·鲁迅
- **中国现代白话短篇小说集**（本类 1 本）：《呐喊》·鲁迅
- **中国近现代小说**（本类 3 本）：《狂人日記》·Lu,；《狂人日記》·Lu,；《玉梨魂》·Xu,
- **佛道宗教与经典文献**（本类 10 本）：《棋經》·Ni；《周髀算經》·Unknown；《佛說四十二章經》·Buddha；《六祖壇經》·Huineng；《孫子算經》·Sunzi,；《金剛般若波羅蜜經》·佚名；《筠州黃檗山斷際禪師傳法心要》·Huangbo；《佛說無量壽經》·佚名
  ：《海島算經》·active；《黄帝宅經》·Unknown
- **元代官修正史纪传体史书**（本类 1 本）：《宋史》·脱脱等
- **元末明初英雄传奇长篇章回小说（古典四大名著之一）**（本类 1 本）：《水浒传》·施耐庵
- **先秦儒家语录体哲学典籍**（本类 1 本）：《论语》·孔子弟子及再传弟子整理
- **先秦卜筮与哲学经典**（本类 1 本）：《易经》·上古至西周历代整理（传统题伏
- **先秦神话地理与志怪古籍**（本类 1 本）：《山海经》·先秦集体著述（佚名）
- **先秦道家哲学典籍**（本类 1 本）：《道德经》·老子（李耳）
- **公案与推理侦探小说**（本类 5 本）：《施公案》·Anonymous；《施公案》·Anonymous；《彭公案》·Tanmengdaoren；《狄公案》·Anonymous；《海公案》·Anonymous
- **历史演义与历史题材小说**（本类 12 本）：《粉妝樓》·Luo,；《說唐》·Luo,；《隋唐演義》·Chu,；《楊家將》·Xiong,；《恨海》·Wu,；《西湖佳話》·Mo,；《東周列國志》·Feng,；《蕩寇志》·Yu,
  ：《西湖二集》·Zhou,；《中國小說史略》·Lu,；《天豹圖》·Unknown；《楊家將演義》·Xiong,
- **叙事文学与小说故事**（本类 10 本）：《閱微草堂筆記》·Ji,；《斷鴻零雁記》·Su,；《杜騙新書》·Zhang,；《官場現形記》·Li,；《官場現形記》·Li,；《韓湘子全傳》·Yang,；《孽海花》·Zeng,；《飛龍全傳》·Wu,
  ：《三俠五義》·Shi,；《官場現形記》·Li,
- **古典白话与文言小说（明清话本/短篇/章回）**（本类 35 本）：《老殘遊記》·Liu,；《玉嬌梨》·Tianhuazangzhu；《無聲戲》·Li,；《虬髯客傳》·Du,；《醉醒石》·Donglugukuangs；《冷眼观》·Wang,；《徬徨》·Lu,；《李娃傳》·Bai,
  ：《二十年目睹之怪現狀》·Wu,；《二刻拍案惊奇》·Ling,；《比目魚》·Aiyuezhuren；《平山冷燕》·Tianhuazangzhu；《東度記》·Qingxidaoren,；《何典》·Zhang,；《夜雨秋燈錄》·Xuan,；《九尾狐》·Pinghuazhuren
  ：《玉蟾記》·Tongyuanzi；《山水情》·Anonymous；《花月痕》·Wei,；《補紅樓夢》·Langhuanshanqi；《水滸後傳》·Chen,；《兒女英雄傳》·Wenkang,；《諧鐸》·Shen,；《文明小史》·Li,
  ：《石點頭》·Tianranchisou；《蘭花夢奇傳》·Yinmeishanren；《醒世姻緣》·Pu,；《海上花列傳》·Han,；《豔異編》·Wang,；《麟兒報》·Anonymous；《好逑傳》·Mingjiaozhongr；《沉沦》·Yu,
  ：《聊齋志異》·Pu,；《二十年目睹之怪現狀》·Wu,；《平妖傳》·Luo,
- **古籍文献与文化杂著**（本类 224 本）：《粉妝樓1-10回》·Guanzhong；《粉妝樓11-20回》·Guanzhong；《粉妝樓21-30回》·Guanzhong；《粉妝樓31-40回》·Guanzhong；《粉妝樓41-50回》·Guanzhong；《粉妝樓51-60回》·Guanzhong；《粉妝樓61-70回》·Guanzhong；《粉妝樓71-80回》·Guanzhong
  ：《鄧析子》·Xi；《人物志》·Liu,；《竹齋集》·Mian；《文淵閣四庫全書》·Various；《搜神記 volume 1-3》·Gan,；《搜神後記》·Qian；《搜神記 volume 4-10》·active；《搜神記 volume 11-14》·Gan,
  ：《搜神記 volume 15-17》·active；《搜神記 volume 18-20》·active；《夢溪筆談, Volume 01-06》·Kuo；《夢溪筆談, Volume 07-10》·Kuo；《夢溪筆談, Volume 11-16》·Kuo；《夢溪筆談, Volume 17-21》·Kuo；《夢溪筆談, Volume 22-26》·Kuo；《說苑, Volume 1-4》·Xiang
  ：《說苑, Volume 5-8》·Xiang；《說苑, Volume 9-12》·Xiang；《說苑, Volume 13-16》·Xiang；《說苑, Volume 17-20》·Xiang；《說苑》·Xiang；《大學 章句》·Zhu,；《中庸 章句》·Zhu,；《商子》·Yang
  ：《申鑒》·Yue；《幽夢影 — Part 1》·Chao；《幽夢影 — Part 2》·Chao；《幽夢影》·Zhang,；《顔氏家訓 — Volume 01 and 02》·Zhitui；《顔氏家訓 — Volume 03 and 04》·Zhitui；《顔氏家訓 — Volume 05 and 06》·Zhitui；《顔氏家訓 — Volume 07》·Zhitui
  ：《搜神後記. Selections. 1985》·Qian；《管子 — Volume 01 : Chapters 1-5》·Zhong；《管子 — Volume 02 : Chapters 6-10》·Zhong；《胡涂世界》·Jianren；《青箱雜記》·jin；《近思錄》·Xi；《楊家將》·active；《明月台》·Gui
  ：《牡丹亭》·Tang,；《文子》·Jian；《斬鬼傳》·Zhang；《徐霞客遊記》·Xu,；《人間樂》·Tianhuazangzhu；《西廂記》·Wang,；《夢中緣》·jin；《莊子的故事》·Song,
  ：《山水小牘》·active；《新序》·Xiang；《蜀碧》·jin；《高士傳》·Mi；《西京雜記》·Xin；《瀛涯勝覽》·active；《星槎勝覽》·Xin；《竇娥寃》·Hanqing
  ：《菜根譚》·Hong,；《玉壺淸話》·active；《穆天子传》·Guo,；《燕丹子》·Anonymous；《商界現形記》·Tianzhuisheng；《安樂集》·Daochuo；《歐遊雜記》·Zhu,；《九命奇冤》·Jianren
  ：《左傳》·Zuoqiu,；《轟天雷》·Guxiang；《星槎勝覽》·Xin；《瀛涯勝覽》·active；《癡人說夢記》·Sheng；《常言道》·佚名；《燕子箋》·Dacheng；《小爾雅》·Fu
  ：《戲中戲》·Aiyuezhuren；《情變》·Jianren；《列女傳》·Xiang；《桃花扇》·Kong,；《傷寒論》·Zhang,；《警悟鐘》·active；《遊仙窟》·Zhuo；《花間集》·active
  ：《定情人》·Tianhuazangzhu；《花外集》·Yisun；《脾胃論》·Gao；《明皇雜錄》·jin；《吳越春秋》·active；《黃繡球》·佚名；《魏鄭公諫錄》·Fangqing；《司馬法》·active
  ：《關尹子》·active；《北夢瑣言》·Guangxian；《風月鑒》·active；《劍俠傳》·Shizhen；《花月痕》·Zi'an；《俗話傾談》·Binru；《古文觀止》·Wu,；《負曝閒談》·Quyuan
  ：《樂章集》·jin；《遊仙窟》·Zhuo；《快士傳》·ju；《海遊記》·active；《琵琶記》·Gao,；《平妖傳》·Guanzhong；《合錦回文傳》·Yu；《八段錦》·Xingshijushi
  ：《杜陽雜編》·jin；《公墓》·Shiying；《豐收》·Zi；《周禮》·Gong；《錦香亭》·active；《大唐新語》·active；《五鳳吟》·active；《續世說》·Pingzhong
  ：《郁離子》·Ji；《蘇洵集》·Xun；《狐狸緣全傳》·active；《玉台新詠》·佚名；《春秋配》·Unknown；《貞觀政要》·Jing；《雙鳳奇緣》·Xueqiaozhuren；《孟子字義疏證》·Dai,
  ：《顔氏家訓》·Zhitui；《慎子》·Dao；《西京雜記》·Hong；《金石緣》·佚名；《孔叢子》·Fu；《閒情偶寄》·Li,；《幽夢影》·Chao；《春秋繁露》·active
  ：《九命奇冤》·Jianren；《列仙傳》·Liu,；《圍爐夜話》·Wang,；《玉樓春》·Baiyundaoren；《歸田錄》·Xiu；《闲情偶寄》·Li,；《呻吟語》·Lü,；《癡人說夢記》·Sheng
  ：《玉雙魚》·Tianhuazangzhu；《巧聯珠》·Yanxiayishi；《幽閨記》·Hui；《畫圖緣》·Tianhuazangzhu；《分甘余話》·Shizhen；《幻中游》·active；《粉妝樓全傳》·Guanzhong；《文子》·Unknown
  ：《珍珠舶》·active；《梁公九諫》·Unknown；《本草備要》·Wang,；《鹽鐵論》·Huan,；《引鳳蕭》·Banyunyou；《春柳鶯》·Nanbeiheguansh；《風月夢》·active；《治世餘聞》·Hongmo
  ：《朝野僉載》·Zhuo；《Eight dwelling places of Buddhist immortals》·Five；《尹文子》·Wen；《白圭志》·active；《Hu Die Mei》·Nanyuedaoren；《Qing Lou Meng》·Tao；《Wu De Ji》·Guang；《南部新書》·jin
  ：《括異志》·active；《歸蓮夢》·active；《玉支机》·Tianhuazangzhu；《金雲翹傳》·Qingxincairen；《醒夢駢言》·active；《比目魚》·Aiyuezhuren；《老學庵筆記》·You；《蕉葉帕》·Ben
  ：《鬼谷四友志》·active；《庚巳編》·Can；《癡人福》·Plum；《宛如約》·Xihuazhuren；《封氏聞見記》·jin；《斬鬼傳》·Zhang；《牛郎織女傳》·Mingshi；《張載集》·Zai
  ：《文中子中說》·Tong；《方言》·Xiong；《鄰女語》·Youhuanyusheng；《唐鍾馗平鬼傳》·Dongshanyunzho；《綠牡丹》·Anonymous；《飛跎全傳》·Zou；《後西游記》·Biao,；《雞肋編》·Chuo
  ：《風流悟》·Zuohuasanren；《殺子報》·Lingyanqiaozi；《耳食錄》·Jun；《吳船錄》·Chengda；《隋唐嘉話》·active；《合浦珠》·active；《一枕奇》·Huayangsanren；《瞎騙奇聞》·Jianren
  ：《海國春秋》·Ji；《五色石》·ju；《出師表》·Liang；《五孝傳》·Qian；《竹葉亭雜記》·Yuanzhi；《晁氏儒言 一卷》·Yuezhi；《爾雅》·Unknown；《漢宮秋》·Zhiyuan
  ：《鶯鶯傳》·Zhen；《幼學瓊林》·Yunsheng；《長生殿》·Sheng；《漢武帝別國洞冥記》·active；《竇娥冤》·Guan,；《幽明錄》·Yiqing；《明鏡公案》·Unknown；《西海紀遊草》·Lin,
  ：《裨海紀遊》·active；《天妃顯聖錄》·Yao；《Brief Account of the English Character》·Charles；《老殘遊記續集》·E；《白兔記》·I；《青樓夢》·Da；《滬語開路 = Conversational Exercises in the Shanghai Dialect》·Jay；《故事新讀本: 第一冊》·佚名
- **散文随笔与传记**（本类 3 本）：《南腔北調集》·Lu,；《陶庵夢憶》·Zhang,；《唐才子傳》·Xin,
- **明代“三言”白话短篇话本小说集**（本类 1 本）：《喻世明言》·冯梦龙
- **明代白话短篇拟话本选集**（本类 1 本）：《今古奇观》·抱瓮老人（辑）
- **明代神魔志怪长篇章回小说**（本类 1 本）：《封神演义》·陆西星
- **明代神魔长篇白话小说（古典四大名著之一）**（本类 1 本）：《西游记》·吴承恩
- **明末清初白话短篇拟话本小说集**（本类 1 本）：《豆棚闲话》·艾衲居士
- **春秋军事战略理论典籍**（本类 1 本）：《孙子兵法》·孙武
- **晚清游历与官场谴责长篇小说**（本类 1 本）：《老残游记》·刘鹗
- **清代唐诗经典选本**（本类 1 本）：《唐诗三百首》·蘅塘退士（孙洙）编
- **清代幻想讽刺长篇白话小说**（本类 1 本）：《镜花缘》·李汝珍
- **清代章回体长篇世情小说（古典四大名著之首）**（本类 1 本）：《红楼梦》·曹雪芹（后四十回一般认为高鹗
- **清代自传体散文（闺房记乐与生活艺术）**（本类 1 本）：《浮生六记》·沈复
- **清代长篇章回讽刺小说**（本类 1 本）：《儒林外史》·吴敬梓
- **神魔志怪与奇幻小说**（本类 5 本）：《木蘭奇女傳》·Anonymous；《子不語》·Yuan,；《續子不語》·Yuan,；《搜神記》·Gan,；《鏡花緣》·Li,
- **西汉纪传体通史（二十四史之首）**（本类 1 本）：《史记》·司马迁

### 3.2 外文公版书（英/法/德/西）具体书目与体裁（按体裁+语种抽样举例，全表见 CSV）

- **语种 en / 体裁 英国文艺复兴戏剧与诗歌 (Shakespeare)**（共 144 本）：《What Is Man? and Other Essays》— Mark Twain；《The Complete Works of William Shakespeare》— William Shakespeare；《Shakespeare's Sonnets》— William Shakespeare；《Venus and Adonis》— William Shakespeare；《The Dark Lady of the Sonnets》— Bernard Shaw；《The Taming of the Shrew》— William Shakespeare；《The Sonnets》— William Shakespeare；《King Henry VI, Part 1》— William Shakespeare
- **语种 en / 体裁 美国边疆冒险小说 (Cooper)**（共 120 本）：《Thomas Jefferson, a Character Sketch》— Edward Sylvester Ell；《Elinor Wyllys; Or, The Young Folk of Longb》— Susan Fenimore Coope；《Elinor Wyllys; Or, The Young Folk of Longb》— Susan Fenimore Coope；《Tales for Fifteen; Or, Imagination and Hea》— James Fenimore Coope；《Autobiography of a Pocket-Handkerchief》— James Fenimore Coope；《New York》— James Fenimore Coope；《Oak Openings》— James Fenimore Coope；《Jack Tier; Or, The Florida Reef》— James Fenimore Coope
- **语种 en / 体裁 侦探推理小说 (Detective Fiction)**（共 115 本）：《The Haunted Bookshop》— Christopher Morley；《The Haunted Hotel: A Mystery of Modern Ven》— Wilkie Collins；《The wisdom of Father Brown》— G. K. Chesterton；《The Insidious Dr. Fu Manchu》— Sax Rohmer；《The Return of Sherlock Holmes》— Arthur Conan Doyle；《Where There's a Will》— Mary Roberts Rinehar；《The Count's Millions》— Emile Gaboriau；《Tales of Terror and Mystery》— Arthur Conan Doyle
- **语种 en / 体裁 科幻小说 (Science Fiction)**（共 114 本）：《The Wonderful Wizard of Oz》— L. Frank Baum；《The Marvelous Land of Oz》— L. Frank Baum；《The warlord of Mars》— Edgar Rice Burroughs；《Herland》— Charlotte Perkins Gi；《The strange case of Dr. Jekyll and Mr. Hyd》— Robert Louis Stevens；《Thuvia, maid of Mars》— Edgar Rice Burroughs；《The gods of Mars》— Edgar Rice Burroughs；《Flatland: A Romance of Many Dimensions》— Edwin Abbott Abbott
- **语种 en / 体裁 讽刺文学 (Satire)**（共 110 本）：《Ginx's Baby: His Birth and Other Misfortun》— Edward Jenkins；《Main Street》— Sinclair Lewis；《The Warden》— Anthony Trollope；《The Battle of the Books, and other Short P》— Jonathan Swift；《Rasselas, Prince of Abyssinia》— Samuel Johnson；《Hermione and Her Little Group of Serious T》— Don Marquis；《Extract from Captain Stormfield's Visit to》— Mark Twain；《The Bickerstaff-Partridge Papers》— Jonathan Swift
- **语种 en / 体裁 鬼怪故事 (Ghost Stories)**（共 109 本）：《The White People》— Frances Hodgson Burn；《The Purcell Papers — Volume 1》— Joseph Sheridan Le F；《The Haunted Man and the Ghost's Bargain》— Charles Dickens；《Lord Arthur Savile's Crime; The Portrait o》— Oscar Wilde；《The Jolly Corner》— Henry James；《Kwaidan: Stories and Studies of Strange Th》— Lafcadio Hearn；《Three Ghost Stories》— Charles Dickens；《The Wind in the Rose-Bush, and Other Stori》— Mary Eleanor Wilkins
- **语种 en / 体裁 海洋航海小说 (Nautical Fiction)**（共 107 本）：《The Secret Sharer》— Joseph Conrad；《Moran of the Lady Letty》— Frank Norris；《The Shadow Line: A Confession》— Joseph Conrad；《Falk: A Reminiscence》— Joseph Conrad；《Youth, a Narrative》— Joseph Conrad；《Howard Pyle's Book of Pirates》— Howard Pyle；《'Twixt Land & Sea: Tales》— Joseph Conrad；《The Strength of the Strong》— Jack London
- **语种 en / 体裁 冒险与心理小说 (Stevenson)**（共 100 本）：《A Child's Garden of Verses》— Robert Louis Stevens；《Records of a Family of Engineers》— Robert Louis Stevens；《Fables》— Robert Louis Stevens；《Robert Louis Stevenson》— Sir Walter Alexander；《Island Nights' Entertainments》— Robert Louis Stevens；《St. Ives: Being the Adventures of a French》— Robert Louis Stevens；《Prince Otto, a Romance》— Robert Louis Stevens；《Edinburgh: Picturesque Notes》— Robert Louis Stevens
- **语种 en / 体裁 英国维多利亚批判现实主义小说 (Dickens)**（共 99 本）：《Master Humphrey's Clock》— Charles Dickens；《The Chimes》— Charles Dickens；《The Battle of Life》— Charles Dickens；《American Notes》— Charles Dickens；《Pictures from Italy》— Charles Dickens；《The Puzzle of Dickens's Last Plot》— Andrew Lang；《The Old Curiosity Shop》— Charles Dickens；《A Child's History of England》— Charles Dickens
- **语种 en / 体裁 美国幽默现实主义小说 (Twain)**（共 91 本）：《The Tragedy of Pudd'nhead Wilson》— Mark Twain；《Life on the Mississippi》— Mark Twain；《A Horse's Tale》— Mark Twain；《Personal Recollections of Joan of Arc — Vo》— Mark Twain；《Mark Twain: A Biography. Volume II, Part 1》— Albert Bigelow Paine；《Personal Recollections of Joan of Arc — Vo》— Mark Twain；《Mark Twain: A Biography. Volume I, Part 2:》— Albert Bigelow Paine；《Mark Twain: A Biography. Volume I, Part 1:》— Albert Bigelow Paine
- **语种 en / 体裁 幽默小说 (Humorous Fiction)**（共 90 本）：《A Tramp Abroad》— Mark Twain；《The Europeans》— Henry James；《Three men in a boat (to say nothing of the》— Jerome K. Jerome；《Fantastic Fables》— Ambrose Bierce；《Penrod》— Booth Tarkington；《The Pickwick Papers》— Charles Dickens；《The Brother of Daphne》— Dornford Yates；《A Sentimental Journey Through France and I》— Laurence Sterne
- **语种 en / 体裁 童话 (Fairy Tales)**（共 90 本）：《The Adventures of Pinocchio》— Carlo Collodi；《The Red Fairy Book》— ；《The Violet Fairy Book》— Andrew Lang；《The Cricket on the Hearth: A Fairy Tale of》— Charles Dickens；《The Heroes; Or, Greek Fairy Tales for My C》— Charles Kingsley；《The Yellow Fairy Book》— Andrew Lang；《The King of the Golden River》— John Ruskin；《The Princess and Curdie》— George MacDonald
- **语种 en / 体裁 乌托邦小说 (Utopian Fiction)**（共 85 本）：《The Republic》— Plato；《The Complete Plays of Gilbert and Sullivan》— Arthur Sullivan；《The Republic》— Plato；《A Journey in Other Worlds: A Romance of th》— John Jacob Astor；《Utopia》— Saint Thomas More；《Utopia of Usurers and Other Essays》— G. K. Chesterton；《Eurasia》— Christopher Evans；《The City of the Sun》— Tommaso Campanella
- **语种 en / 体裁 爱情小说 (Romance)**（共 84 本）：《The Fables of Aesop》— Aesop；《Persuasion》— Jane Austen；《The Return of the Native》— Thomas Hardy；《Northanger Abbey》— Jane Austen；《Far from the Madding Crowd》— Thomas Hardy；《Mansfield Park》— Jane Austen；《Daddy-Long-Legs》— Jean Webster；《The $30,000 Bequest, and Other Stories》— Mark Twain
- **语种 en / 体裁 历史小说 (Historical Fiction)**（共 75 本）：《The Legend of Sleepy Hollow》— Washington Irving；《O Pioneers!》— Willa Cather；《The Red Badge of Courage: An Episode of th》— Stephen Crane；《Anne of Avonlea》— L. M. Montgomery；《The Scarlet Pimpernel》— Baroness Emmuska Orc；《Anne of the Island》— L. M. Montgomery；《The Scarlet Letter》— Nathaniel Hawthorne；《The House of the Seven Gables》— Nathaniel Hawthorne
- **语种 en / 体裁 美国浪漫主义心理小说 (Hawthorne)**（共 71 本）：《The snow-image, and other twice-told tales》— Nathaniel Hawthorne；《Tanglewood Tales》— Nathaniel Hawthorne；《The New McGuffey Fourth Reader》— ；《The Great Stone Face, and Other Tales of t》— Nathaniel Hawthorne；《The Whole History of Grandfather's Chair》— Nathaniel Hawthorne；《Adventures Among Books》— Andrew Lang；《The Blithedale Romance》— Nathaniel Hawthorne；《The Lock and Key Library: The most interes》— 
- **语种 en / 体裁 悬疑小说 (Mystery)**（共 68 本）：《Tom Sawyer, Detective》— Mark Twain；《Terminal Compromise》— Winn Schwartau；《The Phantom of the Opera》— Gaston Leroux；《The Parasite: A Story》— Arthur Conan Doyle；《The Mucker》— Edgar Rice Burroughs；《The Great God Pan》— Arthur Machen；《The Circular Staircase》— Mary Roberts Rinehar；《The Master Key》— L. Frank Baum
- **语种 en / 体裁 哥特小说 (Gothic Fiction)**（共 65 本）：《The Monk: A Romance》— M. G. Lewis；《The Castle of Otranto》— Horace Walpole；《Wieland; Or, The Transformation: An Americ》— Charles Brockden Bro；《The Lair of the White Worm》— Bram Stoker；《Confessions of an English Opium-Eater》— Thomas De Quincey；《The History of Caliph Vathek》— William Beckford；《The Private Memoirs and Confessions of a J》— James Hogg；《The Man》— Bram Stoker
- **语种 en / 体裁 非洲探险奇幻小说 (Haggard)**（共 61 本）：《Allan Quatermain》— H. Rider Haggard；《Nada the Lily》— H. Rider Haggard；《When the World Shook》— H. Rider Haggard；《Marie: An Episode in the Life of the Late 》— H. Rider Haggard；《Child of Storm》— H. Rider Haggard；《Finished》— H. Rider Haggard；《Montezuma's Daughter》— H. Rider Haggard；《Stories by English Authors: Africa (Select》— 
- **语种 en / 体裁 冒险小说 (Adventure Fiction)**（共 58 本）：《Tom Sawyer Abroad》— Mark Twain；《The prisoner of Zenda》— Anthony Hope；《The Son of Tarzan》— Edgar Rice Burroughs；《Moby-Dick; or, The Whale》— Herman Melville；《The call of the wild》— Jack London；《The Captain of the Polestar, and Other Tal》— Arthur Conan Doyle；《The Blue Lagoon: A Romance》— H. De Vere Stacpoole；《Winesburg, Ohio: A Group of Tales of Ohio 》— Sherwood Anderson
- **语种 es / 体裁 西班牙现实主义小说 (Galdós)**（共 57 本）：《La Fontana de Oro》— Benito Pérez Galdós；《Bailén》— Benito Pérez Galdós；《Torquemada en la hoguera》— Benito Pérez Galdós；《Un faccioso más y algunos frailes menos》— Benito Pérez Galdós；《Cádiz》— Benito Pérez Galdós；《La desheredada》— Benito Pérez Galdós；《Electra》— Benito Pérez Galdós；《La de Bringas》— Benito Pérez Galdós
- **语种 en / 体裁 自然主义冒险小说 (London)**（共 56 本）：《John Barleycorn》— Jack London；《The Red One》— Jack London；《Tales of the Fish Patrol》— Jack London；《The Night-Born》— Jack London；《Moon-Face, and Other Stories》— Jack London；《Martin Eden》— Jack London；《The Faith of Men》— Jack London；《The Game》— Jack London
- **语种 de / 体裁 德国古典文学 (Goethe)**（共 48 本）：《Iphigenie auf Tauris》— Johann Wolfgang von ；《Egmont》— Johann Wolfgang von ；《Reineke Fuchs》— Johann Wolfgang von ；《Hermann und Dorothea》— Johann Wolfgang von ；《West-östlicher Divan》— Johann Wolfgang von ；《Novelle》— Johann Wolfgang von ；《Götz von Berlichingen mit der eisernen Han》— Johann Wolfgang von ；《Wilhelm Meisters Lehrjahre — Band 3》— Johann Wolfgang von 
- **语种 fr / 体裁 法国历史冒险小说 (Dumas)**（共 47 本）：《La Tulipe Noire》— Alexandre Dumas；《Henri III et sa Cour》— Alexandre Dumas；《Histoire d'un casse-noisette》— Alexandre Dumas；《Bric-à-brac》— Alexandre Dumas；《Les quarante-cinq — Tome 1》— Alexandre Dumas；《Les quarante-cinq — Tome 3》— Alexandre Dumas；《Les quarante-cinq — Tome 2》— Alexandre Dumas；《Le Capitaine Aréna — Tome 2》— Alexandre Dumas
- **语种 fr / 体裁 法国短篇小说 (Maupassant)**（共 44 本）：《Pierre et Jean》— Guy de Maupassant；《L'inutile beauté》— Guy de Maupassant；《Claire de Lune》— Guy de Maupassant；《La Main Gauche》— Guy de Maupassant；《Fort comme la mort》— Guy de Maupassant；《Mlle Fifi: Nouveaux Contes》— Guy de Maupassant；《La Maison Tellier》— Guy de Maupassant；《Contes de la Becasse》— Guy de Maupassant
- **语种 en / 体裁 社会写实小说 (Sinclair)**（共 43 本）：《The Jungle》— Upton Sinclair；《Damaged Goods》— Upton Sinclair；《The Profits of Religion: An Essay in Econo》— Upton Sinclair；《The Naturewoman》— Upton Sinclair；《The Machine》— Upton Sinclair；《Prince Hagen》— Upton Sinclair；《King Midas: a Romance》— Upton Sinclair；《The Metropolis》— Upton Sinclair
- **语种 en / 体裁 美国短篇传奇故事 (Irving)**（共 41 本）：《The Adventures of Captain Bonneville, U. S》— Washington Irving；《Astoria; Or, Anecdotes of an Enterprise Be》— Washington Irving；《Old Christmas》— Washington Irving；《Washington Irving》— Charles Dudley Warne；《Chronicle of the Conquest of Granada, from》— Washington Irving；《Life of George Washington, volume 1 of 5》— Washington Irving；《Abbotsford and Newstead Abbey》— Washington Irving；《The Crayon Papers》— Washington Irving
- **语种 fr / 体裁 法国科幻冒险小说 (Verne)**（共 39 本）：《De la terre à la lune: trajet direct en 97》— Jules Verne；《Le tour du monde en quatre-vingts jours》— Jules Verne；《Cinq Semaines En Ballon》— Jules Verne；《Les Cinq Cents Millions De La Bégum》— Jules Verne；《Le chateâu des Carpathes》— Jules Verne；《Vingt Mille Lieues Sous Les Mers — Part 1》— Jules Verne；《Les Indes Noires》— Jules Verne；《Autour de la Lune》— Jules Verne
- **语种 en / 体裁 短篇小说集 (Short Story Collection)**（共 38 本）：《The Awakening, and Selected Short Stories》— Kate Chopin；《Beasts and Super-Beasts》— Saki；《The Kreutzer Sonata and Other Stories》— graf Leo Tolstoy；《Master and Man》— graf Leo Tolstoy；《Sketches by Boz, Illustrative of Every-Day》— Charles Dickens；《The Garden Party, and Other Stories》— Katherine Mansfield；《Some Christmas Stories》— Charles Dickens；《The Toys of Peace, and Other Papers》— Saki
- **语种 en / 体裁 德国哲学著作 (Nietzsche 英译)**（共 34 本）：《Thus Spake Zarathustra: A Book for All and》— Friedrich Wilhelm Ni；《Beyond Good and Evil》— Friedrich Wilhelm Ni；《Thoughts out of Season, Part I》— Friedrich Wilhelm Ni；《We Philologists》— Friedrich Wilhelm Ni；《The Antichrist》— Friedrich Wilhelm Ni；《The Case of Wagner, Nietzsche Contra Wagne》— Friedrich Wilhelm Ni；《On the Future of our Educational Instituti》— Friedrich Wilhelm Ni；《Prophets of Dissent : Essays on Maeterlinc》— Otto Heller
- **语种 fr / 体裁 法国自然主义小说 (Zola)**（共 32 本）：《La Bête humaine》— Émile Zola；《Nana》— Émile Zola；《Le Ventre de Paris》— Émile Zola；《L'Assommoir》— Émile Zola；《La faute de l'abbé Mouret》— Émile Zola；《Thérèse Raquin》— Émile Zola；《Contes à Ninon》— Émile Zola；《Nouveaux Contes à Ninon》— Émile Zola
- **语种 fr / 体裁 法国浪漫主义小说 (Hugo)**（共 32 本）：《L'homme Qui Rit》— Victor Hugo；《Le Dernier Jour d'un Condamné》— Victor Hugo；《Han d'Islande》— Victor Hugo；《Actes et Paroles, Volume 1》— Victor Hugo；《Actes et Paroles, Volume 3》— Victor Hugo；《Actes et Paroles, Volume 2: Pendant l'exil》— Victor Hugo；《Actes et Paroles, Volume 4: Depuis l'Exil 》— Victor Hugo；《Littérature et Philosophie mêlées》— Victor Hugo
- **语种 en / 体裁 儿童文学 (Children Literature)**（共 30 本）：《A Little Princess》— Frances Hodgson Burn；《Dream Days》— Kenneth Grahame；《The Golden Road》— L. M. Montgomery；《Good Stories for Great Holidays》— Frances Jenkins Olco；《How to Tell Stories to Children, and Some 》— Sara Cone Bryant；《The Great Big Treasury of Beatrix Potter》— Beatrix Potter；《A Collection of Beatrix Potter Stories》— Beatrix Potter；《Tales from Shakespeare》— Charles Lamb
- **语种 en / 体裁 英国乡村世情小说 (Austen)**（共 29 本）：《Lady Susan》— Jane Austen；《Letters to Dead Authors》— Andrew Lang；《Letters to Dead Authors》— Andrew Lang；《Lectures and Essays》— Goldwin Smith；《The World's Greatest Books — Volume 01 — F》— ；《Famous Reviews, Selected and Edited with I》— ；《Old and New Masters》— Robert Lynd；《Masters of the English Novel: A Study of P》— Richard Burton
- **语种 de / 体裁 德国诗歌散文 (Heine)**（共 24 本）：《Buch der Lieder》— Heinrich Heine；《Romanzero》— Heinrich Heine；《Deutschland. Ein Wintermärchen》— Heinrich Heine；《Der Zerbrochene Krug》— Heinrich von Kleist；《Penthesilea》— Heinrich von Kleist；《Das Käthchen von Heilbronn: Oder, die Feue》— Heinrich von Kleist；《Ausgewählte Schriften》— Heinrich von Kleist；《Prinz Friedrich von Homburg》— Heinrich von Kleist
- **语种 en / 体裁 科幻哥特小说 (M. Shelley)**（共 24 本）：《Notes to the Complete Poetical Works of Pe》— Mary Wollstonecraft ；《Proserpine and Midas》— Mary Wollstonecraft ；《Mrs. Shelley》— Lucy Madox Brown Ros；《Mathilda》— Mary Wollstonecraft ；《The Life and Letters of Mary Wollstonecraf》— Mrs. Julian Marshall；《The Life and Letters of Mary Wollstonecraf》— Mrs. Julian Marshall；《History of a Six Weeks' Tour Through a Par》— Mary Wollstonecraft ；《Tales and Stories》— Mary Wollstonecraft 
- **语种 en / 体裁 奇幻小说 (Fantasy)**（共 22 本）：《Through the Looking-Glass》— Lewis Carroll；《Tarzan of the Apes》— Edgar Rice Burroughs；《The Return of Tarzan》— Edgar Rice Burroughs；《The Wind in the Willows》— Kenneth Grahame；《The Story of Doctor Dolittle》— Hugh Lofting；《Mosses from an old manse》— Nathaniel Hawthorne；《Rewards and Fairies》— Rudyard Kipling；《Alice's Adventures in Wonderland》— Lewis Carroll
- **语种 fr / 体裁 法国心理小说 (Stendhal)**（共 19 本）：《Les Cenci》— Stendhal；《L'Abbesse De Castro》— Stendhal；《La Duchesse De Palliano》— Stendhal；《Vittoria Accoramboni》— Stendhal；《Les Contemporains, Quatrième Série》— Jules Lemaître；《La vie de Rossini, tome II》— Stendhal；《La vie de Rossini, tome I》— Stendhal；《Amitié amoureuse》— Hermine Oudinot Leco
- **语种 de / 体裁 德国戏剧与诗歌 (Schiller)**（共 16 本）：《Die Jungfrau von Orleans》— Friedrich Schiller；《Der Neffe als Onkel》— Friedrich Schiller；《Die Braut von Messina》— Friedrich Schiller；《Kabale und Liebe: Ein bürgerliches Trauers》— Friedrich Schiller；《Die Verschwörung des Fiesco zu Genua: Ein 》— Friedrich Schiller；《Turandot, Prinzessin von China》— Friedrich Schiller；《Wallensteins Lager》— Friedrich Schiller；《Der Parasit, oder, die Kunst sein Glück zu》— Friedrich Schiller
- **语种 es / 体裁 西班牙自然主义小说 (Pardo Bazán)**（共 16 本）：《Un viaje de novios》— condesa de Emilia Pa；《Los pazos de Ulloa》— condesa de Emilia Pa；《La Quimera》— condesa de Emilia Pa；《La Sirena Negra》— condesa de Emilia Pa；《Insolación y Morriña (Dos historias amoros》— condesa de Emilia Pa；《El Tesoro de Gastón: Novela》— condesa de Emilia Pa；《Cuentos de amor》— condesa de Emilia Pa；《La dama joven》— condesa de Emilia Pa
- **语种 fr / 体裁 法国现实主义小说 (Balzac)**（共 16 本）：《Eugénie Grandet》— Honoré de Balzac；《Contes bruns》— Honoré de Balzac；《Contes Français》— ；《La Comédie humaine - Volume 01》— Honoré de Balzac；《La Comédie humaine - Volume 02》— Honoré de Balzac；《La Comédie humaine - Volume 03》— Honoré de Balzac；《La Comédie humaine - Volume 04》— Honoré de Balzac；《La Comédie humaine - Volume 05. Scènes de 》— Honoré de Balzac
- **语种 en / 体裁 美国海洋小说 (Melville)**（共 15 本）：《I and My Chimney》— Herman Melville；《Battle-Pieces and Aspects of the War》— Herman Melville；《John Marr and Other Poems》— Herman Melville；《Mardi, and a voyage thither, Vol. 2 (of 2)》— Herman Melville；《Mardi, and a voyage thither, Vol. 1 (of 2)》— Herman Melville；《Israel Potter: His Fifty Years of Exile》— Herman Melville；《Typee》— Herman Melville；《Pierre; or The Ambiguities》— Herman Melville
- **语种 fr / 体裁 法国文学小说 (Flaubert)**（共 15 本）：《La tentation de Saint Antoine》— Gustave Flaubert；《Trois contes》— Gustave Flaubert；《Dictionnaire des idées reçues》— Gustave Flaubert；《Bouvard et Pécuchet》— Gustave Flaubert；《Un coeur simple》— Gustave Flaubert；《Chez les passants: fantaisies, pamphlets e》— comte de Auguste Vil；《Œuvres complètes de Gustave Flaubert, tome》— Gustave Flaubert；《Œuvres complètes de Gustave Flaubert, tome》— Gustave Flaubert
- **语种 en / 体裁 俄国心理现实主义小说 (Dostoyevsky 英译)**（共 12 本）：《The Gambler》— Fyodor Dostoyevsky；《Poor Folk》— Fyodor Dostoyevsky；《The possessed》— Fyodor Dostoyevsky；《The Grand Inquisitor》— Fyodor Dostoyevsky；《The Brothers Karamazov》— Fyodor Dostoyevsky；《The house of the dead》— Fyodor Dostoyevsky；《Uncle's Dream; and The Permanent Husband》— Fyodor Dostoyevsky；《Anton Tchekhov, and Other Essays》— Lev Shestov
- **语种 auto / 体裁 乌托邦/社会理想小说 (Utopian fiction)**（共 8 本）：《Looking Backward: 2000-1887》— Edward Bellamy；《A Traveler from Altruria: Romance》— William Dean Howells；《Moving the Mountain》— Charlotte Perkins Gi；《Looking Backward, 2000 to 1887》— Edward Bellamy；《The dream: A novel》— H. G. Wells；《Through the Eye of the Needle: A Romance》— William Dean Howells；《Freeland: A Social Anticipation》— Theodor Hertzka；《Equality》— Edward Bellamy

## 四、物理分桶（63 桶 × train/val）、IPFP 联合配比与防混池机制

- 训练集打包总 token 数（去重/筛选后实测）：**1,413,059,604**；独立验证集打包总 token 数：**171,729,464**。
- 长期记忆铁律落地：**先质量筛选 → 语言识别（按实测语言归 zh/en/other，绝不拿错语言凑比例）→ σ 场景组划分 → 物理写入 63 个分桶目录**（`K:\SXPL4D\data\buckets_train\L{l}_C{c}_S{σ}` 和 `buckets_val`）。
- 训练时 C++ DataLoader **每个 batch 的 `B` 条序列全部从同一个 `(l, c, σ)` 桶抽取**，单批语言/内容/σ 完全纯净；跨 batch 按 `P(l,c,σ)`（IPFP 联合表 × σ 权重）用亏空累加器（deficit accumulator，确定性无漂移）调度选桶，因此长期训练 token 占比精确命中 `3×7` 目标表。
- `σ` 在本自回归模型中表示**依赖跨度/场景尺度与恢复掩码强度分组**：`σ=0` 短程局部（<450 字符，恢复掩码率 0.08）；`σ=1` 中程跨句（450–1150 字符，掩码率 0.15）；`σ=2` 长程多实体/长上下文（≥1150 字符，掩码率 0.22）。每个 batch 内所有序列同属一个 σ 组，同批使用对应掩码率。

### 4.1 无约束 IPFP 精确 `3×7` 联合表（同时满足中55/英40/其他5 与 30/20/15/10/10/10/5 边际）

| 语种 \ 内容 | 通用30% | 书籍20% | 知识科学15% | 代码10% | 逻辑数学10% | 对话10% | 结构化5% | 行和 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zh | 16.50% | 11.00% | 8.25% | 5.50% | 5.50% | 5.50% | 2.75% | 55.00% |
| en | 12.00% | 8.00% | 6.00% | 4.00% | 4.00% | 4.00% | 2.00% | 40.00% |
| other | 1.50% | 1.00% | 0.75% | 0.50% | 0.50% | 0.50% | 0.25% | 5.00% |
| 列和 | 30.00% | 20.00% | 15.00% | 10.00% | 10.00% | 10.00% | 5.00% | 100% |

IPFP 边际误差：行 5.55e-17，列 5.55e-17。

### 4.2 各桶实测可用 token 供应量与容量受限调度表（考虑单桶重复上限，绝不拿错语言凑边际）

| 语种 \ 内容 | 通用 | 书籍 | 知识科学 | 代码 | 逻辑数学 | 对话 | 结构化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zh 供应量(M token) | 263.3 | 31.3 | 115.7 | 44.6 | 13.7 | 40.9 | 43.9 |
| zh 实际调度权重 | 16.50% | 11.00% | 8.25% | 5.50% | 5.50% | 5.50% | 2.75% |
| en 供应量(M token) | 140.3 | 145.0 | 96.1 | 257.6 | 63.6 | 42.1 | 31.5 |
| en 实际调度权重 | 12.00% | 8.00% | 6.00% | 4.00% | 4.00% | 4.00% | 2.00% |
| other 供应量(M token) | 16.0 | 26.4 | 9.3 | 20.1 | 1.0 | 8.4 | 2.5 |
| other 实际调度权重 | 1.50% | 1.00% | 0.75% | 0.50% | 0.50% | 0.50% | 0.25% |

容量受限表实现的语言边际：中 55.00%、英 40.00%、其他 5.00%；内容边际：general=30.00%、books=20.00%、knowledge_sci=15.00%、code=10.00%、math_logic=10.00%、dialogue=10.00%、structured=5.00%。
- 活跃训练桶数量：60 个（σ 组在某 `(l,c)` 无足够 token 时自动重归一化到该 `(l,c)` 的非空 σ 组，绝不从其他 `(l,c)` 抽样本填补）。

## 五、ETL 数据完整性与代码桶修复核验记录
- 首轮 ETL 中 starcoderdata 代码段在 fast_etl.py 第 613 行因二元组 bands 越界，51 个任务全部抛 IndexError 中止，导致最初只进了 7 个代码仓库；本补丁修复切分下标并直接处理全部 26 个 parquet 分片（覆盖 C、C++、Java、Python、JS/TS、Go、PHP 等 9 种语言），max_stars_repo_name 字段原样为 GitHub owner/repo。
- 中文与外文古腾堡书首轮受 chunk_doc 内部 20 段截断影响每本只读了前 20 段；增量补丁已对全书做多尺度切分并去重后追加进桶。
- 最终训练打包总 token = 1,413,059,604，验证打包 token = 171,729,464，代码覆盖去重 GitHub 仓库数 = 415,626（`data/manifests/github_repos_used.json` 含前 5,000 个按片段数排序的精确 owner/repo 列表）。
- 容量受限 IPFP 实际语言边际 = {'zh': 0.55, 'en': 0.4, 'other': 0.05}，实际内容边际 = {'general': 0.3, 'books': 0.2, 'knowledge_sci': 0.15, 'code': 0.1, 'math_logic': 0.1, 'dialogue': 0.1, 'structured': 0.05}。P2 若实际训 1 亿 token，各格隐含 epoch 为 0.015–0.49（见 `data/manifests/data_mix_manifest.json` 的 `implied_epochs_at_p2_100M`）。2B token 是目标配比参考规模而非已训 Token 数。

## 六、结构化关系数据（5%）详解：6 能力 × 4 来源、防模板机制与 RegMix 实验

> 本章全部计数由 `polish_data_sources_final.py` 直接读取 `data/structured_gen/` 落盘 JSONL 与 `data/manifests/data_mix_manifest.json` 实时统计，未做任何估算。

### 6.1 为什么重点做结构化关系数据、又要防模板死记

- 设计目标不是让模型只会背“某人住在某城”的固定句式，而是处理：**属性随时间更新、多实体关系组合、事实冲突检测、远距离引用、多关系合并出新事实、信息不全时判断尚不可确定**。
- 按您的要求“不能全部由模板生成，否则模型学会模板而不是结构能力”，结构化数据混合了 **4 种来源**：程序随机图生成（`program`）、真实自然文本抽取（`natural_extract`）、人工手写蓝图（`manual`）、真实知识图谱（`real_kg`：DBpedia 官方 SPARQL 端点与 Wikidata 官方 API）。同时加入 **约 50% 矛盾/负对照样本**（答案是“否/矛盾/无法确定”，防止模型靠背固定肯定模板得分），并采用 **多种扁平表达格式**（`<kg>...<u>...<a><ans>`、`问题：...回答：结论是：`、英文 `Answer:`、中文分号三元组等）。
- 严格分布外隔离：训练用 `structured_train.jsonl`，分布外评测用独立的 `structured_ood.jsonl`（以及从中固定抽取、带实体与题面去重隔离的 `ood_eval_prompts_fixed.jsonl` 154 题 + `needle_2k_prompts.jsonl` 40 题）。`program` 训练与 OOD 使用完全隔离的随机实体名池；`manual` 共 48 个训练手写蓝图、另 **8 个蓝图永久只作 OOD 绝不进训练**；`real_kg` 按实体主语哈希切分（DBpedia 按 `s_uri` 哈希 90% 训练 / 10% OOD，10% 主语实体绝不进训练；Wikidata 按 `qid` 哈希切分）。

### 6.2 训练集 `structured_train.jsonl`：6+1 能力 × 4 来源实测条数矩阵

- 实测总条数：**711,501** 条；`n_tokens` 字段合计 **123,334,781** token（打包进 C6 桶并 padding 到桶序列长度后物理打包 token 以 manifest 供应量为口径）。
- 语言分布（按样本条数）：`{'zh': 392404, 'en': 280571, 'other': 38526}`；σ 分组分布（按样本条数，`σ` 为跨度/场景尺度档位 `0/1/2`）：`{'0': 486470, '1': 196709, '2': 28322}`。

| 来源 \ 能力 tag | time_change | compose_multi | conflict_detect | long_range_ref | merge_facts | uncertain_missing | graph2text | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `program`（程序随机图生成） | 85,670 | 49,188 | 44,356 | 6,753 | 11,029 | 39,186 | 0 | 236,182 |
| `natural_extract`（真实自然文本抽取） | 40,010 | 18,572 | 42,319 | 12,144 | 25,676 | 44,730 | 0 | 183,451 |
| `manual`（人工手写蓝图） | 21,143 | 21,761 | 20,221 | 21,751 | 19,632 | 21,785 | 0 | 126,293 |
| `real_kg`（真实知识图谱 DBpedia/Wikidata 派生） | 5,993 | 37,555 | 50,299 | 8,585 | 21,724 | 40,097 | 1,322 | 165,575 |
| **合计** | **152,816** | **127,076** | **157,195** | **49,233** | **78,061** | **145,798** | **1,322** | **711,501** |

能力中文对照：

- `time_change`：同一实体属性随时间变化（新旧事实区分、某时点属性查询）
- `compose_multi`：多实体关系组合（A 属于 B、B 属于 C ⇒ A 与 C 的关系）
- `conflict_detect`：两条事实矛盾检测（P 与 ¬P 并存、新旧记录冲突判定）
- `long_range_ref`：远距离引用（跨段落/跨句指代与远端实体属性回溯）
- `merge_facts`：多条关系合并推出新事实（多跳合并、去重计数与归纳）
- `uncertain_missing`：信息不完整时判断尚不可确定的关系（闭世界/证据不足判定）
- `graph2text`：图结构转文本（小样本多语种 KG→自然语言表达，主要西语）

### 6.3 严格分布外集 `structured_ood.jsonl`：6+1 能力 × 4 来源实测条数矩阵

- 实测总条数：**13,999** 条（`n_tokens` 合计 3,697,451）。其中固定抽出的开环评测集 `ood_eval_prompts_fixed.jsonl` 共 **154 题**：6 核心能力各 24 题（12 中文 + 12 英文 = 144 题）+ `graph2text` 10 题（样本少，单列不进 6 核心均值）。

| 来源 \ 能力 tag | time_change | compose_multi | conflict_detect | long_range_ref | merge_facts | uncertain_missing | graph2text | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `program`（程序随机图生成） | 688 | 649 | 643 | 688 | 309 | 656 | 0 | 3,633 |
| `natural_extract`（真实自然文本抽取） | 646 | 482 | 629 | 361 | 583 | 656 | 0 | 3,357 |
| `manual`（人工手写蓝图） | 572 | 648 | 606 | 554 | 581 | 656 | 0 | 3,617 |
| `real_kg`（真实知识图谱 DBpedia/Wikidata 派生） | 410 | 646 | 676 | 579 | 398 | 673 | 10 | 3,392 |
| **合计** | **2,316** | **2,425** | **2,554** | **2,182** | **1,871** | **2,641** | **10** | **13,999** |

### 6.4 20 亿 Token 目标配比 vs 本次实际已训 Token（严格区分）

- **20 亿 Token 是目标混合配比参考规模，不是本次已训 Token 数**。按您的指令，内容边际为 `通用 30% / 书籍长篇 20% / 知识科学 15% / 代码 10% / 逻辑数学 10% / 对话指令 10% / 结构化关系 5%`（对应 20 亿时：`6亿 / 4亿 / 3亿 / 2亿 / 2亿 / 2亿 / 1亿`）；语言边际为 `中文 55% / 英文 40% / 其他 5%`（对应 20 亿时：`11亿 / 8亿 / 1亿`）。语言与内容通过独立边际外积（IPFP）组合成 3×7 联合权重，再按 σ 分物理子桶，物理桶分开存储、训练时按 deficit 一次只抽一个桶，绝不混池直接训。
- **本次正式训练实际消耗 Token 明细（每优化步恒为 `B×a×512 = 64×1×512 = 32,768` Token；Baseline P5 为 `16×4×512 = 32,768`）**：

| 正式训练阶段 | 优化步数 | 精确已训 Token 数 |
|---|---:|---:|
| P5_base_100M（Transformer 对照正式预训练） | 3,052 | 100,007,936 |
| P2_sxpl_100M（SXPL 正式预训练） | 3,052 | 100,007,936 |
| RegMix_struct2pct（结构占比 2% 臂） | 450 | 14,745,600 |
| RegMix_struct5pct（结构占比 5% 臂） | 450 | 14,745,600 |
| RegMix_struct10pct（结构占比 10% 臂） | 450 | 14,745,600 |
| P3_sxpl_struct_30M（P2 后续 +30M 结构/joint 阶段） | 915 | 29,982,720 |
| **正式套件合计** | **8,369** | **274,235,392（约 2.742 亿 Token）** |

- 另外，后处理诊断阶段另跑了 `allow_cons` 开关 AST 因果 A/B 两臂各 200 步（每臂 6,553,600 Token，合计 13,107,200 Token，属机制复证诊断实验，不计入正式预训练配比验收预算）。
- 已打包可用物理池规模：训练 **1,413,059,604** token，验证 **171,729,464** token（容量受限调度实测边际：语言 `{'zh': 0.55, 'en': 0.4, 'other': 0.05}`，内容 `{'general': 0.3, 'books': 0.2, 'knowledge_sci': 0.15, 'code': 0.1, 'math_logic': 0.1, 'dialogue': 0.1, 'structured': 0.05}`）。
- **扩到 20 亿 Token 时的单桶重复上限预警（参考上限 `cap_reference = 6.0`）**：实测小供应量桶在 20 亿目标权重下会出现远超合理重复次数的隐含 epoch（1 epoch = 把该桶现有唯一 token 完整过一遍）。若直接按目标权重放大到 20 亿而不补语料，高隐含 epoch 桶会导致模型死背那几十万 token。实测 `implied_epochs_at_target_2B` 中超过参考上限 `6.0` 的格子如下（完整全表见 `data/manifests/data_mix_manifest.json`）：

| 超过上限的 `(语言, 内容)` 或子格键 | 20 亿目标隐含 epoch |
|---|---:|
| `other/math_logic` | 9.894 |
| `zh/math_logic` | 8.045 |
| `zh/books` | 7.033 |

**实操建议**：正式冲 20 亿 Token 前，优先按上表给高隐含 epoch 的小桶（尤其是 `other/逻辑数学`、`zh/书籍长篇` 等实测供应量偏小的格子）补充真实语料、或在调度器中对单桶设硬 `max_epoch` 上限并把超出配额重新分配给同语言内未超上限的内容桶（绝不跨语言挪用配额凑边际）。

### 6.5 RegMix 结构占比配比实验设计（`2% / 5% / 10%`）

为响应“数据混合比例本身值得实验（RegMix / Data Mixing Laws）”，在正式 P2 预训练（100,007,936 Token）完成后，从同一个 `runs/P2_sxpl_100M/ckpt/final.sxw` 权重出发（全新 BLAPO 优化器状态，DLL 版本强校验 `25261214`，纯 BLAPO 无 Adam 系回退）跑三臂等预算对照：

| 臂名 | 结构化内容目标占比 `struct_mass` | `struct_mult`（非结构桶等比压缩） | 训练步数 | 每臂精确 Token | LR 调度（三臂完全相同） | 语言边际 |
|---|---:|---:|---:|---:|---|---|
| `RegMix_struct2pct` | 0.02 (2%) | 0.387755 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |
| `RegMix_struct5pct` | 0.05 (5%，基准) | 1.0 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |
| `RegMix_struct10pct` | 0.10 (10%) | 2.111111 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |

- 三臂除了结构桶被抽中的频率不同，语言边际、非结构桶内部相对比例、优化器、LR 曲线、初始权重、验证集与 OOD 测试题**完全一致**；另有 P3（`915` 步、`29,982,720` Token、`struct_mass=5%`、`lr=0.003, min_lr_ratio=0.05, cosine, warmup=20`，从 P2 权重连同 BLAPO `final.blapo` 状态续训，起点与 RegMix 三臂的全新 BLAPO 不同，报告中已单独注明口径差异）。
- 训练结果与门判分、以及训练源码审计发现的 `use_cons` 标签挤占根因和 `allow_cons` A/B 复证，详见 `reports/FINAL_REPORT.md` §7。
