# Drαfta-Seed 1

### A 64M-Class Experimental Language Model

### 一个 64M 级实验性语言模型

**DRAFTA — Designed to Evolve.**

---

## English

## 1. Overview

**Drαfta-Seed 1** is the first experimental language model in the DRAFTA model family.

The project explores an alternative computational foundation for language modeling through **SXPL-4D**, a research architecture centered on structured geometric propagation, folded-curvature representations, relational topology, and rational-function-based state transformations.

Rather than treating language modeling exclusively as a sequence of conventional Transformer blocks, Drαfta-Seed 1 investigates how structured states, geometric relationships, and shared propagation operations can form an alternative computational framework.

The project is currently in active research and development. Its architecture, implementation, and performance are subject to ongoing experimentation and validation.

## 2. Research Direction

The central research question is:

> *Can structured geometric propagation provide an effective and scalable alternative computational foundation for language modeling?*

The research focuses on the following directions:

- **Folded-Curvature Representations** — Exploring geometric representations in which distinct computational states can share or overlap structural regions while retaining their identities.
- **Structured Relational Topology** — Representing relationships among computational nodes through structured topological organization.
- **Rational State Transformations** — Investigating rational functions as an alternative mechanism for nonlinear state transformation.
- **Overlap-Aware Shared Propagation** — Exploring opportunities to share computation among structurally overlapping states.
- **Adaptive State Scheduling** — Dynamically allocating computational resources according to state activity and structural requirements.
- **Heterogeneous Hardware Execution** — Designing an implementation strategy that can support different hardware backends.

These directions are research objectives, not claims of proven superiority over existing architectures.

## 3. SXPL-4D Architecture

SXPL-4D is the underlying research architecture of Drαfta-Seed 1. Its conceptual components include:

| Component | Full Name | Research Role |
| --- | --- | --- |
| FCPE | Folded Curvature Propagation Engine | Geometric state propagation and folded-curvature representations |
| AST-4D | Adaptive Structured Topology | Structured relational topology and state organization |
| Rational SXPL | Rational Structured Propagation Layer | Rational-function-based state transformations |
| OASP | Overlap-Aware Shared Propagation | Shared computation across overlapping structural regions |
| AGE | Adaptive Geometry Execution | Adaptive state scheduling and execution |
| ACF | Adaptive Curvature Field | Dynamic geometric field representation |
| SLP | Structure-to-Language Projection | Mapping structured states into language-model outputs |

The names above describe the research components and their intended roles. Their implementations and responsibilities may evolve as the architecture is experimentally validated.

## 4. Technical Foundation

The project emphasizes native, hardware-oriented execution rather than relying exclusively on high-level framework abstractions. Current technical foundations include:

- C++20 as the primary systems implementation language.
- HIP / ROCm for AMD GPU execution.
- rocBLAS for GPU linear algebra operations.
- Native GPU-oriented training and inference components.
- Research and integration of the SNOR / BLAPO optimization framework.
- Python for supporting workflows such as data preparation, configuration, experiment orchestration, and evaluation.

### Hardware Support

| Backend | Status |
| --- | --- |
| AMD GPU / HIP / ROCm | Primary development and validation environment |
| NVIDIA GPU / CUDA | Planned compatibility; requires independent validation |
| CPU | Potential portability target; backend-specific validation required |

Listing a backend as a target does not imply that the complete training and inference stack has already been validated on that platform.

## 5. Model Information

| Field | Description |
| --- | --- |
| Model | Drαfta-Seed 1 |
| Model Family | DRAFTA |
| Architecture | SXPL-4D |
| Model Class | 64M-class target |
| Model Type | Experimental autoregressive language model |
| Development Status | Active research and development |

**Parameter Count Clarification**

The 64M designation refers to the intended model class, not a claim that every current prototype checkpoint contains exactly 64 million parameters.

The current accepted checkpoint (`runs/frozen/fcrd_transfer300_accepted.sxw`, SHA256 `06f53eac...0eef02`) contains **50,201,978 parameters (50.20M)** across 164 registered tensors: `w_emb [24000,1024]` = 24.58M (48.9%), SXPL compute core ~14.5M, plus CARM-X / DFR / UGD / HGM-X modules. A structured SXP expansion path 50.2M → 56M → 60M → 64M is specified in `reports/SXP_50M_AUDIT_AND_64M_PLAN.md`; expansion is scheduled **after** the 50.2M baseline passes open-generation acceptance. Exact parameter counts and configurations are reported alongside individual checkpoints.

## 6. Research and Evaluation

The project evaluates both language-modeling behavior and the efficiency of its underlying computational architecture. Areas of evaluation include:

- Language-modeling loss and perplexity.
- Autoregressive generation behavior.
- Long-context information retention.
- Structured and relational prediction.
- Training and inference throughput.
- GPU memory consumption.
- Runtime stability across supported hardware.
- Numerical stability and gradient behavior.

Performance comparisons should include reproducible configurations, evaluation protocols, hardware specifications, and appropriate baselines. No general performance or capability superiority over established language models is claimed at this stage.

## 7. Repository Roadmap

The repository is intended to develop into a structured research and engineering project. Planned areas include:

| Directory | Purpose |
| --- | --- |
| src/ | Core implementation |
| src/core/ | Core model and state operations |
| src/propagation/ | Structured propagation components |
| src/geometry/ | Geometric representations and transformations |
| src/rational/ | Rational-function operations |
| src/ast/ | Structured topology and relational components |
| src/backends/ | Hardware-specific execution backends |
| docs/ | Architecture and research documentation |
| configs/ | Model and experiment configurations |
| scripts/ | Training and evaluation utilities |
| tests/ | Correctness and regression tests |
| benchmarks/ | Performance and capability benchmarks |

This roadmap describes the intended organization. Directories and modules will be added as their implementations become available.

## 8. Development Status

Drαfta-Seed 1 is an experimental research project. The current focus is on:

1. Establishing a reproducible implementation of SXPL-4D.
2. Improving the efficiency of structured state propagation.
3. Validating the relationship between geometric organization and language-modeling performance.
4. Establishing reliable training and evaluation procedures.
5. Building a portable implementation foundation for heterogeneous hardware.

The project is not currently presented as a production-ready language model.

## 8.1 Current Validation Status (2027-01-06)

**Architecture upgrades landed:** R8 B1/B4/B5/B6 breakpoint fixes; CARM-X C0–C6 (independent read router, episodic memory, 4-head relational retrieval, explicit Entity/Relation/Source fields); HGM-X E1–E4; SXPL-UGD U0–U6 / P0–P3; SXPL-DFR direct fact-to-response decision; `SXPL_INC_DECODE` incremental chunk forward (bit-exact vs. full recompute). U5 true Prefix Scan parallelization and HGM-X true speculative decoding were evaluated and rejected on mathematical/architectural grounds.

**Throughput:** forward micro-benchmark 178 → 510 tok/s (2.86×); end-to-end decode 116.7 → 135.0 tok/s (1.16×); training throughput at B=64 / 32768 tok/step ~22K tok/s (DFR adds ~3–5%).

**Accepted capabilities (frozen 50.20M checkpoint):**
- FCR-Diverse (20 entity families, 971 unique bindings): Oracle 100% / autonomous retrieval 100%, including held-out family `Tor`.
- `carm_cons` cross-format invariance/equivariance: 15/15/15.
- DRAFTA-200 (Chinese MCQ, A+B 200 items): A 39/100, B 39/100; format compliance 77% / 78%.
- HF baselines on the same 200 items: GPT-2 124.44M 12.5%, SmolLM2-135M-Instruct 134.52M 20.0%, Pisces-1231-preview 139.92M 16–17%.

**Known gap — open natural-language generation:** the accepted checkpoint is a discriminative/label-predictor specialist; open questions such as "水的沸点是多少度？" degenerate into `<ans>` repetition. `scripts/make_open_sft.py` (v4) fixes the train/inference target alignment to standard next-token right-shift (`logits[i] → ids[i+1]`) and raises `MAX_TOK/MAX_TEXT` to 96/72; `scripts/run_drafta200.py` now treats `X<end>` as compliant. Open-generation SFT on the discriminative frozen checkpoint does not yet recover fluent language without degrading MCQ; the planned remedy is long-horizon open-generation SFT from a clean language baseline followed by FCR/MCQ transfer. See `reports/OPEN_SFT_V2_V3_DIAGNOSIS.md`.

**Optimizer compatibility:** the C++ `BlapoOptimizer` keeps the SNOR v1.1.1 host-side hyper-signature cache (`daf4e9ac`), but `third_party/snor_local/blapo_ffi.dll` must remain the **Dec 21 compatible build (222,208 B, SHA256 `f3c77d26...`)**; the Jan 2 253,440 B build (`blapo_ffi.dll.v111`) crashes at step 2 with RC=127. HIP SDK remains 7.2.3 (7.14.0 / 7.14.1 gave no stable gain). Device 0 = integrated gfx1036, device 1 = RX 7900 XT gfx1100; set `SXPL_HIP_DEVICE=1` explicitly.

## 9. Project Philosophy

DRAFTA is built around a simple principle:

> **The computational structure of a model should not be limited by the assumptions of existing architectures.**

The project investigates alternative representations and execution mechanisms while prioritizing reproducibility, measurable results, and transparent engineering.

**DRAFTA — Designed to Evolve.**

---

# 简体中文

## 1. 项目简介

**Drαfta-Seed 1** 是 DRAFTA 模型家族的首个实验性语言模型。

该项目基于 **SXPL-4D** 研究架构，探索一种不同于传统 Transformer 的语言建模计算基础。其研究核心包括结构化几何传播、折叠曲率表示、关系拓扑，以及基于有理函数的状态变换。

Drαfta-Seed 1 并不将语言建模局限于传统序列网络模块的堆叠，而是尝试研究结构化状态、几何关系和共享传播操作能否共同构成一种新的计算框架。

项目目前处于积极研究与开发阶段。架构、实现方式及性能仍在持续实验和验证中。

## 2. 研究方向

项目的核心研究问题是：

> *结构化几何传播能否为语言建模提供一种有效且可扩展的替代计算基础？*

主要研究方向包括：

- **折叠曲率表示（Folded-Curvature Representations）**：研究不同计算状态如何在保留各自身份的前提下，共享或重叠结构区域。
- **结构化关系拓扑（Structured Relational Topology）**：通过结构化拓扑组织，表达计算节点之间的关系。
- **有理状态变换（Rational State Transformations）**：研究使用有理函数作为非线性状态变换机制。
- **重叠感知共享传播（Overlap-Aware Shared Propagation）**：探索结构区域发生重叠时，共享计算的可能性。
- **自适应状态调度（Adaptive State Scheduling）**：根据状态活跃程度与结构需求动态分配计算资源。
- **异构硬件执行（Heterogeneous Hardware Execution）**：设计能够适配不同硬件后端的实现方案。

上述内容属于研究目标，并不代表已经证明其优于现有架构。

## 3. SXPL-4D 架构

SXPL-4D 是 Drαfta-Seed 1 的底层研究架构。其概念组件包括：

| 组件 | 完整名称 | 研究职责 |
| --- | --- | --- |
| FCPE | 折叠曲率传播引擎 | 几何状态传播与折叠曲率表示 |
| AST-4D | 自适应结构拓扑 | 结构化关系拓扑与状态组织 |
| Rational SXPL | 有理结构传播层 | 基于有理函数的状态变换 |
| OASP | 重叠感知共享传播 | 对重叠结构区域进行共享计算 |
| AGE | 自适应几何执行 | 自适应状态调度与执行 |
| ACF | 自适应曲率场 | 动态几何场表示 |
| SLP | 结构到语言投影 | 将结构化状态映射为语言模型输出 |

以上名称描述的是研究组件及其预期职责。随着架构实验和验证的推进，具体实现及模块职责可能发生调整。

## 4. 技术基础

项目强调原生、面向硬件的执行实现，而不是完全依赖高层框架抽象。当前技术基础包括：

- 使用 C++20 作为主要系统实现语言。
- 使用 HIP / ROCm 实现 AMD GPU 执行。
- 使用 rocBLAS 执行 GPU 线性代数运算。
- 原生 GPU 导向的训练与推理组件。
- SNOR / BLAPO 优化框架的研究与集成。
- 使用 Python 辅助数据准备、配置管理、实验编排和评估。

### 硬件支持

| 后端 | 状态 |
| --- | --- |
| AMD GPU / HIP / ROCm | 主要开发与验证环境 |
| NVIDIA GPU / CUDA | 计划支持，仍需独立验证 |
| CPU | 潜在可移植目标，需进行后端专项验证 |

将某个后端列为目标平台，并不代表整个训练和推理系统已经在该平台完成验证。

## 5. 模型信息

| 项目 | 说明 |
| --- | --- |
| 模型名称 | Drαfta-Seed 1 |
| 模型家族 | DRAFTA |
| 架构 | SXPL-4D |
| 模型档位 | 64M 级目标档位 |
| 模型类型 | 实验性自回归语言模型 |
| 开发状态 | 积极研究与开发中 |

**参数量说明**

64M 表示预期模型档位，并不意味着所有当前原型权重都已经达到 6400 万参数。

当前验收冻结权重（`runs/frozen/fcrd_transfer300_accepted.sxw`，SHA256 `06f53eac...0eef02`）为 **50,201,978 参数（50.20M）**，共 164 个注册张量：`w_emb [24000,1024]` 占 24.58M（48.9%），SXPL 计算核心约 14.5M，其余为 CARM-X / DFR / UGD / HGM-X 模块。结构化的 SXP 扩容路径 50.2M → 56M → 60M → 64M 见 `reports/SXP_50M_AUDIT_AND_64M_PLAN.md`；扩容排在 50.2M 基线通过开放生成验收之后。具体参数量与配置随各个 checkpoint 单独披露。

## 6. 研究与评估

项目同时评估语言建模行为与底层计算架构的执行效率。主要评估方向包括：

- 语言模型损失与困惑度。
- 自回归生成行为。
- 长上下文信息保持能力。
- 结构化与关系预测能力。
- 训练和推理吞吐量。
- GPU 显存占用。
- 不同硬件平台上的运行稳定性。
- 数值稳定性与梯度行为。

性能比较应当提供可复现的模型配置、评估协议、硬件规格以及适当的基线模型。在当前阶段，项目不宣称已经在综合性能或能力上超越成熟语言模型。

## 7. 仓库规划

本仓库计划逐步发展为结构清晰的研究与工程项目。计划中的目录包括：

| 目录 | 用途 |
| --- | --- |
| src/ | 核心实现 |
| src/core/ | 模型核心与状态操作 |
| src/propagation/ | 结构化传播组件 |
| src/geometry/ | 几何表示与变换 |
| src/rational/ | 有理函数运算 |
| src/ast/ | 结构拓扑与关系组件 |
| src/backends/ | 硬件专用执行后端 |
| docs/ | 架构与研究文档 |
| configs/ | 模型及实验配置 |
| scripts/ | 训练与评估工具 |
| tests/ | 正确性与回归测试 |
| benchmarks/ | 性能与能力基准测试 |

以上是预期的仓库组织规划，实际目录与模块将随实现逐步建立。

## 8. 开发状态

Drαfta-Seed 1 是一个实验性研究项目。当前重点包括：

1. 建立可复现的 SXPL-4D 实现。
2. 提升结构化状态传播的执行效率。
3. 验证几何组织方式与语言建模性能之间的关系。
4. 建立可靠的训练与评估流程。
5. 构建支持异构硬件的可移植实现基础。

目前项目尚未定位为可直接用于生产环境的成熟语言模型。

## 8.1 当前验证状态（2027-01-06）

**已落地架构升级：** R8 B1/B4/B5/B6 断点修复；CARM-X C0–C6（独立读路由、情景记忆、4 头关系检索、显式 Entity/Relation/Source 字段）；HGM-X E1–E4；SXPL-UGD U0–U6 / P0–P3；SXPL-DFR 事实直连决策；`SXPL_INC_DECODE` 增量 chunk 前向（与全量重算逐位等价）。U5 真 Prefix Scan 并行化与 HGM-X 真投机解码经数学与架构评估后否决。

**吞吐：** 前向微基准 178 → 510 tok/s（2.86×）；端到端解码 116.7 → 135.0 tok/s（1.16×）；训练口径 B=64 / 32768 tok/step 约 22K tok/s（DFR 开销约 3–5%）。

**已验收能力（50.20M 冻结权重）：**
- FCR-Diverse（20 个实体族、971 个唯一绑定）：Oracle 100% / 自主检索 100%，含未见实体族 `Tor`。
- `carm_cons` 跨格式不变性/等变性：15/15/15。
- DRAFTA-200（全中文 MCQ，A+B 共 200 题）：A 39/100、B 39/100；格式合规 77% / 78%。
- 同题 HF 基线：GPT-2 124.44M 12.5%、SmolLM2-135M-Instruct 134.52M 20.0%、Pisces-1231-preview 139.92M 16–17%。

**已知缺口 — 开放自然语言生成：** 当前验收权重是判别式/标签预测专精模型，问「水的沸点是多少度？」会退化为 `<ans>` 重复。`scripts/make_open_sft.py`（v4）已把训练/推理 target 对齐修正为标准 next-token 右移（`logits[i] → ids[i+1]`），并将 `MAX_TOK/MAX_TEXT` 提升到 96/72；`scripts/run_drafta200.py` 已把 `X<end>` 判为合规。在判别式冻结权重上做开放生成 SFT 尚未能同时保住 MCQ 与自然句；计划路径是从干净语言基线做长程开放生成 SFT，再接 FCR/MCQ 迁移。详见 `reports/OPEN_SFT_V2_V3_DIAGNOSIS.md`。

**优化器兼容性：** C++ `BlapoOptimizer` 保留 SNOR v1.1.1 主机侧 hyper 签名缓存（`daf4e9ac`），但 `third_party/snor_local/blapo_ffi.dll` 必须保持 **Dec 21 兼容版（222,208 B，SHA256 `f3c77d26...`）**；Jan 2 的 253,440 B 版本（留存为 `blapo_ffi.dll.v111`）会在 step 2 以 RC=127 崩溃。HIP SDK 维持 7.2.3（7.14.0 / 7.14.1 无稳定收益）。device 0 = 核显 gfx1036，device 1 = 独显 RX 7900 XT gfx1100，需显式设置 `SXPL_HIP_DEVICE=1`。

## 9. 项目理念

DRAFTA 坚持一个简单的原则：

> **模型的计算结构，不应该被现有架构的固有假设所限制。**

我们探索不同的表示方式与执行机制，同时坚持可复现、可测量和工程透明的研究原则。

**DRAFTA — Designed to Evolve.**

---

## License

The project license has not yet been finalized. Licensing information will be added after reviewing the ownership and licensing compatibility of the source code, dependencies, and model artifacts.

项目许可证尚未最终确定。在核实源代码、第三方依赖及模型产物的权属与许可证兼容性后，将补充正式许可信息。

## Citation

A citation format will be provided when the project reaches a stable public research release.

项目进入稳定的公开研究发布阶段后，将提供正式引用格式。

## Disclaimer

This repository documents an ongoing research project. Architectural descriptions, implementation plans, and experimental objectives should not be interpreted as verified performance claims.

本仓库记录的是一个持续推进中的研究项目。架构描述、实现规划和实验目标不应被视为已经验证的性能声明。
