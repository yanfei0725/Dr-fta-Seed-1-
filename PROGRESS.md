# SXPL-4D 项目进度总览（主代理更新：2027-01-01 08:06）

> 口径声明：**20 亿 Token 是用户指定的目标语料混合配比规模，不是已训练 Token 数。** 正式各阶段 Token 数按 `runs/master_suite_status.json` 的 `formal_token_accounting` 分项记录；LR 校准、诊断、过拟合与 smoke 测试 Token 均不计入正式预训练 Token。

## 一、当前正在运行（08:06 实测核实）
1. **正式 11 阶段 Master Suite**（**08:05 启动**，主控 Python PID = **20276**，PID 文件 `runs/master_suite.pid` 与 `runs/formal_suite/master_suite.pid`）
   - 启动命令：`python K:\SXPL4D\scripts\run_master_stage_suite.py --p2-bp 1`
   - 实时状态文件：`runs/master_suite_status.json`（每 5 秒原子刷新：`state`、`current_stage`、`train_live`（含 `last_val_lm_ce`、`last_val_lm_ce_w`、`last_val_ce_zh/en/other`、`last_struct_ast_top1`）、`formal_token_accounting`、`speed_alerts`、各阶段 `val_curve`）
   - 事件流：`runs/formal_suite/events.jsonl`；各阶段日志 `runs/formal_suite/*.console.log` 与 `*.log`（首行 `CMD:` 记录完整 `key=value` 参数）
   - 训练产物目录：`runs/<阶段名>/`（`train_log.jsonl` 每次启动自动备份旧目录防 `app` 串日志、`val_log.jsonl`、`train_status.json`、`ckpt/`、`train_done.json`）
2. **专门的 5 分钟汇报子代理**：`o_000H5iH3GIn`（running，每 300 秒覆盖 `reports/LATEST.md` 并追加 `reports/HISTORY.md`，已同步最新主控 PID 20276 与全部口径，绝不停）。

## 二、LR 校准收官结论与正式超参（`runs/chosen_master_hparams.json`）
- **修复 Baseline `a=4` 梯度未按 `1/a` 平均 bug 后**（旧 P5 等效 `lr≈0.04` 导致 `val_ce` 8.335→8.728 发散，已于 07:21:46 主动终止）：
  - Baseline 300 步校准：`0.001 const`→`8.296`、`0.002 cos`→`8.262`、`0.004 cos`→**`8.099`**、`0.008 cos`→`8.144`；600 步精修 `0.004`→`8.075`，`0.006` 中期有波动（600 步 ~8.14）。
  - SXPL 300 步校准：`0.003`→`7.925`、`0.006`→**`7.812`**（300 步即比 Baseline 最优低 0.287 nats）、`0.015`→`7.823`。
- **正式注入超参**：
  - `P5_base_100M`：`lr=0.004, min_lr_ratio=0.05, decay=cosine, warmup_steps=20`（当前实测 wall ~114K tok/s，BLAPO 1.85ms，VRAM 16.62GB）。
  - `P2_sxpl_100M`：`lr=0.006, min_lr_ratio=0.05, decay=cosine, warmup_steps=20`（`B=64,a=1,seg=1,bucket_persist=1`）。
  - `RegMix_struct2pct/5pct/10pct`：统一 `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20`（从 P2 `final.sxw` 起步、全新 BLAPO、`joint` 权重、`allow_cons=1`，仅 `struct_mult=0.387755/1.0/2.111111` 不同）。
  - `P3_sxpl_struct_30M`：续 P2 `final.sxw + final.blapo`（`start_step=1`），`joint` 权重，`lr=0.003, min_lr_ratio=0.05, cosine, warmup=20`。

## 三、正式 11 阶段清单与精确 Token 预算（每优化步 32,768 token）
1. `P5_base_100M`：Baseline 44.81M，`B=16,a=4,bp=4`，3052 步 = **100,007,936 token**
2. `P2_sxpl_100M`：**正式 P2** SXPL 44.20M，`B=64,a=1,bp=1`，3052 步 = **100,007,936 token**（与 P5 同 seed=20261214、每 64 行窗口逐 token 同源）
3. `Eval_P2_100M`：Gate A/B/C/D、`cpu_parity_nch=1` CPU/HIP parity、154 条 OOD 贪心、40 条 ~2K needle、推理速度
4. `Eval_Base_100M`：Baseline 同口径 val + Gate B + 速度 + 完全相同 OOD/needle prompt 集（`skip_speed_bench=1` 防 Baseline 自测 arena OOM）
5–7. `RegMix_struct2pct / 5pct / 10pct`：各 450 步 = **14,745,600 token**
8. `Eval_RegMix_arms`：三臂同一固定 154 条 OOD prompt 贪心对比（需三臂全部成功）
9. `P3_sxpl_struct_30M`：915 步 = **29,982,720 token**
10. `Eval_P3_final`：P3 终验全套 Gate + OASP/AGE 消融 + OOD + 2K needle + 速度
11. `P4_gates_microbench`：`test_model_gates.exe` + **`bench_wgrad.exe`（rocBLAS `beta=1` 融合累加 vs `beta=0`+独立 add 未融合基线）**

## 四、关键工程增强与验证基线（本轮新增）
- `run_val` 零额外计算开销新增 `val_ce_zh / val_ce_en / val_ce_other / val_lm_ce_w`（按训练 `p` 边际加权的验证 CE），原 `val_lm_ce`（20 桶等权，其中 `other` 语言占 7/20=35% 权重而训练仅 5%）保留不变。
- 已算精确验证窗基线：均匀随机 CE `10.0858`（PPL 24,000）、unigram CE `8.1878`（PPL 3,597）、插值 bigram CE `6.4755`（PPL 649）。
- 预期进度（实测为准）：P5 约 08:21 完 → P2 约 09:35 完 → RegMix 与评测约 10:30 → P3 约 10:56 → 全部完成约 **11:20**。

## 五、安全边界（全程未违反）
- 只用本机最新补丁版 `blapo_ffi.dll`（版本强校验 `25261214`），纯 BLAPO INE 路径，无 Adam/AdamW/Adafactor 回退。
- `pyragate` 的 `model/`、`tools/` 与 `K:\ai\_engines\_bridge\SNOR-optimizer` 严格只读、未改动未回拷。
- 数据先筛质量并按语言×内容×σ 分桶（63 物理桶、60 训练调度条目），单 micro-batch 只抽单一桶不混池，语言边际严格 55/40/5。
- 未触碰用户 `pythonw.exe`（PID 14180 `bridge_watchdog.py`、PID 14636 `wb-account-sync.py`）。
