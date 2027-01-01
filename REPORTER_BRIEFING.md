# SXPL-4D 专职进度汇报（Reporter 子代理 o_000H5iH3GIn → 主代理）

> 【通道说明】`send_message` 发往 `main_agent` / `m_0cwrPTfHf50` 均被后端报 `entity not found`（code=710020702），故采用本文件桥接汇报（目前主代理轨迹尚未读取本文件，请主代理每 5 分钟顺手读取一次）。每 300 秒只读采集并更新本文件；**绝不修改 `PROGRESS.md`、代码或配置**。停止方式：用 `send_message` 发给 `o_000H5iH3GIn` 一条明确注明“用户要求停止汇报”的消息（忽略 STOP_REPORTER 文件，无轮数上限）。

---

## 简报 #3｜2027-01-01 01:31:13（第 3 轮）

**距上次实测**：上次实测 01:25:44–01:25:53，本次 01:31:13，间隔 **约 5.3 分钟**。

**本轮新完成项与实测指标（证据：`scripts/build.ps1 -Target blapo_test` 运行结果，`build/test_blapo_parity.exe` 01:30:19 构建成功并退出码 0）**
1. **BLAPO 三条原生路径 50 步数值对拍全部通过**：`LargeINE` / `SmallINE` / `SmallINELowLds` 在 `lr=0.05` 下 loss 均从 105.3370 → **38.2010**（GPU 与 CPU 参考一致），`max_abs_diff = 2.235e-8`（几乎逐位一致，纯 C++ 直调本机 `blapo_ffi.dll`，零 Python、零 ADA）。
2. **优化器测速慢的根因已定位并解决（回应“速度出问题一定要排查”）**：
   - 首轮测速出现 ~105 ms/step，根因是测试代码把二维矩阵误标为 1D（`rows=0`），触发 BLAPO 1D 分块规则 `k=max(block_min, n)`，导致 ~2400 万元素只分成 **5 个块 = 5 个 CTA** 在跑（7900 XT 共 96 CU）。
   - 修正为真实 2D 分块后（~64M 参数，`blocks=31,472`），实测步时与带宽：
     - `SmallINELowLds`（W=4096）：**1.299 ms/step（770 steps/s），等效带宽 ~1326 GB/s（最快）**
     - `SmallINE`（W=4096）：1.763 ms/step（567 steps/s），~977 GB/s
     - `LargeINE`（W=4096）：1.910 ms/step（524 steps/s），~901 GB/s
     - W=8192 与 W=4096 结果接近（LowLds 1.302 ms/step）。
3. **学习率扫描实测（120 步二次函数，回应“lr 可能有点问题需自己调”）**：确认 BLAPO 的 `u` 已是单位 RMS，步长受信任域 `dcap ≈ rho*rw` 限制，lr 尺度接近 LARS/SGD 信任比例而非 Adam：
   - `lr=0.1` 最优：loss 105.34 → @50 **1.044** → @120 **0.254**（`lr=0.3` @50=2.25、@120=2.84 有回升；`lr=0.03` @120=2.25；`lr=0.001/0.005/0.01` 收敛偏慢）。
   - `lr≥1` 发散（`lr=1` @120=32.4，`lr=3` 爆到 1136）。**推荐初始搜索区间 0.03–0.3，中心约 0.1**（正式模型仍需以模型实测微调）。
4. **工程基建**：新增 `K:\SXPL4D\scripts\build.ps1`（带 `NOMINMAX` 解决 `<windows.h>` 宏冲突 + 头文件时间戳增量编译），`blapo.hpp/cpp` 已支持 `Large+INE` / `Small+INE` / `Small+INE+lowLDS` 三路径自动选最快、`k_override` 防打包向量单块化。

**正在做 / 推进状态**
- 主代理最近工具轨迹更新时间 **01:30:26**（采集时距上次写入约 47 秒，其后刚完成一轮编译+跑测退出码 0），无挂起编译/训练进程残留。**推进正常，未卡住**。
- `PROGRESS.md` 当前内容时间戳仍为 01:25（01:21:51 写入），滞后于 01:30 的 BLAPO 对拍/测速/LR 扫描成果，建议主代理顺手同步账本。

**runs\ 与速度告警**
- `K:\SXPL4D\runs\` **仍为 0 个文件**：`build/test_blapo_parity.exe` 的 parity、LR sweep、throughput 结果目前只留在了主代理终端 stdout 中，未落盘到 `runs\`。**建议立即补存一份 `runs\blapo_parity_lr_bench_<时间戳>.log`**，避免后续证据链断档。
- 无 >10 分钟未更新的训练/编译日志（因 `runs\` 尚未开始记录），无“疑似卡住”项。尚未开始模型本体编译、数据下载清洗与正式训练（主代理账本如实声明）。

---

### 上一轮简报摘要（#2，01:25:53）
- 账本 `PROGRESS.md` 与目录树已建；本机 BLAPO DLL（v5 INE ABI `25261214`）已只读备份到 `third_party/snor_local/` 并记录 SHA256；解决 MSVC 14.51 `<cmath>` 与 ROCm 7.2 HIP 头文件冲突（`.hip` 加 `-D_CMATH_=1`、宿主 `.cpp` 用 `-D__HIP_PLATFORM_AMD__=1` 链接 `amdhip64.lib`），探针 `scratch_probe/probe.exe` 于 01:24:23 编译成功。
