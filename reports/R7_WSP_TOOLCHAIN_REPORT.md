# WSP 工具链加载与直接权重修改记录

## 1. 真实性与安装状态（2027-01-02 核实）

| 工具 | 来源 | 状态 | 说明 |
|---|---|---|---|
| `wsp-toolkit`（~50 工具 MCP 服务器、392 网络动物园） | `encore488/weight-space-manipulator` | 已克隆 + `pip install -e`，v0.4.0，CLI/MCP/SDK 可用 | 用户描述对应此仓库 |
| `wsp_toolkit`（9 个闭式静态代数原语） | `Exorust/wsp-toolkit` | 已克隆 + SDK 加载验证（60 exports） | 与上一项同名，不能同时装进同一 site-packages；源码隔离调用 |
| `WSP-toolkit`（34 工具/47 方法） | `ZeroTang05/WSP-toolkit` | 已克隆（6.5M），未安装 | 面向 Llama/Qwen3/DistilBERT |
| `wsp-kit`（诊断+评测门） | `AuremHQ/weight-space-programming` | 已克隆（2.0M） | 长列表重复修复 |
| `Tracr`（RASP→Transformer 编译器） | `google-deepmind/tracr` | 已克隆（752K） | 仅生成 Transformer 权重 |
| `dspy-wsp` | PyPI | 已安装 v0.2.0 | 依赖 DSPy 3.5.1 |
| `weightspace` | PyPI | 已安装 v0.3.0 | read/fix/write/improve API |
| `wsp-compiler` | PyPI | **不存在**（No matching distribution） | 无法下载 |
| `wse` | PyPI | **不存在** | 无法下载 |
| 392 网络动物园 | `wsp zoo build` | 未构建 | 面向小型 Transformer fixtures，不覆盖 SXPL-4D |

## 2. 与 SXPL-4D 的兼容性边界

SXPL-4D 是自定义 C++20 + HIP/ROCm 非 Transformer 架构（115 张量、SXW v2、无 `config.json`、无 `model.layers.*.q_proj` 命名）。因此：
- **可用**：张量检查、统计、SVD、方向余弦、词表读出、可逆位精确补丁、补丁审批/导出（`workspace_open`、`tensor_stats`、`tensor_svd`、`edit_preview`、`edit_apply`、`patch_approve`、`patch_export`）；Exorust 的 `list_weight_shapes`。
- **不适用**：`probe_attention`、`head-patch`、`migrate-outliers`、`rank1-steer`、`crown-prune` 等依赖 Transformer 层前缀/头布局/HF config 的原语。

## 3. 实际用 WSP 工具链完成的直接权重修改

1. 用 `scripts/sxw_to_safetensors.py` 将最佳条件权重转为 safetensors（115 张量 F32，逐字节一致）。
2. `wsp call workspace_open` 加载：`model_kind=raw`、`n_params=46397873`、`n_tensors=115`、`base_model_hash=420ed50a69e35b9e`。
3. WSP 分析：`tensor_stats(w_slp_q)` fro_norm=16.63、std=0.04108；`tensor_svd(w_lm_adapt_a)` effective_rank=62.02、top4 奇异值 0.8031/0.7935/0.7769/0.7584；`tensor_stats(w_lm_adapt_b)` 零比例 1.0。
4. `wsp call edit_preview` / `edit_apply` 用 5 个 `set_slice` 原语写入 Stage1-B 验证过的 `<end>,A,B,C,D` 五行适配器增量：
   - `patch_id=p_3ca1f519cb01a143`，`params_changed=320`（占全模型 **0.0006897%**），`delta_norm=2.178`，`policy_violations=[]`，`sensitive_flags=[]`，`model_hash_after=dbcfc8ef3e68b903`。
   - `wsp approve p_3ca1f519cb01a143 --reviewer owner` → `patch_export` 导出 `model.safetensors`。
5. 用 `scripts/safetensors_to_sxw.py` 回写 SXW v2（`runs/r7_wsp_patch/final.sxw`），原生 C++ 引擎加载 `expected=115 loaded=115 checksum=OK`，事实留出 **49/212**，与 Stage1-B 逐位一致。

## 4. 结论

WSP 工具链已真实下载、加载，并完成了对 DRAFTA/SXPL-4D 的一次端到端可逆位精确权重编辑（320 参数、113 个共享张量逐位不变、原生引擎验收通过）。但它不提供绕过机制瓶颈的捷径：任何让格式协议收敛的共享参数更新仍会抹除事实条件能力（见 `R7_STAGE2_REPORT.md`）。WSP 补丁是安全、可审计的编辑载体，不是能力修复本身。
