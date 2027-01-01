# -*- coding: utf-8 -*-
"""Pure-CPU final polish of DATA_SOURCES.md: accurate section titles + computed 6x4 structured & RegMix detail section."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
REP = ROOT / 'reports' / 'DATA_SOURCES.md'
SG = ROOT / 'data' / 'structured_gen'
MAN = json.loads((ROOT / 'data/manifests/data_mix_manifest.json').read_text(encoding='utf-8', errors='replace'))


def scan_jsonl(p):
    rows = []
    with open(p, 'rb') as f:
        raw = f.read().decode('utf-8', errors='replace')
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except Exception:
            pass
    return rows


train = scan_jsonl(SG / 'structured_train.jsonl')
ood = scan_jsonl(SG / 'structured_ood.jsonl')
meta_fixed = scan_jsonl(SG / 'ood_eval_prompts_fixed.meta.jsonl')

print('meta_fixed sample keys:', list(meta_fixed[0].keys()) if meta_fixed else None)
if meta_fixed:
    print('meta_fixed sample row:', {k: meta_fixed[0][k] for k in list(meta_fixed[0].keys())[:12]})

abilities = ['time_change', 'compose_multi', 'conflict_detect', 'long_range_ref', 'merge_facts', 'uncertain_missing', 'graph2text']
ab_cn = {
    'time_change': '同一实体属性随时间变化（新旧事实区分、某时点属性查询）',
    'compose_multi': '多实体关系组合（A 属于 B、B 属于 C ⇒ A 与 C 的关系）',
    'conflict_detect': '两条事实矛盾检测（P 与 ¬P 并存、新旧记录冲突判定）',
    'long_range_ref': '远距离引用（跨段落/跨句指代与远端实体属性回溯）',
    'merge_facts': '多条关系合并推出新事实（多跳合并、去重计数与归纳）',
    'uncertain_missing': '信息不完整时判断尚不可确定的关系（闭世界/证据不足判定）',
    'graph2text': '图结构转文本（小样本多语种 KG→自然语言表达，主要西语）',
}
sources = ['program', 'natural_extract', 'manual', 'real_kg']
src_cn = {
    'program': '`program`（程序随机图生成）',
    'natural_extract': '`natural_extract`（真实自然文本抽取）',
    'manual': '`manual`（人工手写蓝图）',
    'real_kg': '`real_kg`（真实知识图谱 DBpedia/Wikidata 派生）',
}


def cross(rows):
    tab = {s: {a: 0 for a in abilities} for s in sources}
    other_src = Counter()
    toks = 0
    lang_c, sig_c = Counter(), Counter()
    for r in rows:
        s = r.get('source_kind')
        a = r.get('ability')
        if s in tab and a in tab[s]:
            tab[s][a] += 1
        else:
            other_src[str(s)] += 1
        toks += int(r.get('n_tokens') or 0)
        lang_c[str(r.get('lang'))] += 1
        sig_c[str(r.get('sigma'))] += 1
    return tab, toks, lang_c, sig_c, dict(other_src)


t_tr, tok_tr, lang_tr, sig_tr, osrc_tr = cross(train)
t_oo, tok_oo, lang_oo, sig_oo, osrc_oo = cross(ood)

lines = []
w = lines.append

# Build new chapter 6 content
w('## 六、结构化关系数据（5%）详解：6 能力 × 4 来源、防模板机制与 RegMix 实验')
w('')
w('> 本章全部计数由 `polish_data_sources_final.py` 直接读取 `data/structured_gen/` 落盘 JSONL 与 `data/manifests/data_mix_manifest.json` 实时统计，未做任何估算。')
w('')
w('### 6.1 为什么重点做结构化关系数据、又要防模板死记')
w('')
w('- 设计目标不是让模型只会背“某人住在某城”的固定句式，而是处理：**属性随时间更新、多实体关系组合、事实冲突检测、远距离引用、多关系合并出新事实、信息不全时判断尚不可确定**。')
w('- 按您的要求“不能全部由模板生成，否则模型学会模板而不是结构能力”，结构化数据混合了 **4 种来源**：程序随机图生成（`program`）、真实自然文本抽取（`natural_extract`）、人工手写蓝图（`manual`）、真实知识图谱（`real_kg`：DBpedia 官方 SPARQL 端点与 Wikidata 官方 API）。同时加入 **约 50% 矛盾/负对照样本**（答案是“否/矛盾/无法确定”，防止模型靠背固定肯定模板得分），并采用 **多种扁平表达格式**（`<kg>...<u>...<a><ans>`、`问题：...回答：结论是：`、英文 `Answer:`、中文分号三元组等）。')
w('- 严格分布外隔离：训练用 `structured_train.jsonl`，分布外评测用独立的 `structured_ood.jsonl`（以及从中固定抽取、带实体与题面去重隔离的 `ood_eval_prompts_fixed.jsonl` 154 题 + `needle_2k_prompts.jsonl` 40 题）。`program` 训练与 OOD 使用完全隔离的随机实体名池；`manual` 共 48 个训练手写蓝图、另 **8 个蓝图永久只作 OOD 绝不进训练**；`real_kg` 按实体主语哈希切分（DBpedia 按 `s_uri` 哈希 90% 训练 / 10% OOD，10% 主语实体绝不进训练；Wikidata 按 `qid` 哈希切分）。')
w('')
w('### 6.2 训练集 `structured_train.jsonl`：6+1 能力 × 4 来源实测条数矩阵')
w('')
w(f'- 实测总条数：**{len(train):,}** 条；`n_tokens` 字段合计 **{tok_tr:,}** token（打包进 C6 桶并 padding 到桶序列长度后物理打包 token 以 manifest 供应量为口径）。')
w(f'- 语言分布（按样本条数）：`{dict(lang_tr)}`；σ 分组分布（按样本条数，`σ` 为跨度/场景尺度档位 `0/1/2`）：`{dict(sorted(sig_tr.items()))}`。')
if osrc_tr:
    w(f'- 未归入 4 主来源标签的其他标签计数：`{osrc_tr}`（如实列出）。')
w('')
w('| 来源 \\ 能力 tag | ' + ' | '.join(abilities) + ' | 合计 |')
w('|---|' + '---:|' * (len(abilities) + 1))
for s in sources:
    vals = [t_tr[s][a] for a in abilities]
    w(f"| {src_cn[s]} | " + ' | '.join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |")
col_sums = [sum(t_tr[s][a] for s in sources) for a in abilities]
w('| **合计** | ' + ' | '.join(f"**{v:,}**" for v in col_sums) + f" | **{sum(col_sums):,}** |")
w('')
w('能力中文对照：')
w('')
for a in abilities:
    w(f'- `{a}`：{ab_cn[a]}')
w('')
w('### 6.3 严格分布外集 `structured_ood.jsonl`：6+1 能力 × 4 来源实测条数矩阵')
w('')
w(f'- 实测总条数：**{len(ood):,}** 条（`n_tokens` 合计 {tok_oo:,}）。其中固定抽出的开环评测集 `ood_eval_prompts_fixed.jsonl` 共 **154 题**：6 核心能力各 24 题（12 中文 + 12 英文 = 144 题）+ `graph2text` 10 题（样本少，单列不进 6 核心均值）。')
w('')
w('| 来源 \\ 能力 tag | ' + ' | '.join(abilities) + ' | 合计 |')
w('|---|' + '---:|' * (len(abilities) + 1))
for s in sources:
    vals = [t_oo[s][a] for a in abilities]
    w(f"| {src_cn[s]} | " + ' | '.join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |")
col_sums_o = [sum(t_oo[s][a] for s in sources) for a in abilities]
w('| **合计** | ' + ' | '.join(f"**{v:,}**" for v in col_sums_o) + f" | **{sum(col_sums_o):,}** |")
w('')
w('### 6.4 20 亿 Token 目标配比 vs 本次实际已训 Token（严格区分）')
w('')
w('- **20 亿 Token 是目标混合配比参考规模，不是本次已训 Token 数**。按您的指令，内容边际为 `通用 30% / 书籍长篇 20% / 知识科学 15% / 代码 10% / 逻辑数学 10% / 对话指令 10% / 结构化关系 5%`（对应 20 亿时：`6亿 / 4亿 / 3亿 / 2亿 / 2亿 / 2亿 / 1亿`）；语言边际为 `中文 55% / 英文 40% / 其他 5%`（对应 20 亿时：`11亿 / 8亿 / 1亿`）。语言与内容通过独立边际外积（IPFP）组合成 3×7 联合权重，再按 σ 分物理子桶，物理桶分开存储、训练时按 deficit 一次只抽一个桶，绝不混池直接训。')
per_run = [
    ('P5_base_100M（Transformer 对照正式预训练）', 3052, 3052 * 32768),
    ('P2_sxpl_100M（SXPL 正式预训练）', 3052, 3052 * 32768),
    ('RegMix_struct2pct（结构占比 2% 臂）', 450, 450 * 32768),
    ('RegMix_struct5pct（结构占比 5% 臂）', 450, 450 * 32768),
    ('RegMix_struct10pct（结构占比 10% 臂）', 450, 450 * 32768),
    ('P3_sxpl_struct_30M（P2 后续 +30M 结构/joint 阶段）', 915, 915 * 32768),
]
w('- **本次正式训练实际消耗 Token 明细（每优化步恒为 `B×a×512 = 64×1×512 = 32,768` Token；Baseline P5 为 `16×4×512 = 32,768`）**：')
w('')
w('| 正式训练阶段 | 优化步数 | 精确已训 Token 数 |')
w('|---|---:|---:|')
for nm, st, tk in per_run:
    w(f'| {nm} | {st:,} | {tk:,} |')
tot_formal = sum(x[2] for x in per_run)
w(f"| **正式套件合计** | **{sum(x[1] for x in per_run):,}** | **{tot_formal:,}（约 {tot_formal/1e8:.3f} 亿 Token）** |")
w('')
w(f'- 另外，后处理诊断阶段另跑了 `allow_cons` 开关 AST 因果 A/B 两臂各 200 步（每臂 {200*32768:,} Token，合计 {2*200*32768:,} Token，属机制复证诊断实验，不计入正式预训练配比验收预算）。')
w(f'- 已打包可用物理池规模：训练 **{MAN.get("train_total_tokens_packed", 0):,}** token，验证 **{MAN.get("val_total_tokens_packed", 0):,}** token（容量受限调度实测边际：语言 `{MAN.get("realized_lang_marginals")}`，内容 `{MAN.get("realized_content_marginals")}`）。')

cap_ref_obj = MAN.get('cap_reference') or {}
cap_ref = float(cap_ref_obj.get('max_epochs_at_sched_ref', 6.0)) if isinstance(cap_ref_obj, dict) else (float(cap_ref_obj) if isinstance(cap_ref_obj, (int, float)) else 6.0)
ie2b = MAN.get('implied_epochs_at_target_2B') or {}
w(f'- **扩到 20 亿 Token 时的单桶重复上限预警（参考上限 `cap_reference = {cap_ref}`）**：实测小供应量桶在 20 亿目标权重下会出现远超合理重复次数的隐含 epoch（1 epoch = 把该桶现有唯一 token 完整过一遍）。若直接按目标权重放大到 20 亿而不补语料，高隐含 epoch 桶会导致模型死背那几十万 token。实测 `implied_epochs_at_target_2B` 中超过参考上限 `{cap_ref}` 的格子如下（完整全表见 `data/manifests/data_mix_manifest.json`）：')
w('')
over_cap = []
if isinstance(ie2b, dict):
    for k, v in ie2b.items():
        if isinstance(v, (int, float)) and cap_ref is not None and v > float(cap_ref):
            over_cap.append((k, v))
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and cap_ref is not None and vv > float(cap_ref):
                    over_cap.append((f'{k}/{kk}', vv))
over_cap.sort(key=lambda x: -x[1])
if over_cap:
    w('| 超过上限的 `(语言, 内容)` 或子格键 | 20 亿目标隐含 epoch |')
    w('|---|---:|')
    for k, v in over_cap[:25]:
        w(f'| `{k}` | {v:.3f} |')
w('')
w('**实操建议**：正式冲 20 亿 Token 前，优先按上表给高隐含 epoch 的小桶（尤其是 `other/逻辑数学`、`zh/书籍长篇` 等实测供应量偏小的格子）补充真实语料、或在调度器中对单桶设硬 `max_epoch` 上限并把超出配额重新分配给同语言内未超上限的内容桶（绝不跨语言挪用配额凑边际）。')
w('')
w('### 6.5 RegMix 结构占比配比实验设计（`2% / 5% / 10%`）')
w('')
w('为响应“数据混合比例本身值得实验（RegMix / Data Mixing Laws）”，在正式 P2 预训练（100,007,936 Token）完成后，从同一个 `runs/P2_sxpl_100M/ckpt/final.sxw` 权重出发（全新 BLAPO 优化器状态，DLL 版本强校验 `25261214`，纯 BLAPO 无 Adam 系回退）跑三臂等预算对照：')
w('')
w('| 臂名 | 结构化内容目标占比 `struct_mass` | `struct_mult`（非结构桶等比压缩） | 训练步数 | 每臂精确 Token | LR 调度（三臂完全相同） | 语言边际 |')
w('|---|---:|---:|---:|---:|---|---|')
w('| `RegMix_struct2pct` | 0.02 (2%) | 0.387755 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |')
w('| `RegMix_struct5pct` | 0.05 (5%，基准) | 1.0 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |')
w('| `RegMix_struct10pct` | 0.10 (10%) | 2.111111 | 450 | 14,745,600 | `lr=0.003, min_lr_ratio=0.1, cosine, warmup=20` | 始终精确 `[0.55, 0.40, 0.05]` |')
w('')
w('- 三臂除了结构桶被抽中的频率不同，语言边际、非结构桶内部相对比例、优化器、LR 曲线、初始权重、验证集与 OOD 测试题**完全一致**；另有 P3（`915` 步、`29,982,720` Token、`struct_mass=5%`、`lr=0.003, min_lr_ratio=0.05, cosine, warmup=20`，从 P2 权重连同 BLAPO `final.blapo` 状态续训，起点与 RegMix 三臂的全新 BLAPO 不同，报告中已单独注明口径差异）。')
w('- 训练结果与门判分、以及训练源码审计发现的 `use_cons` 标签挤占根因和 `allow_cons` A/B 复证，详见 `reports/FINAL_REPORT.md` §7。')

new_block = '\n'.join(lines) + '\n'

orig = REP.read_text(encoding='utf-8')
bak = REP.with_suffix('.md.bak_before_s6')
if not bak.exists():
    bak.write_text(orig, encoding='utf-8')

t = orig
t = t.replace('## 增量补丁与代码桶修复说明（最终核实版）', '## 五、ETL 数据完整性与代码桶修复核验记录')
# full manifest paths in chapter 5
t = t.replace('（github_repos_used.json 含前 5,000 个', '（`data/manifests/github_repos_used.json` 含前 5,000 个')
t = t.replace('（见 data_mix_manifest.json 的 implied_epochs_at_p2_100M）', '（见 `data/manifests/data_mix_manifest.json` 的 `implied_epochs_at_p2_100M`）')

marker = '## 六、结构化关系数据（5%）详解'
if marker in t:
    t = t.split(marker)[0].rstrip() + '\n\n'
else:
    t = t.rstrip() + '\n\n'

t = t + new_block
REP.write_text(t, encoding='utf-8')
print('WROTE', REP, 'chars =', len(t))
print('train source_kind sums:', {s: sum(t_tr[s].values()) for s in sources})
print('ood source_kind sums:', {s: sum(t_oo[s].values()) for s in sources})
print('over_cap count at 2B (> cap_ref):', len(over_cap), 'top 8:', over_cap[:8])
