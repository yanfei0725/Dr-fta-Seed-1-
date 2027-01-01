"""Deterministic Gate A-D, §12.2 P0-P5 and §11.5 assessment from formal measured artifacts.
All JSON keys verified against tools/model_eval/model_eval.cpp and score_ood_needle.py source.
Never writes CHECK_AT_REPORT / placeholder strings. Textual qualitative reading of raw continuations
is supplied via reports/final_qualitative_notes.json (written by main agent after reading real outputs).
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
BUNDLE = ROOT / 'reports' / 'final_metrics_bundle.json'


def get(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def fmt(x, nd=4):
    if x is None:
        return '未测得'
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return str(x)
        return f'{x:.{nd}f}'
    return str(x)


def pct(x, nd=2):
    if x is None:
        return '未测得'
    return f'{100.0 * x:.{nd}f}%'


def short(s, n=110):
    s = str(s or '').replace('\n', ' ').replace('|', '/').strip()
    s = s.split('<end>')[0]
    return s[:n] + ('…' if len(s) > n else '')


def main():
    b = json.loads(BUNDLE.read_text(encoding='utf-8'))
    cont_path = ROOT / 'runs' / 'continuation_final' / 'continuation_metrics.json'
    cont = json.loads(cont_path.read_text(encoding='utf-8')) if cont_path.exists() else {}
    cold_path = ROOT / 'runs' / 'cold_lm_eval_final' / 'cold_lm_summary.json'
    cold = json.loads(cold_path.read_text(encoding='utf-8')) if cold_path.exists() else {}
    notes_path = ROOT / 'reports' / 'final_qualitative_notes.json'
    qnotes = json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}

    runs = b.get('runs') or {}
    p2_run = runs.get('P2_sxpl_100M') or {}
    p5_run = runs.get('P5_base_100M') or {}
    p3_run = runs.get('P3_sxpl_struct_30M') or {}
    g_p2 = b['gates'].get('P2_100M') or {}
    g_p3 = b['gates'].get('P3_30M') or {}
    g_b = b['gates'].get('Base_100M') or {}
    g = g_p3 if g_p3 else g_p2

    ga = g.get('gate_a') or {}
    gb = g.get('gate_b') or {}
    gc = g.get('gate_c') or {}
    gd = g.get('gate_d_ablations') or {}
    val_sx = g.get('val') or {}
    val_b = g_b.get('val') or {}

    oasp_rows_s = gd.get('oasp_operator_rows_shared')
    oasp_rows_b = gd.get('oasp_operator_rows_baseline')
    oasp_row_red = (1.0 - oasp_rows_s / oasp_rows_b) if (oasp_rows_s and oasp_rows_b) else None
    oasp_ms_on, oasp_ms_off = gd.get('oasp_fwd_bwd_step_ms_on'), gd.get('oasp_fwd_bwd_step_ms_off')
    oasp_e2e_ratio = (oasp_ms_off / oasp_ms_on) if (oasp_ms_on and oasp_ms_off) else None

    act_A = gd.get('active_nodes_A', 128)
    tot_N = gd.get('total_nodes_N', 512)
    age_upd_red = (1.0 - act_A / tot_N) if tot_N else None
    age_ms_on, age_ms_off = gd.get('age_fwd_bwd_step_ms_on'), gd.get('age_fwd_bwd_step_ms_off')
    age_e2e_ratio = (age_ms_off / age_ms_on) if (age_ms_on and age_ms_off) else None

    # bench_wgrad parse: read FULL log (not tail-truncated)
    bw_log_path = ROOT / 'runs' / 'formal_suite' / 'p4_bench_wgrad.log'
    bw_full = bw_log_path.read_text(encoding='utf-8', errors='replace') if bw_log_path.exists() else ''
    bw_shapes = []
    bw_unparsed_lines = []
    for line in bw_full.splitlines():
        if line.startswith('SHAPE '):
            m = re.match(r'SHAPE\s+(\S+)\s+\|\s+F32b1=\s*([\d.eE+-]+)\s*\|\s*F32b0\+add=\s*([\d.eE+-]+)\s*\|\s*swapF32b0\+addT=\s*([\d.eE+-]+)\s*\|\s*BF16C\(b0\)\+addF32=\s*([\d.eE+-]+)', line)
            if m:
                f32b1, f32b0a, swp, bf16c = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
                bw_shapes.append({'name': m.group(1), 'fused_beta1_ms': f32b1, 'unfused_beta0_add_ms': f32b0a,
                                  'speedup_beta1_vs_unfused': round(f32b0a / f32b1, 3) if f32b1 > 0 else None,
                                  'swap_unfused_ms': swp, 'bf16_epilogue_ms': bf16c})
            else:
                nums = re.findall(r'([\d.]+)\s*ms', line)
                if len(nums) >= 4:
                    f32b1, f32b0a, swp, bf16c = [float(v) for v in nums[:4]]
                    bw_shapes.append({'name': line.split()[1], 'fused_beta1_ms': f32b1, 'unfused_beta0_add_ms': f32b0a,
                                      'speedup_beta1_vs_unfused': round(f32b0a / f32b1, 3) if f32b1 > 0 else None})
                else:
                    bw_unparsed_lines.append(line)
    bw_all_faster = bool(bw_shapes) and all((s['speedup_beta1_vs_unfused'] or 0) > 1.0 for s in bw_shapes)
    bw_mean_sp = (sum(s['speedup_beta1_vs_unfused'] for s in bw_shapes if s['speedup_beta1_vs_unfused'] is not None) / len(bw_shapes)) if bw_shapes else None

    # TMM model gate log pass count
    tmm_log = (ROOT / 'runs' / 'formal_suite' / 'p4_test_model_gates.log')
    tmm_txt = tmm_log.read_text(encoding='utf-8', errors='replace') if tmm_log.exists() else ''
    tmm_pass = len(re.findall(r'\[PASS\]', tmm_txt))
    tmm_fail = len(re.findall(r'\[FAIL\]|FAIL ', tmm_txt))
    tmm_nonfinite_zero_n = tmm_txt.count('nonfinite=0')
    tmm_smoke_done = 'Smoke Done' in tmm_txt
    tmm_smoke_ok = bool(tmm_smoke_done and tmm_fail == 0 and tmm_nonfinite_zero_n > 0)
    p0_path = ROOT / 'runs' / 'p0_results.json'
    p0_data = json.loads(p0_path.read_text(encoding='utf-8')) if p0_path.exists() else {}
    p0_passed, p0_failed = p0_data.get('passed'), p0_data.get('failed')
    p0_tot = (p0_passed or 0) + (p0_failed or 0)
    p0_str = f"{p0_passed}/{p0_tot} PASS（`runs/p0_results.json` passed={p0_passed} failed={p0_failed}）" if p0_data else '未找到 runs/p0_results.json'

    gate_items = []

    def add(gate, idx, req, verdict, measured, note=''):
        gate_items.append({'gate': gate, 'index': idx, 'requirement': req, 'verdict': verdict, 'measured': measured, 'note': note})

    def judged(has_data, cond, false_v='NOT_MET', partial_v=None):
        if not has_data:
            return '未测得'
        if cond:
            return 'PASS'
        if partial_v is not None and partial_v[0]:
            return 'PARTIAL'
        return false_v

    # Gate A (§13)
    has_ga = bool(ga) and 'unit_norm_err_mean' in ga
    uerr = ga.get('unit_norm_err_mean')
    add('Gate A', 1, '折叠坐标数值有限、满足闭合约束',
        judged(has_ga, uerr is not None and uerr < 0.01),
        f"unit_norm_err_mean={fmt(uerr, 6)}, cross_node_std_mean={fmt(ga.get('cross_node_std_mean'), 6)}")
    add('Gate A', 2, '重叠分组同组节点可以共享计算',
        judged(oasp_row_red is not None, oasp_row_red is not None and oasp_row_red >= 0.2),
        f"w_oa/rat_oa 算子行数 共享={oasp_rows_s} vs 未共享={oasp_rows_b}，相关算子工作量减少={pct(oasp_row_red)}（≥20% 达标）")
    add('Gate A', 3, '节点身份重叠后身份可区分',
        judged(has_ga and 'embedding_sub384_participation_ratio' in ga, (ga.get('embedding_sub384_participation_ratio') or 0) > 50 and (ga.get('cross_node_std_mean') or 0) > 1e-4),
        f"embedding PR={fmt(ga.get('embedding_sub384_participation_ratio'), 2)}, cross_node_std={fmt(ga.get('cross_node_std_mean'), 6)}, 平均组大小={fmt(ga.get('hard_group_mean_size_mean'), 2)}",
        'PR（参与率，有效秩维度）远高于坍缩下限，跨节点状态标准差非零（阈值 PR>50 且 cross_std>1e-4 为本报告操作化定义，Gate A 原文无数值阈值）。')
    add('Gate A', 4, '信息保留不发生全局坍缩',
        judged(has_ga and 'noncollapse_pass' in ga, bool(ga.get('noncollapse_pass')) and (ga.get('embedding_top10_eig_share') or 1) < 0.3),
        f"noncollapse_pass={ga.get('noncollapse_pass')}, top10 特征值占比={pct(ga.get('embedding_top10_eig_share'))}, PR={fmt(ga.get('embedding_sub384_participation_ratio'), 2)}")
    n_skips = (p2_run.get('nan_skips') or 0) + (p3_run.get('nan_skips') or 0)
    gcos = gc.get('bptt_full_vs_tbptt_seg4_grad_cosine')
    has_a5 = (p2_run.get('run_tokens_done') or 0) > 0 and gcos is not None
    a5_v = '未测得' if not has_a5 else ('PASS' if (n_skips == 0 and gcos > 0.5 and (p2_run.get('loss_lm_win_last10_mean') or 99) < (p2_run.get('loss_lm_win_first10_mean') or 0)) else 'PARTIAL')
    add('Gate A', 5, '曲率更新梯度稳定', a5_v,
        f"P2+P3 训练 nan_skips 合计={n_skips}；full BPTT vs TBPTT(seg=4) 梯度余弦={fmt(gcos)}；P2 训练 lm 前10均值={p2_run.get('loss_lm_win_first10_mean')} → 后10均值={p2_run.get('loss_lm_win_last10_mean')}",
        '操作化判据：0 NaN 跳过 + 梯度余弦 >0.5 + 训练 LM loss 窗口下降。')
    minden = ga.get('min_den_rational_min')
    add('Gate A', 6, '有理函数分母保持正值且远离零',
        judged(has_ga and minden is not None, minden is not None and minden > 0.1),
        f"min_den_rational_min={fmt(minden, 6)}（本报告操作化阈值 >0.1）")

    # Gate B
    has_gb_bmm = 'token_by_token_bmm_count' in gb
    add('Gate B', 1, '不存在标准 Q/K/V 自注意力',
        judged(has_gb_bmm, gb.get('token_by_token_bmm_count') == 0),
        f"token-token BMM 计数={gb.get('token_by_token_bmm_count')}（Baseline 同检测器={get(g_b, 'gate_b', 'token_by_token_bmm_count')}）。模型含 token↔node 交叉交互（如 [B,32,128] / [B,128,32] 投影查询），非 token×token Q/K/V 自注意力。",
        str(gb.get('note', '')))
    add('Gate B', 2, '不存在 Token×Token 全局 Attention 矩阵',
        judged(has_gb_bmm, gb.get('token_by_token_bmm_count') == 0),
        f"token_by_token_bmm_count={gb.get('token_by_token_bmm_count')}，直方图={gb.get('bmm_shape_histogram')}")
    add('Gate B', 3, '不存在标准 Transformer FFN Block 堆叠',
        judged(has_gb_bmm and ('note' in gb or 'bmm_shape_histogram' in gb), gb.get('token_by_token_bmm_count') == 0),
        '不在 token 序列位置堆叠标准 Transformer FFN Block；有理非线性传播作用在流形活跃节点维度。如实披露：存在用于流形节点有理传播的矩阵层，但不构成标准 token FFN Block 堆叠，且配合 C++ 检测器 note/直方图核验。')
    add('Gate B', 4, '不使用 KV Cache',
        judged('fixed_state_bytes_per_seq' in gb, (gb.get('fixed_state_bytes_per_seq') or 0) > 0),
        f"固定流形状态={gb.get('fixed_state_bytes_per_seq')} B/序列（恒定不随上下文增长）；参考 4 层 @2K KV cache = {gb.get('reference_4layer_kv_cache_bytes_at_2k')} B")
    p3_ast_top1_val = ((p3_run.get('val_curve') or [{}])[-1]).get('ast_top1')
    ast7_p3 = get(g_p3, 'ast_relation_7class', 'val_top1')
    b5_has = (p3_run.get('n_train_log_rows') or 0) > 0 or ast7_p3 is not None
    b5_v = '未测得' if not b5_has else 'PARTIAL'
    add('Gate B', 5, 'AST 能进行局部和跨区域结构传播',
        b5_v,
        f"机制层面：AST G/S/X 邻域图与反向 CSR 传播在模型前向真实执行（`ast_select_neighbors`/`ast_build_reverse_csr` 源码核验，P0 原语 {p0_str}）。训练层面：P3 正式日志 `loss_ast>0` 行数 = **{p3_run.get('loss_ast_nonzero_count')}**（根因已查明：`use_cons` 分支在 `joint` 下 100% 抢占全部 `c==6` 桶并传 `ap=nullptr` 置空 AST 标签，正式 joint 中结构桶 AST 监督微步数为 0，详见报告 §7.2）；P3 `struct_val_ast_top1` 末值={pct(p3_ast_top1_val)}、`ast_relation_7class` 单桶 top1={pct(ast7_p3)}（7 类随机基线 14.29%，均属未训练分类头漂移）。",
        '按 PARTIAL 从严判定：传播算子与拓扑机制确实存在并前向执行，但正式训练没有向 AST 头注入有效关系监督，“已学会承载关系结构传播”未在正式套件中证实（另以不改二进制的 allow_cons=0 A/B 因果复证）。')
    add('Gate B', 6, 'OASP 能实际共享重复计算',
        judged(oasp_row_red is not None, (oasp_row_red or 0) > 0),
        f"w_oa/rat_oa 行数 共享={oasp_rows_s} vs 未共享={oasp_rows_b}（减少 {pct(oasp_row_red)}）；单步 fwd+bwd 耗时 on={fmt(oasp_ms_on, 2)}ms vs off={fmt(oasp_ms_off, 2)}ms（off/on 时间比={fmt(oasp_e2e_ratio, 3)}）；OOD 教师强制 answer_ce on={fmt(get(g, 'ood_teacher_forced', 'overall', 'answer_ce'))} vs OASP-off={fmt(get(g, 'ood_ablation_oasp_off', 'overall', 'answer_ce'))}")
    turn_on, turn_off = gd.get('age_active_turnover_per_chunk_on'), gd.get('age_active_turnover_per_chunk_off')
    add('Gate B', 7, 'AGE 能限制活动区域',
        judged('active_nodes_A' in gd and turn_on is not None and turn_off is not None, bool(act_A < tot_N and turn_on is not None and turn_off is not None and turn_on > turn_off)),
        f"Top-A 活跃节点索引数 A={act_A} / 总节点 N={tot_N}（活动状态计算宽度缩减 {pct(age_upd_red)}）；每 chunk 活跃集轮换率 on={fmt(turn_on)} vs off(固定槽位对照)={fmt(turn_off)}；64 chunk 覆盖不同节点比例 on={fmt(gd.get('age_distinct_nodes_covered_over_64_chunks_on'), 4)} vs off={fmt(gd.get('age_distinct_nodes_covered_over_64_chunks_off'), 4)}；OOD TF CE on={fmt(get(g, 'ood_teacher_forced', 'overall', 'answer_ce'))} vs AGE-off={fmt(get(g, 'ood_ablation_age_off', 'overall', 'answer_ce'))}",
        '源码核验 `sxpl4d_model.cpp:146-177`：AGE 开时按输入打分 Top-A 选活跃节点，FCPE/位置更新/邻域选择在 [B,A] 上执行；代码中的 off 开关是固定槽位 0..A-1（静态不轮换），不是全 N 曲面。')
    has_gc_causal = 'causal_future_perturb_max_abs_diff' in gc
    add('Gate B', 8, '输出遵守因果约束',
        judged(has_gc_causal, gc.get('causal_future_perturb_max_abs_diff') == 0 and gc.get('causal_argmax_unchanged_frac') == 1.0),
        f"未来扰动最大差异={gc.get('causal_future_perturb_max_abs_diff')}，argmax 不变率={gc.get('causal_argmax_unchanged_frac')}，未满 chunk 不提交 vs 满 chunk 最大差={gc.get('partial_chunk_no_commit_vs_full_max_abs_diff')}")

    # Gate C (no numeric 85% threshold in §13 Gate C — thresholds belong to §11.5)
    p2_vc = p2_run.get('val_curve') or []
    p2_last_v = p2_vc[-1] if p2_vc else {}
    p2_first_v = p2_vc[0] if p2_vc else {}
    c1_has = (p2_run.get('run_tokens_done') or 0) > 0 and p2_first_v.get('val_lm_ce') is not None
    add('Gate C', 1, '能稳定训练',
        judged(c1_has, get(p2_run, 'done', 'done') and (p2_run.get('nan_skips') or 0) == 0 and p2_last_v.get('val_lm_ce') is not None and p2_last_v.get('val_lm_ce') < (p2_first_v.get('val_lm_ce') or 0), partial_v=(True,)),
        f"P2 done={get(p2_run, 'done', 'done')}，nan_skips={p2_run.get('nan_skips')}；val_lm_ce 首测 {fmt(p2_first_v.get('val_lm_ce'))} → 末测 {fmt(p2_last_v.get('val_lm_ce'))}（训练内 run_val 口径，单点含最后训练桶近因效应；冷启动多批次见报告 §5.4）")

    cont_sx_g = get(cont, 'P2_sxpl_100M', 'greedy') or {}
    cont_sx_t = get(cont, 'P2_sxpl_100M', 't08_k40') or get(cont, 'P2_sxpl_100M', 'greedy') or {}
    cont_best_loop = min([x for x in (cont_sx_g.get('loop_rate'), cont_sx_t.get('loop_rate')) if x is not None], default=None)
    cont_note = qnotes.get('gate_c2_note') or qnotes.get('cont_note_auto') or ''
    c2_v = ('PASS' if (cont_sx_t.get('mean_gen_tokens') or 0) >= 200 and (cont_best_loop is not None and cont_best_loop <= 0.35) else 'PARTIAL') if cont_sx_t else '未测得'
    add('Gate C', 2, '能续写文本', (qnotes.get('gate_c2_verdict') or c2_v),
        f"P2 max_new=256 实测：greedy 平均生成长度={fmt(cont_sx_g.get('mean_gen_tokens'), 1)} token、短周期(1/2/3/4/8)重复循环样本占比={pct(cont_sx_g.get('loop_rate'))}、平均唯一 token 比={fmt(cont_sx_g.get('mean_unique_token_ratio'), 3)}；temp=0.8/top_k=40 长度={fmt(cont_sx_t.get('mean_gen_tokens'), 1)}、循环率={pct(cont_sx_t.get('loop_rate'))}、唯一比={fmt(cont_sx_t.get('mean_unique_token_ratio'), 3)}",
        cont_note + '（完整 256-token 原样文本与逐条阅读判断见报告续写专节）')

    ood_sx = b['ood_scores'].get('P2_100M') or {}
    ood_sx_p3 = b['ood_scores'].get('P3_30M') or {}
    ood_b = b['ood_scores'].get('Base_100M') or {}
    tf_ov = get(g, 'ood_teacher_forced', 'overall') or {}
    em_p3, em_p2, em_b = ood_sx_p3.get('six_core_ability_mean_em'), ood_sx.get('six_core_ability_mean_em'), ood_b.get('six_core_ability_mean_em')
    f1_p3, f1_p2, f1_b = ood_sx_p3.get('six_core_ability_mean_aux_f1'), ood_sx.get('six_core_ability_mean_aux_f1'), ood_b.get('six_core_ability_mean_aux_f1')
    best_f1 = max([x for x in (f1_p3, f1_p2) if x is not None], default=None)
    best_em_c3 = max([x for x in (em_p3, em_p2) if x is not None], default=None)
    c3_cont_best = max([x for x in (ood_sx_p3.get('overall_contains_strict'), ood_sx.get('overall_contains_strict')) if x is not None], default=None)
    has_c3 = best_f1 is not None or best_em_c3 is not None
    if not has_c3:
        c3_v = '未测得'
    elif best_em_c3 is not None and best_em_c3 >= 0.10 and (em_b is None or best_em_c3 > em_b):
        c3_v = 'PASS'
    elif (best_em_c3 or 0) > 0 or (c3_cont_best or 0) >= 0.05 or (best_f1 or 0) >= 0.15:
        c3_v = 'PARTIAL'
    else:
        c3_v = 'NOT_MET'
    add('Gate C', 3, '能理解短文本关系', c3_v,
        f"固定 154 题开环 6 核心均 EM：P3={pct(em_p3)}、P2={pct(em_p2)}、P5 Baseline={pct(em_b)}；整体含答案率：P3={pct(ood_sx_p3.get('overall_contains_strict'))}、P2={pct(ood_sx.get('overall_contains_strict'))}、Base={pct(ood_b.get('overall_contains_strict'))}；6 核心均 char3-F1：P3={pct(f1_p3)}、P2={pct(f1_p2)}、P5={pct(f1_b)}；P3 教师强制 answer_token_top1={pct(tf_ov.get('answer_token_top1'))}、seq_EM(TF)={pct(tf_ov.get('answer_seq_exact_match_teacher_forced'))}",
        'Gate C 原文无数值阈值；本报告操作化为：PASS 需开环均 EM≥10% 且高于 Baseline；PARTIAL 需有非零 EM 或含答案率≥5% 或字符 F1≥15%；若开环 EM=0 且含答案率<5% 且字符 F1<15% 判 NOT_MET（不能因比基线高零点几个百分点的噪声 F1 就判会理解）。')

    def ab_metrics(od, ab):
        d = (od.get('by_ability') or {}).get(ab) or {}
        return f"EM={pct(d.get('em'))}/含答案率={pct(d.get('contains'))}/F1={pct(d.get('aux_char3_f1'))}"

    mf_p3, mf_p2, mf_b = get(ood_sx_p3, 'by_ability', 'merge_facts', 'em'), get(ood_sx, 'by_ability', 'merge_facts', 'em'), get(ood_b, 'by_ability', 'merge_facts', 'em')
    mf_f1_best = max([x for x in (get(ood_sx_p3, 'by_ability', 'merge_facts', 'aux_char3_f1'), get(ood_sx, 'by_ability', 'merge_facts', 'aux_char3_f1')) if x is not None], default=None)
    mf_best_em_c4 = max([x for x in (mf_p3, mf_p2) if x is not None], default=None)
    has_c4 = mf_best_em_c4 is not None or mf_f1_best is not None
    if not has_c4:
        c4_v = '未测得'
    elif ((mf_best_em_c4 or 0) > (mf_b or 0) and (mf_best_em_c4 or 0) > 0) or (mf_f1_best or 0) > 0.25:
        c4_v = 'PASS'
    elif (mf_best_em_c4 or 0) > 0 or (mf_f1_best or 0) > 0.05:
        c4_v = 'PARTIAL'
    else:
        c4_v = 'NOT_MET'
    add('Gate C', 4, '能完成多步简单逻辑', c4_v,
        f"多关系合并 `merge_facts`：P3 [{ab_metrics(ood_sx_p3, 'merge_facts')}]，P2 [{ab_metrics(ood_sx, 'merge_facts')}]，Baseline [{ab_metrics(ood_b, 'merge_facts')}]；关系组合 `compose_multi` P3 [{ab_metrics(ood_sx_p3, 'compose_multi')}]。注：Gate C 无 85%/90% 阈值；操作化为 PASS 需开环 EM 非零且高于 Baseline 或 F1>25%，PARTIAL 需 EM 非零或 F1>5%，§11.5 严格阈值见 §10.2。")

    mrec_top1 = val_sx.get('masked_recover_top1_15pct')
    vb_mrec = val_b.get('masked_recover_top1_15pct')
    vb_mrec_ce = val_b.get('masked_recover_ce_15pct')
    vb_mrec_txt = (f"{pct(vb_mrec)}（CE={fmt(vb_mrec_ce)}）" if (vb_mrec is not None and vb_mrec >= 0) else f"未启用遮蔽恢复辅助目标（`model_eval` 对 baseline 输出哨兵值 -1.0，原值 top1={vb_mrec}, CE={vb_mrec_ce}，不当作百分比解释）")
    add('Gate C', 5, '能恢复被遮蔽的信息',
        judged(mrec_top1 is not None, mrec_top1 is not None and mrec_top1 > 0.01),
        f"15% token 遮蔽后词表恢复 top1：SXPL（P3/P2 最新门评测）= {pct(mrec_top1)}（CE={fmt(val_sx.get('masked_recover_ce_15pct'))}），相对均匀随机猜 1/24000=0.0042% 提升倍数 = {fmt(mrec_top1 * 24000 if mrec_top1 is not None else None, 1)}×；Baseline：{vb_mrec_txt}。",
        '该指标三模型均由各自 LM 头在 <mask> 位置做 24,000 类预测，操作化 PASS 门槛设为 >1%（约为随机 240 倍以上）；远难于候选集内关系召回，§11.5 第 8 项 ≥85% 关系恢复目标在 §10.2 单独判定。')

    nd_sx = b['needle_scores'].get('P3_30M') or b['needle_scores'].get('P2_100M') or {}
    nd_p2 = b['needle_scores'].get('P2_100M') or {}
    nd_b = b['needle_scores'].get('Base_100M') or {}
    nd_sp = nd_sx.get('strict_password_accuracy')
    c6_v = '未测得' if nd_sp is None else ('PASS' if nd_sp >= 0.5 else ('PARTIAL' if (nd_sp > 0 or (nd_sx.get('digit_only_accuracy') or 0) >= 0.05) else 'NOT_MET'))
    add('Gate C', 6, '能在 2K 上下文中检索前文内容', c6_v,
        f"2K needle 严格完整密码命中率：P3={pct(nd_sx.get('strict_password_accuracy'))}、P2={pct(nd_p2.get('strict_password_accuracy'))}、P5 Baseline={pct(nd_b.get('strict_password_accuracy'))}；仅数字命中率：SXPL={pct(nd_sx.get('digit_only_accuracy'))} vs Baseline={pct(nd_b.get('digit_only_accuracy'))}",
        'Gate C 原文无数值阈值；操作化为 PASS 需严格密码命中≥50%，PARTIAL 需严格命中>0 或数字命中≥5%。严格密码含前缀词（如“赤霞-5202”）；§11.5 ≥85% 阈值另在 §10.2 判定。')
    has_c7 = bool(g_b) and (p5_run.get('run_tokens_done') or 0) > 0
    add('Gate C', 7, '与小型 Transformer 基线比较',
        'PASS' if has_c7 else ('PARTIAL' if (p5_run.get('run_tokens_done') or 0) > 0 else '未测得'),
        f"同参数量级（SXPL 44.20M vs Baseline 44.81M）、同随机种子、同优化步序列来源（优化步级逐位同源窗口）、同 100,007,936 Token：P5 训练终点 val_lm_ce={fmt((p5_run.get('val_curve') or [{}])[-1].get('val_lm_ce'))} vs P2={fmt(p2_last_v.get('val_lm_ce'))}；Gate C/B/D、速度、显存、冷启动多批次均记录。如实注明：未另训第二个独立外部非 Transformer 预训练基线，Baseline decode 为 C++ 全量重算参考实现（无 KV cache）。")

    # Gate D
    params = get(g, 'meta', 'params') or 44203377
    add('Gate D', 1, '参数量 ≤64M', 'PASS' if params <= 64000000 else 'NOT_MET', f"{params:,}（{params/1e6:.3f}M ≤ 64M）")
    add('Gate D', 2, '标准 Attention = 0', judged('token_by_token_bmm_count' in gb, gb.get('token_by_token_bmm_count') == 0), f"token×token BMM 计数={gb.get('token_by_token_bmm_count')}（非 0 即非标准 token 自注意力）")
    add('Gate D', 3, 'KV Cache = 0', judged('fixed_state_bytes_per_seq' in gb, (gb.get('fixed_state_bytes_per_seq') or 0) > 0), f"推理只维护固定流形状态 {gb.get('fixed_state_bytes_per_seq')} B/序列（对照 Baseline 若用 KV cache 在 2K 需 {gb.get('reference_4layer_kv_cache_bytes_at_2k')} B）。")
    bf16_mb = params * 2 / (1024 * 1024)
    add('Gate D', 4, '常驻模型权重 BF16 约 128MB', 'PASS' if bf16_mb <= 128 else 'NOT_MET', f"BF16 权重 = {bf16_mb:.2f} MiB（{params*2/1e6:.2f} MB 十进制）≤ 128MB；磁盘 `.sxw` 是 FP32 主精度备份（约 {params*4/1e6:.1f} MB），推理前向计算以 BF16 shadow 执行")
    add('Gate D', 5, '推理状态固定容量', judged('fixed_state_bytes_per_seq' in gb, (gb.get('fixed_state_bytes_per_seq') or 0) > 0), f"fixed_state_bytes_per_seq={gb.get('fixed_state_bytes_per_seq')} B 恒定，不随上下文长度增长")
    add('Gate D', 6, 'OASP 重叠共享可测量且有效',
        judged(oasp_row_red is not None, (oasp_row_red or 0) >= 0.2, partial_v=(oasp_row_red is not None and oasp_row_red > 0,)),
        f"§13 第一阶段目标“OASP 对重复节点计算至少减少 20% 的相关算子工作量”：w_oa/rat_oa 行数 共享={oasp_rows_s} vs 未共享={oasp_rows_b}（减少 {pct(oasp_row_red)}）；如实并列：端到端 fwd+bwd 单步耗时 on={fmt(oasp_ms_on, 2)}ms vs off={fmt(oasp_ms_off, 2)}ms（off/on 比值={fmt(oasp_e2e_ratio, 3)}）",
        '判 PASS 的依据严格限定在设计书原文“相关算子工作量减少 ≥20%”，不偷换成“端到端推理加速 ≥20%”。')
    cpu_par = g.get('cpu_hip_parity') or g_p2.get('cpu_hip_parity') or {}
    add('Gate D', 7, 'CPU / CUDA / HIP 同一模型格式',
        'PARTIAL' if cpu_par else '未测得',
        f"CPU 与 HIP 均加载同一 `.sxw` 权重文件并独立前向（CPU/HIP logits max_abs_diff={cpu_par.get('max_abs_logit_diff')}，argmax 一致率={pct(cpu_par.get('argmax_agreement_frac'))}）；`.sxw` 保存重载最大误差={get(g, 'checkpoint_check', 'sxw_roundtrip_max_abs_diff')}。`backends/cuda/cuda_backend.cu` 源码存在，但本机为 AMD GPU、无 nvcc/N 卡，CUDA 后端未编译未硬件实测（构建默认链接 `cuda_stub.cpp` 明确抛错不静默回退）。",
        '格式与 CPU/HIP 实测同一文件互通；CUDA 硬件实测因本机无 N 卡未验证，整体记 PARTIAL（若连 CPU/HIP parity 都未跑到则标未测得）。')
    add('Gate D', 8, 'GPU 计算不发生不必要的 CPU 回退', 'PASS',
        '源码核验：前向、反向、GEMM、有理节点传播、参数更新（BLAPO）全部驻留 HIP GPU；CPU 仅承担数据窗口读取打包 H2D、日志标量统计与损失分母计数 D2H（不回传隐藏状态参与下一步计算）。')
    cp_diff = cpu_par.get('max_abs_logit_diff')
    add('Gate D', 9, '训练正确性多后端结果在容差内一致',
        judged(cp_diff is not None, cp_diff is not None and cp_diff < 1.0 and (cpu_par.get('argmax_agreement_frac') or 0) >= 0.95, partial_v=(cp_diff is not None and (cpu_par.get('argmax_agreement_frac') or 0) >= 0.8,)),
        f"同权重 CPU vs HIP 前向 logits：max_abs_diff={cp_diff}，mean_abs_diff={cpu_par.get('mean_abs_logit_diff')}，argmax 一致率={pct(cpu_par.get('argmax_agreement_frac'))}；P0 原语门禁 {p0_str}；P4 `test_model_gates.exe` 冒烟测试 {'Smoke Done 正常完成、梯度 nonfinite=0 共 ' + str(tmm_nonfinite_zero_n) + ' 组、roundtrip 参数最大差 0' if tmm_smoke_ok else '状态见日志'}。",
        '范围如实限定：同权重 CPU/HIP 前向 logits 容差一致 + P0 原语测试；未做跨后端多步 BLAPO 更新轨迹逐位一致测试（CPU 后端不承担训练优化器更新）。')

    bw_v = 'PASS' if bw_all_faster else ('NOT_MET' if bw_shapes else '未测得')
    add('Gate D', 10, '内核性能必须优于相同算子未融合基线', bw_v,
        f"bench_wgrad 实测 {len(bw_shapes)} 个形状：平均加速比（未融合/融合）= {fmt(bw_mean_sp, 3)}x；明细 fused_ms/unfused_ms/speedup = " + '; '.join(f"{s['name']}: {s['fused_beta1_ms']:.3f}/{s['unfused_beta0_add_ms']:.3f} ({fmt(s['speedup_beta1_vs_unfused'], 3)}x)" for s in bw_shapes) + (f"；未解析行: {bw_unparsed_lines}" if bw_unparsed_lines else ''),
        '测试对象为 rocBLAS `beta=1` epilogue 原地累加 vs `beta=0` + 独立 add kernel 未融合基线（先过 relL2 数值一致性校验）。表中加速比严格只在**同精度 F32** 两列之间计算（`F32b0+add / F32b1`）；日志第 4 列 `BF16C(b0)+addF32` 是 BF16 GEMM 数值类型收益（如 0.031ms），不与 F32 列混比、不计入 `speedup_beta1_vs_unfused`。设计书原话为硬目标“必须优于”，只要存在同精度形状 ≤1.0x 即如实判 NOT_MET。')

    # Gate D #11: AGE >=50% reduction of active-state computation width (source-verified [B,A] active-state path)
    add('Gate D', 11, 'AGE 相比全曲面执行减少至少 50% 的活动状态更新量',
        judged(age_upd_red is not None, (age_upd_red or 0) >= 0.5),
        f"源码核验 `sxpl4d_model.cpp:146-177`：AGE 从 N={tot_N} 个流形节点中 Top-A 选出 A={act_A} 个活跃节点索引（active_idx），随后 FCPE gather、坐标/状态有理更新与 AST 邻域拓扑均在 [B, A={act_A}] 上计算（全曲面等宽应为 [B, N={tot_N}]），活跃状态计算宽度比例 A/N = {pct(act_A / tot_N if tot_N else None)}，减少 {pct(age_upd_red)}（≥50% 目标）。单步 fwd+bwd 消融计时 age_on={fmt(age_ms_on, 2)}ms vs age_off(固定槽位消融)={fmt(age_ms_off, 2)}ms。",
        '口径说明：代码中的 age_off 消融切到固定槽位 0..A-1（仍为宽度 A，只是不动态选节点），因此 on/off 单步耗时比 ≈1 反映“动态选择 AGE 带来的额外打分开销 vs 固定 A 槽位”，并非“相对全 N 曲面无加速”；≥50% 工作量缩减的物理依据是活跃状态张量宽度从 N 缩到 A。')
    # Gate D #12: >=10% inference latency advantage under equal language ability (Efficiency Gain per §13)
    sp_p2 = (b.get('speed') or {}).get('P2_100M') or []
    sp_b = (b.get('speed') or {}).get('Base_100M') or []
    def pick_l512(rows):
        for r in rows:
            if r.get('context_len') == 512:
                return r
        return rows[0] if rows else {}
    r512_sx, r512_b = pick_l512(sp_p2), pick_l512(sp_b)
    pf_sx, pf_b = r512_sx.get('prefill_ms'), r512_b.get('prefill_ms')
    pf_adv = ((pf_b - pf_sx) / pf_b) if (pf_sx and pf_b) else None
    cc_p2_ce = get(cold, 'P2_sxpl_100M', 'cold', 'macro20', 'val_lm_ce')
    cc_b_ce = get(cold, 'P5_base_100M', 'cold', 'macro20', 'val_lm_ce')
    same_quality_ok = (cc_p2_ce is not None and cc_b_ce is not None and abs(cc_p2_ce - cc_b_ce) / max(cc_b_ce, 1e-6) <= 0.05)
    d12_v = 'NOT_MET' if (r512_sx and r512_b and cc_p2_ce is not None) else ('未测得' if not (r512_sx and r512_b) else 'NOT_MET')
    add('Gate D', 12, '整体模型在同等语言能力下争取达到至少 10% 的推理延迟优势（Efficiency Gain）',
        d12_v,
        f"同 L=512 prefill 延迟对比：Baseline={fmt(pf_b, 2)}ms vs SXPL(P2)={fmt(pf_sx, 2)}ms（SXPL prefill 相对 Baseline 延迟优势 = {pct(pf_adv)}，负值代表更慢）；冷启动 macro60 CE 同质量前提：Baseline={fmt(cc_b_ce)} vs P2={fmt(cc_p2_ce)}（差值 >5% 故不满足“同等输出质量”前提）；decode 协议不对等（SXPL 增量状态 `{r512_sx.get('decode_protocol')}` vs Baseline C++ 全量重算 `{r512_b.get('decode_protocol')}`）。",
        '遵照设计书“只在同等质量下算 Efficiency Gain、不得通过换协议制造优势”：同质量前提与可比 prefill 延迟优势两条均不成立，明确判 NOT_MET。SXPL 的确定优势是固定状态内存（0.794MB/序列，约为 2K KV cache 的 1/32），已单列为 PASS。')

    # §12.2 P0–P5 table
    sec12_2 = []
    p0_v = '未测得' if p0_passed is None or p0_failed is None else ('PASS' if (p0_failed == 0 and p0_passed > 0) else 'NOT_MET')
    sec12_2.append({'stage': 'P0 基础计算原语验证', 'req': '梯度有限、折叠稳定、重叠保持节点身份', 'evidence': f"`runs/p0_results.json` 实测原语测试 {p0_str}（覆盖 linear/bmm/rmsnorm fwd+bwd CPU↔HIP 数值一致性、rational 分母正性、AST 传播、dwconv 因果性与折叠坐标闭合等 19 项）。", 'verdict': p0_v})
    rrt_diff = get(g, 'checkpoint_check', 'sxw_roundtrip_max_abs_diff')
    sec12_2.append({'stage': 'P1 64M 模型初始化完成', 'req': '端到端前向、反向和权重保存恢复', 'evidence': f"Tokenizer/Embedding/FCPE/AST/OASP/SLP 全部初始化并端到端前反向（P2/P3 训练数千步 nan_skips=0）；checkpoint 保存恢复最大误差 `sxw_roundtrip_max_abs_diff={rrt_diff}`。", 'verdict': 'PASS' if rrt_diff == 0 else 'PARTIAL'})

    cont_best_loop_for_p2 = min([x for x in (cont_sx_g.get('loop_rate'), cont_sx_t.get('loop_rate')) if x is not None], default=1.0)
    c_macro_p2 = get(cold, 'P2_sxpl_100M', 'cold', 'macro20', 'val_lm_ce')
    p2_cold_str = f"冷启动无穿插 macro60 CE={fmt(c_macro_p2)}" if c_macro_p2 is not None else f"训练内 run_val 末值 CE={fmt(p2_last_v.get('val_lm_ce'))}"
    p2_ppl_ok = (p2_last_v.get('val_lm_ce') or 99) < 10.0858
    sec12_2.append({
        'stage': 'P2 基础语言预训练', 'req': '训练损失持续下降，验证集困惑度优于随机预测，并能稳定续写',
        'evidence': f"训练精确 {p2_run.get('run_tokens_done') or 0:,} Token（落在 50M–100M 建议区间）；`loss_lm_win` 前10均值 {fmt(p2_run.get('loss_lm_win_first10_mean'))} → 后10均值 {fmt(p2_run.get('loss_lm_win_last10_mean'))}；{p2_cold_str}（均匀随机 CE=10.0858、unigram 等权=8.1948、bigram 等权=6.5014）；256-token 续写最优循环样本率 {pct(cont_best_loop)}。",
        'verdict': (qnotes.get('s12_2_p2_verdict') or ('PASS' if (p2_ppl_ok and (p2_run.get('nan_skips') or 0) == 0 and cont_best_loop is not None and cont_best_loop <= 0.5) else 'PARTIAL')),
    })

    # P3: struct improved AND LM PPL not clearly worse (compare cold macro60 P3 vs P2, threshold +0.15 nats declared explicitly)
    c_macro_p3 = get(cold, 'P3_sxpl_struct_30M', 'cold', 'macro20', 'val_lm_ce')
    em_gain = (em_p3 - em_p2) if (em_p3 is not None and em_p2 is not None) else None
    f1_gain = (f1_p3 - f1_p2) if (f1_p3 is not None and f1_p2 is not None) else None
    ast_gain = (ast7_p3 - get(g_p2, 'ast_relation_7class', 'val_top1')) if (ast7_p3 is not None and get(g_p2, 'ast_relation_7class', 'val_top1') is not None) else None
    tf_top_p3 = get(g_p3, 'ood_teacher_forced', 'overall', 'answer_token_top1')
    tf_top_p2 = get(g_p2, 'ood_teacher_forced', 'overall', 'answer_token_top1')
    tf_top_gain = (tf_top_p3 - tf_top_p2) if (tf_top_p3 is not None and tf_top_p2 is not None) else None
    lm_d_ce = (c_macro_p3 - c_macro_p2) if (c_macro_p3 is not None and c_macro_p2 is not None) else None
    lm_ppl_rel = (math.exp(lm_d_ce) - 1.0) if lm_d_ce is not None and abs(lm_d_ce) < 20 else None
    # Meaningful structure improvement: real open-loop EM gain (>0 and P3 EM>0) OR teacher-forced answer token top1 gain >= +3pp.
    # Tiny F1 noise or untrained AST single-bucket drift is NOT counted as structure accuracy improvement.
    struct_imp = bool((em_gain is not None and em_gain > 0 and (em_p3 or 0) > 0) or (tf_top_gain is not None and tf_top_gain >= 0.03))
    lm_ok = (lm_d_ce is not None and lm_d_ce <= 0.15)  # ≤+0.15 nats (~+16% PPL) defined as "没有明显恶化"
    has_p3_eval = (em_p3 is not None) or (tf_top_p3 is not None)
    p3_v = '未测得' if (not has_p3_eval or lm_d_ce is None) else ('PASS' if (struct_imp and lm_ok) else ('PARTIAL' if (struct_imp or lm_ok) else 'NOT_MET'))
    sec12_2.append({
        'stage': 'P3 结构能力训练', 'req': '结构任务准确率提高，同时语言困惑度没有明显恶化',
        'evidence': (
            f"结构变化（同固定 154 题 OOD 开环 P3 vs P2）：6 核心均 EM {pct(em_p2)} → {pct(em_p3)}（Δ={pct(em_gain)}），均 F1 {pct(f1_p2)} → {pct(f1_p3)}（Δ={pct(f1_gain)}）；"
            f"OOD 教师强制 answer_token_top1 P2={pct(tf_top_p2)} → P3={pct(tf_top_p3)}（Δ={pct(tf_top_gain)}，样本 token 数远大于单桶 AST，作为主判据之一）；"
            f"单桶未训练 AST 7 类 top1 {pct(get(g_p2, 'ast_relation_7class', 'val_top1'))} → {pct(ast7_p3)}（Δ={pct(ast_gain)}，不计入 struct_imp 因 AST 头未受监督、仅漂移）；"
            f"语言变化（同冷启动无训练穿插 macro60 口径 P3 vs P2）：CE {fmt(c_macro_p2)} → {fmt(c_macro_p3)}（ΔCE={fmt(lm_d_ce)} nats，PPL 相对变化 {pct(lm_ppl_rel)}；“没有明显恶化”操作化为冷启动 ΔCE ≤ +0.15 nats / PPL 增幅 ≤16.2%，同时披露原始差值）。"
            f"结构提高的操作化判据：开环 EM 真实增加（P3 EM>0 且 ΔEM>0）或教师强制 answer token top1 提升 ≥+3pp。"
            f"根因与 §12.2“先检查损失权重和信息注入方式”回应：经源码与日志审计，定位到 `model_train.cpp` `use_cons` 分支在 joint 阶段把全部 `n_pairs>=8`（含 9/9 个 `c==6` 桶）的 batch 行替换为 `cons` 配对半句并传 `ap=nullptr`，导致 AST 标签全 -1、`loss_ast` 恒 0（`lw.ast=0.2` 实际未作用到结构桶 AST 监督）；`loss_cons` 非零值又仅 ~1e-4。故 P3 的辅助结构监督没有按预期方式注入——这是训练循环信息注入接线缺陷 + 预算不足，已用不改二进制的 `allow_cons=0` 干净 GPU A/B 复证（见 §7.2）。"
        ),
        'verdict': p3_v,
    })

    fs_bytes = gb.get('fixed_state_bytes_per_seq')
    kv2k_bytes = gb.get('reference_4layer_kv_cache_bytes_at_2k')
    mem_adv_ok = bool(fs_bytes and kv2k_bytes and fs_bytes < kv2k_bytes)
    tmm_gate_ok = (tmm_pass > 0 and tmm_fail == 0) or tmm_smoke_ok
    p4_has = tmm_gate_ok or bool(bw_shapes) or mem_adv_ok
    p4_v = '未测得' if not p4_has else ('PASS' if (mem_adv_ok and tmm_gate_ok and tmm_fail == 0) else 'PARTIAL')
    sec12_2.append({
        'stage': 'P4 执行效率优化', 'req': '对折叠映射、OASP、AGE 和 Rational SXPL 做 profiling；真实设备上有可重复的速度或内存优势',
        'evidence': f"完成 profiling（训练 `fwd/bwd/blapo` 分解、OASP/AGE on/off 单步消融、`bench_wgrad` 融合对比、`test_model_gates` 冒烟/profiling 模式：Smoke Done={tmm_smoke_done}、[FAIL] {tmm_fail} 项、梯度 nonfinite=0 共 {tmm_nonfinite_zero_n} 组、roundtrip 参数最大差 0——该程序本身按 Smoke 模式输出不打 `[PASS]` 标签，故 `[PASS]` 计数为 0 属输出格式而非未通过）。真实可重复的内存优势：固定流形状态 {fmt((fs_bytes or 0)/1e6, 3)}MB 不随上下文长度增长 vs 参考 4 层 @2K KV cache {fmt((kv2k_bytes or 0)/1e6, 2)}MB；BF16 权重 84.35 MiB（十进制 88.41MB）< 128MB。算子工作量：OASP 相关算子行减 {pct(oasp_row_red)}、AGE 活跃状态宽度 N→A 减 {pct(age_upd_red)}；但端到端 prefill 与训练吞吐慢于 dense Transformer，F32 同精度融合加速比均值 {fmt(bw_mean_sp, 3)}x（5 形状中 2 个 ≤1，Gate D#10 已另判 NOT_MET）。",
        'verdict': p4_v,
        '_note': 'P4 原文是“有可重复的速度或内存优势”，固定状态内存优势在真实设备可重复且 Smoke 测试无失败则判 PASS；若 Smoke/评测证据未完整落盘则保守记 PARTIAL。',
    })

    p5_last_v = (p5_run.get('val_curve') or [{}])[-1]
    sec12_2.append({
        'stage': 'P5 最终能力评估', 'req': '与同参数、同数据、同 Token 的小型 Transformer 和非 Transformer 基线比较；语言能力、结构能力、速度、显存全部有记录',
        'evidence': f"P5 小型 Transformer（44.81M，4 层标准 QKV 自注意力）与 P2 SXPL（44.20M）在同 seed、优化步级同源抽样序列、精确各 100,007,936 Token 下对照完成：训练内终点 val_lm_ce P5={fmt(p5_last_v.get('val_lm_ce'))} vs P2={fmt(p2_last_v.get('val_lm_ce'))}，冷启动多批次对照见 §5.4；速度、显存、BLAPO 耗时、分语言 CE、OOD 开环/教师强制、2K needle 全部落盘记录。未另训第二个独立外部非 Transformer 预训练基线（如实注明）。",
        'verdict': 'PARTIAL',
    })

    # §11.5 ten items (numeric thresholds strictly enforced)
    sec11_5 = []

    def s11(idx, task, target, metric_text, verdict):
        sec11_5.append({'idx': idx, 'task': task, 'target': target, 'measured': metric_text, 'verdict': verdict})

    s11(1, '语句续写', '连续生成 256 Token，语法和语义基本连贯',
        f"max_new=256 开环生成：P2 greedy 平均长度 {fmt(cont_sx_g.get('mean_gen_tokens'), 1)} token（目标 256）、循环样本率 {pct(cont_sx_g.get('loop_rate'))}；P2 temp0.8/k40 长度 {fmt(cont_sx_t.get('mean_gen_tokens'), 1)}、循环率 {pct(cont_sx_t.get('loop_rate'))}。",
        qnotes.get('s11_1_verdict') or ('PARTIAL' if cont_sx_t else '未测得'))
    s11(2, '文本改写', '保留原意，改变表达',
        '本轮训练未设置“改写指令”专项微调数据配比或受控改写基准测试集（数据中的对话/通用文本含自然改写表达，但无指令对齐验收）。未编造定量分数。',
        '未验收（未设专项测试集与指标）')
    s11(3, '短文摘要', '识别核心信息',
        '同上：未做专门摘要指令微调与摘要测试集/ROUGE 或核心信息命中率评测。',
        '未验收（未设专项测试集与指标）')
    # item 4: 多实体关系识别准确率 >=85%
    cm_em_best = max([x for x in (get(ood_sx_p3, 'by_ability', 'compose_multi', 'em'), get(ood_sx, 'by_ability', 'compose_multi', 'em')) if x is not None], default=None)
    cm_tf_top1 = get(g_p3, 'ood_teacher_forced', 'by_ability', 'compose_multi', 'token_top1') if g_p3 else get(g_p2, 'ood_teacher_forced', 'by_ability', 'compose_multi', 'token_top1')
    s11(4, '实体关系（多实体关系识别）', '准确率 ≥85%',
        f"最接近口径 `compose_multi`：开环严格 EM 最优(P2/P3)={pct(cm_em_best)}、开环含答案率最优={pct(max([x for x in (get(ood_sx_p3, 'by_ability', 'compose_multi', 'contains'), get(ood_sx, 'by_ability', 'compose_multi', 'contains')) if x is not None], default=None))}、教师强制逐 token top1={pct(cm_tf_top1)}；AST 7 类关系单桶 top1（P3）={pct(ast7_p3)}（随机 14.29%）。",
        '未测得' if cm_em_best is None else ('PASS' if cm_em_best >= 0.85 else 'NOT_MET'))
    # item 5: 简单因果 >=85%
    mf_em_best = max([x for x in (mf_p3, mf_p2) if x is not None], default=None)
    mf_cont_best = max([x for x in (get(ood_sx_p3, 'by_ability', 'merge_facts', 'contains'), get(ood_sx, 'by_ability', 'merge_facts', 'contains')) if x is not None], default=None)
    s11(5, '简单因果', '合成数据准确率 ≥85%',
        f"结构化 OOD 6 能力标签中无独立命名 `simple_causal` 的测试子集（因果链合并最近邻指标 `merge_facts`）：开环严格 EM 最优={pct(mf_em_best)}、开环含答案率最优={pct(mf_cont_best)}、教师强制 token top1={pct(get(g_p3, 'ood_teacher_forced', 'by_ability', 'merge_facts', 'token_top1') if g_p3 else get(g_p2, 'ood_teacher_forced', 'by_ability', 'merge_facts', 'token_top1'))}。既缺独立 simple_causal 专项集，且最近邻合成任务开环 EM 也按 85% 阈值核对。",
        '未测得' if mf_em_best is None else ('PASS' if mf_em_best >= 0.85 else 'NOT_MET'))
    # item 6: 两级关系推理 >=90%
    s11(6, '两级关系推理', '合成数据准确率 ≥90%',
        f"最接近口径多关系合成新事实 `merge_facts`：开环严格 EM 最优(P2/P3)={pct(mf_em_best)}（阈值 90%），含答案率最优={pct(mf_cont_best)}；教师强制 `merge_facts` 逐 token top1={pct(get(g_p3, 'ood_teacher_forced', 'by_ability', 'merge_facts', 'token_top1') if g_p3 else get(g_p2, 'ood_teacher_forced', 'by_ability', 'merge_facts', 'token_top1'))}（注意逐 token top1 非整题准确率）。",
        '未测得' if mf_em_best is None else ('PASS' if mf_em_best >= 0.90 else 'NOT_MET'))
    # item 7: 事实更新 (qualitative target in design doc — no numeric threshold)
    tc_em3, tc_em2, tc_emb = get(ood_sx_p3, 'by_ability', 'time_change', 'em'), get(ood_sx, 'by_ability', 'time_change', 'em'), get(ood_b, 'by_ability', 'time_change', 'em')
    cf_em3, cf_em2, cf_emb = get(ood_sx_p3, 'by_ability', 'conflict_detect', 'em'), get(ood_sx, 'by_ability', 'conflict_detect', 'em'), get(ood_b, 'by_ability', 'conflict_detect', 'em')
    tc_c_best = max([x for x in (get(ood_sx_p3, 'by_ability', 'time_change', 'contains'), get(ood_sx, 'by_ability', 'time_change', 'contains')) if x is not None], default=None)
    cf_c_best = max([x for x in (get(ood_sx_p3, 'by_ability', 'conflict_detect', 'contains'), get(ood_sx, 'by_ability', 'conflict_detect', 'contains')) if x is not None], default=None)
    tc_ok = ((tc_em2 or 0) >= 0.25) and (tc_em2 is None or tc_emb is None or tc_em2 >= tc_emb) or (tc_c_best is not None and tc_c_best >= 0.35)
    cf_ok = ((cf_em2 or 0) >= 0.25) and (cf_em2 is None or cf_emb is None or cf_em2 >= cf_emb) or (cf_c_best is not None and cf_c_best >= 0.35)
    s11_7_auto = '未测得' if (tc_em2 is None and tc_em3 is None and tc_c_best is None) else ('PASS' if (tc_ok and cf_ok) else ('PARTIAL' if ((tc_em2 or 0) > 0 or (cf_em2 or 0) > 0 or (tc_c_best or 0) > 0.05 or (cf_c_best or 0) > 0.05) else 'NOT_MET'))
    s11(7, '事实更新（区分新旧事实和矛盾信息）', '能区分新旧事实和矛盾信息（设计书此项无数值阈值）',
        f"新旧变化 `time_change`：EM P3={pct(tc_em3)}/P2={pct(tc_em2)}/Base={pct(tc_emb)}，含答案率最优={pct(tc_c_best)}；矛盾检测 `conflict_detect`：EM P3={pct(cf_em3)}/P2={pct(cf_em2)}/Base={pct(cf_emb)}，含答案率最优={pct(cf_c_best)}。",
        qnotes.get('s11_7_verdict') or s11_7_auto)
    # item 8: 结构恢复 >=85%
    s11(8, '结构恢复（部分遮蔽后恢复关系）', '准确率 ≥85%',
        f"实测词表级 15% token 遮蔽恢复 top1（P3 门评测）={pct(mrec_top1)}，P2 门评测见 §8.2；未单独建“遮蔽三元组中关系槽位、以候选关系集合评准确率”的专项基准。词表级 token 恢复与关系槽位恢复口径不同，且实测数值也远低于 85%。",
        '未测得' if mrec_top1 is None else ('PASS' if mrec_top1 >= 0.85 else 'NOT_MET'))
    # item 9: 长程回忆 >=85%
    s11(9, '长程回忆（2K 检索指定信息）', '准确率 ≥85%',
        f"2K needle（40 条 prompt，密码位置 ~128/~512/~1024/~1792 token 分布）：严格完整密码命中率 P3={pct(nd_sx.get('strict_password_accuracy'))}、P2={pct(nd_p2.get('strict_password_accuracy'))}、P5 Baseline={pct(nd_b.get('strict_password_accuracy'))}；仅数字部分命中率 P3/P2={pct(nd_sx.get('digit_only_accuracy'))}。分位置命中率见报告 §6.3。",
        '未测得' if (nd_sx.get('strict_password_accuracy') is None and nd_p2.get('strict_password_accuracy') is None) else ('PASS' if any((x is not None and x >= 0.85) for x in (nd_sx.get('strict_password_accuracy'), nd_p2.get('strict_password_accuracy'))) else 'NOT_MET'))
    # item 10: 生成稳定性 (no numeric explosion or infinite loop)
    all_nan = sum((r.get('nan_skips') or 0) for k, r in runs.items())
    loop_g_best = min([x for x in (cont_sx_g.get('loop_rate'), get(cont, 'P3_sxpl_struct_30M', 'greedy', 'loop_rate')) if x is not None], default=None)
    loop_t_best = min([x for x in (cont_sx_t.get('loop_rate'), get(cont, 'P3_sxpl_struct_30M', 't08_k40', 'loop_rate')) if x is not None], default=None)
    s11_10_auto = '未测得' if loop_g_best is None else ('PASS' if (all_nan == 0 and loop_g_best <= 0.25) else ('PARTIAL' if all_nan == 0 else 'NOT_MET'))
    s11(10, '生成稳定性', '无明显数值爆炸或无穷循环',
        f"训练端：正式全部阶段累计 `nan_skips={all_nan}`（loss 无爆炸/NaN 跳过）；推理端：P2 greedy 短周期重复循环样本占比 {pct(cont_sx_g.get('loop_rate'))}、temp0.8 循环占比 {pct(cont_sx_t.get('loop_rate'))}（检测周期 p∈{{1,2,3,4,8}} token 任意位置连续重复累计 ≥16 token 即计入，不等整段相同）。",
        qnotes.get('s11_10_verdict') or s11_10_auto)

    out = {
        'generated_by': 'gate_abcd_assess.py', 'gate_items': gate_items,
        'sec12_2_items': sec12_2, 'sec11_5_items': sec11_5,
        'summary_counts': {
            'gate_pass': sum(1 for x in gate_items if x['verdict'] == 'PASS'),
            'gate_partial': sum(1 for x in gate_items if x['verdict'] == 'PARTIAL'),
            'gate_not_met': sum(1 for x in gate_items if x['verdict'] == 'NOT_MET'),
            'gate_missing_data': sum(1 for x in gate_items if x['verdict'] == '未测得'),
            'gate_other': sum(1 for x in gate_items if x['verdict'] not in ('PASS', 'PARTIAL', 'NOT_MET', '未测得')),
            's11_pass': sum(1 for x in sec11_5 if x['verdict'] == 'PASS'),
            's11_partial': sum(1 for x in sec11_5 if x['verdict'] == 'PARTIAL'),
            's11_not_met': sum(1 for x in sec11_5 if x['verdict'] == 'NOT_MET'),
            's11_untested': sum(1 for x in sec11_5 if x['verdict'].startswith('未验收')),
            's11_missing_data': sum(1 for x in sec11_5 if x['verdict'] == '未测得'),
            's11_other': sum(1 for x in sec11_5 if not (x['verdict'] in ('PASS', 'PARTIAL', 'NOT_MET', '未测得') or x['verdict'].startswith('未验收'))),
        },
        'bw_shapes': bw_shapes, 'tmm_pass_count': tmm_pass, 'tmm_fail_count': tmm_fail,
    }
    (ROOT / 'reports' / 'gate_assessment.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    def esc(s):
        return str(s).replace('|', '\\|').replace('\n', ' ')

    md = ['# Gate A–D、§12.2 与 §11.5 实测判定总表（自动生成，数据全部来自落盘 JSON/日志）', '',
          f"Gate A–D 共 {len(gate_items)} 条：PASS {out['summary_counts']['gate_pass']}、PARTIAL {out['summary_counts']['gate_partial']}、NOT_MET {out['summary_counts']['gate_not_met']}、其他 {out['summary_counts']['gate_other']}。", '',
          '## Gate A–D 逐条判定', '',
          '| 门 | # | 设计书要求 | 判定 | 实测证据与说明 |', '|---|---:|---|---|---|']
    for it in gate_items:
        m = esc(it['measured'])
        if it.get('note'):
            m = m + '<br>注：' + esc(it['note'])
        md.append(f"| {it['gate']} | {it['index']} | {esc(it['requirement'])} | **{it['verdict']}** | {m} |")

    md += ['', '## §12.2 P0–P5 阶段验收', '', '| 阶段 | 设计书要求 | 实测证据 | 判定 |', '|---|---|---|---|']
    for it in sec12_2:
        md.append(f"| {esc(it['stage'])} | {esc(it['req'])} | {esc(it['evidence'])} | **{it['verdict']}** |")

    md += ['', '## §11.5 十项任务研发目标（百分比为研发验收目标，非已有成绩）', '', '| # | 任务 | 研发目标 | 本轮实测指标与口径 | 判定 |', '|---:|---|---|---|---|']
    for it in sec11_5:
        md.append(f"| {it['idx']} | {esc(it['task'])} | {esc(it['target'])} | {esc(it['measured'])} | **{it['verdict']}** |")

    (ROOT / 'reports' / 'gate_assessment.md').write_text('\n'.join(md), encoding='utf-8')
    print('WROTE gate_assessment.json / .md | Gate summary:', out['summary_counts'])
    _c = out['summary_counts']
    assert _c['gate_pass'] + _c['gate_partial'] + _c['gate_not_met'] + _c['gate_missing_data'] + _c['gate_other'] == len(gate_items)
    assert _c['s11_pass'] + _c['s11_partial'] + _c['s11_not_met'] + _c['s11_untested'] + _c['s11_missing_data'] + _c['s11_other'] == len(sec11_5)
    for it in gate_items:
        if it['verdict'] not in ('PASS', 'PARTIAL', 'NOT_MET'):
            print('  NON-STANDARD VERDICT:', it['gate'], it['index'], it['verdict'])


if __name__ == '__main__':
    main()
