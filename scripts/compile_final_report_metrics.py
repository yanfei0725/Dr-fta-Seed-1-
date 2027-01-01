"""Collect all formal SXPL-4D metrics into JSON + Markdown tables for the final report.
Safe to run at any time (missing artifacts are reported as missing, never fabricated).
"""
import json
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
RUNS = ROOT / 'runs'
REPORTS = ROOT / 'reports'


def load_json(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8', errors='replace'))
    except Exception:
        return None


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for l in p.read_text(encoding='utf-8', errors='ignore').splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def med(xs, nd=4):
    vals = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(vals), nd) if vals else None


def mean(xs, nd=4):
    vals = [x for x in xs if isinstance(x, (int, float))]
    return round(sum(vals) / len(vals), nd) if vals else None


def train_summary(name, role):
    d = RUNS / name
    done = load_json(d / 'train_done.json')
    trows = read_jsonl(d / 'train_log.jsonl')
    vrows_raw = read_jsonl(d / 'val_log.jsonl')
    vmap = {}
    for v in vrows_raw:
        vmap[v.get('step')] = v
    vals = [vmap[k] for k in sorted(vmap.keys())]
    # dedupe train_log by step keeping last
    tmap = {}
    for t in trows:
        tmap[t.get('step')] = t
    trows = [tmap[k] for k in sorted(tmap.keys())]
    # steady throughput: exclude first 30 steps
    steady = [t for t in trows if (t.get('step') or 0) > 30]
    lm_vals = [t.get('loss_lm_win') for t in trows if isinstance(t.get('loss_lm_win'), (int, float)) and (t.get('loss_lm_win') or 0) > 0]
    ast_vals = [t.get('loss_ast') for t in trows if isinstance(t.get('loss_ast'), (int, float)) and (t.get('loss_ast') or 0) > 0]
    return {
        'name': name, 'role': role, 'dir_exists': d.exists(),
        'done': done,
        'run_tokens_done': (done or {}).get('run_tokens'),
        'nan_skips': (done or {}).get('nan_skips'),
        'speed_alert_count': (done or {}).get('speed_alert_count'),
        'n_train_log_rows': len(trows),
        'last_step_logged': max(tmap.keys()) if tmap else None,
        'wall_tok_s_median': med([t.get('wall_tokens_per_s') for t in steady], 1),
        'pure_tok_s_median': med([t.get('pure_tokens_per_s') for t in steady], 1),
        'step_ms_median': med([t.get('step_ms') for t in steady], 2),
        'fwd_ms_median': med([t.get('fwd_ms') for t in steady], 2),
        'bwd_ms_median': med([t.get('bwd_ms') for t in steady], 2),
        'blapo_ms_median': med([t.get('blapo_ms') for t in steady], 3),
        'blapo_ms_max': max([t.get('blapo_ms') for t in steady if isinstance(t.get('blapo_ms'), (int, float))], default=None),
        'vram_gb_max': max([t.get('vram_used_gb') for t in trows if isinstance(t.get('vram_used_gb'), (int, float))], default=None),
        'loss_lm_win_first10_mean': mean(lm_vals[:10], 4),
        'loss_lm_win_last10_mean': mean(lm_vals[-10:], 4),
        'loss_ast_nonzero_count': len(ast_vals),
        'loss_ast_nonzero_mean': mean(ast_vals, 4),
        'loss_cons_nonzero_count': sum(1 for t in trows if (t.get('loss_cons') or 0) > 0),
        'loss_cons_nonzero_vals': [round(t.get('loss_cons'), 8) for t in trows if (t.get('loss_cons') or 0) > 0],
        'loss_recover_mean': mean([t.get('loss_recover') for t in trows if isinstance(t.get('loss_recover'), (int, float))], 4),
        'val_curve': [{
            'step': v.get('step'), 'val_lm_ce': v.get('val_lm_ce'), 'val_lm_ce_w': v.get('val_lm_ce_w'),
            'val_ce_zh': v.get('val_ce_zh'), 'val_ce_en': v.get('val_ce_en'), 'val_ce_other': v.get('val_ce_other'),
            'val_ppl': v.get('val_ppl'), 'val_top1': v.get('val_top1'), 'ast_top1': v.get('struct_val_ast_top1'),
        } for v in vals],
    }


def gate_summary(p):
    j = load_json(p)
    if not j:
        return None
    out = {
        'meta': j.get('meta'),
        'val': j.get('val'),
        'gate_a': j.get('gate_a'),
        'gate_b': j.get('gate_b'),
        'gate_c': j.get('gate_c'),
        'checkpoint_check': j.get('checkpoint_check'),
        'cpu_hip_parity': j.get('cpu_hip_parity'),
        'gate_d_ablations': j.get('gate_d_ablations'),
        'ast_relation_7class': j.get('ast_relation_7class'),
    }
    for k in ('ood_teacher_forced', 'ood_ablation_oasp_off', 'ood_ablation_age_off'):
        v = j.get(k)
        if v:
            out[k] = {'overall': v.get('overall'), 'by_ability': v.get('by_ability'), 'by_source': v.get('by_source'), 'by_lang': v.get('by_lang')}
    ol = j.get('ood_open_loop_greedy')
    if ol:
        out['ood_open_loop_greedy'] = {k: ol.get(k) for k in ('n_samples', 'max_new_tokens', 'em_norm_exact_match', 'contains_answer_rate', 'per_ability_em')}
    return out


def score_summary(p):
    j = load_json(p)
    if not j:
        return None
    if 'overall_em_strict' in j or 'six_core_ability_mean_em' in j:
        ba = j.get('by_ability') or {}
        # by_ability may be list of dicts or dict of dicts
        ba_clean = {}
        if isinstance(ba, dict):
            for k, v in ba.items():
                if isinstance(v, dict):
                    ba_clean[k] = {kk: v.get(kk) for kk in ('n', 'em', 'em_strict', 'contains', 'aux_f1', 'aux_char3_f1', 'n_matched') if kk in v}
                    if not ba_clean[k]:
                        ba_clean[k] = v
        elif isinstance(ba, list):
            for item in ba:
                if isinstance(item, dict) and 'ability' in item:
                    ba_clean[item['ability']] = item
        return {
            'n_matched': j.get('n_matched'),
            'overall_em_strict': j.get('overall_em_strict'),
            'overall_contains_strict': j.get('overall_contains_strict'),
            'overall_aux_char3_f1': j.get('overall_aux_char3_f1'),
            'six_core_ability_mean_em': j.get('six_core_ability_mean_em'),
            'six_core_ability_mean_aux_f1': j.get('six_core_ability_mean_aux_f1'),
            'by_ability': ba_clean,
            'by_source': j.get('by_source'),
            'avg_prefill_ms': j.get('avg_prefill_ms'),
            'avg_decode_ms_per_tok': j.get('avg_decode_ms_per_tok'),
            'examples_sample': (j.get('examples') or [])[:6],
        }
    return j


def speed_summary(p):
    j = load_json(p)
    if not j:
        return None
    rows = j if isinstance(j, list) else [j]
    return [{k: r.get(k) for k in ('context_len', 'prefill_ms', 'prefill_tokens_per_s', 'decode_ms_per_tok', 'decode_protocol', 'fixed_state_bytes', 'kv_cache_bytes_if_cached') if k in r} for r in rows]


def lr_sweep_summary():
    out = {'v2': {}, 'v3_refine': {}}
    for tag, d in (('v2', RUNS / 'lr_v2'), ('v3_refine', RUNS / 'lr_v3_refine')):
        if not d.exists():
            continue
        for sub in sorted(d.iterdir()):
            if not sub.is_dir():
                continue
            vs = read_jsonl(sub / 'val_log.jsonl')
            ts = read_jsonl(sub / 'train_log.jsonl')
            if not vs and not ts:
                continue
            vmap = {}
            for v in vs:
                vmap[v.get('step')] = v
            last_t = ts[-1] if ts else {}
            out[tag][sub.name] = {
                'val_curve': [{'step': v.get('step'), 'val_lm_ce': v.get('val_lm_ce'), 'val_top1': v.get('val_top1')} for k, v in sorted(vmap.items())],
                'last_train_lm': last_t.get('loss_lm_win'),
                'wall_tok_s_med': med([t.get('wall_tokens_per_s') for t in ts if (t.get('step') or 0) > 30], 1),
                'blapo_ms_med': med([t.get('blapo_ms') for t in ts if (t.get('step') or 0) > 30], 3),
            }
    return out


def main():
    ngram = load_json(RUNS / 'ngram_baselines_val.json')
    bundle = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'ngram_baselines': ngram,
        'master_status': load_json(RUNS / 'master_suite_status.json'),
        'lr_sweeps': lr_sweep_summary(),
        'runs': {
            'P5_base_100M': train_summary('P5_base_100M', 'P5_BASE'),
            'P2_sxpl_100M': train_summary('P2_sxpl_100M', 'P2'),
            'RegMix_struct2pct': train_summary('RegMix_struct2pct', 'REGMIX'),
            'RegMix_struct5pct': train_summary('RegMix_struct5pct', 'REGMIX'),
            'RegMix_struct10pct': train_summary('RegMix_struct10pct', 'REGMIX'),
            'P3_sxpl_struct_30M': train_summary('P3_sxpl_struct_30M', 'P3'),
        },
        'gates': {
            'P2_100M': gate_summary(RUNS / 'P2_sxpl_100M' / 'eval' / 'gates_P2_100M.json'),
            'Base_100M': gate_summary(RUNS / 'P5_base_100M' / 'eval' / 'gates_Base_100M.json'),
            'P3_30M': gate_summary(RUNS / 'P3_sxpl_struct_30M' / 'eval' / 'gates_P3_30M.json'),
        },
        'ood_scores': {
            'P2_100M': score_summary(RUNS / 'P2_sxpl_100M' / 'eval' / 'ood_score_P2_100M.json'),
            'Base_100M': score_summary(RUNS / 'P5_base_100M' / 'eval' / 'ood_score_Base_100M.json'),
            'P3_30M': score_summary(RUNS / 'P3_sxpl_struct_30M' / 'eval' / 'ood_score_P3_30M.json'),
            'RegMix_struct2pct': score_summary(RUNS / 'RegMix_struct2pct' / 'eval' / 'ood_score_RegMix_struct2pct.json'),
            'RegMix_struct5pct': score_summary(RUNS / 'RegMix_struct5pct' / 'eval' / 'ood_score_RegMix_struct5pct.json'),
            'RegMix_struct10pct': score_summary(RUNS / 'RegMix_struct10pct' / 'eval' / 'ood_score_RegMix_struct10pct.json'),
        },
        'needle_scores': {
            'P2_100M': load_json(RUNS / 'P2_sxpl_100M' / 'eval' / 'needle_score_P2_100M.json'),
            'Base_100M': load_json(RUNS / 'P5_base_100M' / 'eval' / 'needle_score_Base_100M.json'),
            'P3_30M': load_json(RUNS / 'P3_sxpl_struct_30M' / 'eval' / 'needle_score_P3_30M.json'),
        },
        'speed': {
            'P2_100M': speed_summary(RUNS / 'P2_sxpl_100M' / 'eval' / 'speed_P2_100M.json'),
            'Base_100M': speed_summary(RUNS / 'P5_base_100M' / 'eval' / 'speed_Base_100M.json'),
            'P3_30M': speed_summary(RUNS / 'P3_sxpl_struct_30M' / 'eval' / 'speed_P3_30M.json'),
        },
        'p4_logs': {
            'test_model_gates_tail': '',
            'bench_wgrad_tail': '',
        },
        'ngram_per_bucket_unigram': load_json(RUNS / 'val_per_bucket_unigram.json'),
        'manifest': load_json(ROOT / 'data' / 'manifests' / 'data_mix_manifest.json'),
    }
    for k, fp in (('test_model_gates_tail', RUNS / 'formal_suite' / 'p4_test_model_gates.log'), ('bench_wgrad_tail', RUNS / 'formal_suite' / 'p4_bench_wgrad.log')):
        if fp.exists():
            bundle['p4_logs'][k] = '\n'.join(fp.read_text(encoding='utf-8', errors='ignore').splitlines()[-40:])

    (REPORTS / 'final_metrics_bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding='utf-8')

    # Markdown tables
    L = []
    L.append(f"# 自动指标汇总表（生成时间 {bundle['generated_at']}）\n")
    L.append('## 各阶段训练与验证曲线\n')
    for k, r in bundle['runs'].items():
        L.append(f"### {k} (role={r['role']})")
        if not r['dir_exists']:
            L.append('尚未创建目录。\n')
            continue
        dn = r['done'] or {}
        L.append(
            f"- done={dn.get('done')} | steps_run={dn.get('steps_run')} | run_tokens={r['run_tokens_done']:,} " if r['run_tokens_done'] is not None else f"- done={dn.get('done')}"
        )
        L.append(
            f"- wall_tok/s 中位={r['wall_tok_s_median']} | pure_tok/s 中位={r['pure_tok_s_median']} | BLAPO ms 中位={r['blapo_ms_median']} (max={r['blapo_ms_max']}) | "
            f"step_ms 中位={r['step_ms_median']} (fwd {r['fwd_ms_median']} / bwd {r['bwd_ms_median']}) | VRAM max={r['vram_gb_max']} GB"
        )
        L.append(
            f"- train lm_win 前10均值={r['loss_lm_win_first10_mean']} → 后10均值={r['loss_lm_win_last10_mean']} | "
            f"loss_ast>0 命中次数={r['loss_ast_nonzero_count']} 均值={r['loss_ast_nonzero_mean']} | nan_skips={r['nan_skips']} | speed_alerts={r['speed_alert_count']}\n"
        )
        L.append('| step | val_lm_ce(20桶等权) | val_lm_ce_w(训练p加权) | zh CE | en CE | other CE | val_ppl | val_top1 | AST 7类 top1 |')
        L.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for v in r['val_curve']:
            L.append(f"| {v['step']} | {v['val_lm_ce']} | {v['val_lm_ce_w']} | {v.get('val_ce_zh')} | {v.get('val_ce_en')} | {v.get('val_ce_other')} | {v['val_ppl']} | {v['val_top1']} | {v['ast_top1']} |")
        L.append('')
    L.append('## LR 校准汇总\n')
    for grp, arms in bundle['lr_sweeps'].items():
        for nm, info in arms.items():
            vc = ', '.join(f"s{x['step']}:{x['val_lm_ce']}" for x in info['val_curve'])
            L.append(f"- [{grp}] {nm}: {vc} (last train lm={info['last_train_lm']}, wall={info['wall_tok_s_med']} tok/s, blapo={info['blapo_ms_med']}ms)")
    L.append('\n## 开环 OOD 与 Needle 评分\n')
    for tag, sc in bundle['ood_scores'].items():
        if sc:
            L.append(f"- OOD {tag}: n={sc['n_matched']} EM={sc['overall_em_strict']} 6能力均EM={sc['six_core_ability_mean_em']} Contains={sc['overall_contains_strict']} auxF1={sc['overall_aux_char3_f1']} | by_ability={json.dumps(sc['by_ability'], ensure_ascii=False)[:300]}")
    for tag, nd in bundle['needle_scores'].items():
        if nd:
            keys = [k for k in nd.keys() if 'acc' in k or 'accuracy' in k or 'bucket' in k or 'pos' in k or 'n_' in k]
            L.append(f"- Needle {tag}: {json.dumps({k: nd[k] for k in keys}, ensure_ascii=False)[:400]}")
    L.append('\n## 推理速度（sxpl_infer mode=speed）\n')
    for tag, rows in bundle['speed'].items():
        if rows:
            L.append(f"- {tag}: " + '; '.join(f"L={r['context_len']} prefill={r.get('prefill_ms')}ms ({r.get('prefill_tokens_per_s')} tok/s) decode={r.get('decode_ms_per_tok')}ms/tok [{r.get('decode_protocol')}]" for r in rows))
    (REPORTS / 'final_metrics_tables.md').write_text('\n'.join(L), encoding='utf-8')
    print('WROTE', REPORTS / 'final_metrics_bundle.json')
    print('WROTE', REPORTS / 'final_metrics_tables.md')


if __name__ == '__main__':
    main()
