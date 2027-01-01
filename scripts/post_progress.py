# -*- coding: utf-8 -*-
"""Pure-CPU concise dashboard for post_master_gpu_chain progress & reporter health."""
import json
import time
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
RUNS = ROOT / 'runs'
REP = ROOT / 'reports'
now = time.time()

def age_str(p):
    p = Path(p)
    if not p.exists():
        return 'MISSING'
    return f"{now - p.stat().st_mtime:.0f}s ago ({time.strftime('%H:%M:%S', time.localtime(p.stat().st_mtime))})"

print('=== POST MASTER GPU CHAIN ===')
mlog = RUNS / 'post_master_chain.log'
if mlog.exists():
    lines = [l for l in mlog.read_text(encoding='utf-8', errors='replace').splitlines() if l.strip()]
    for l in lines[-10:]:
        print(' ', l)
    done_all = any('ALL_POST_MASTER_CHAIN_DONE' in l for l in lines)
    print('CHAIN_ALL_DONE =', done_all)
else:
    done_all = False
    print('post_master_chain.log MISSING')

# child logs modified recently
for nm in ('post_recover_eval_p2_base.py.log', 'post_verify_and_fix_missing_evals.py.log', 'post_run_cold_lm_eval.py.log',
           'post_continuation_probe.py.log', 'post_ast_starvation_ab_audit.py.log'):
    p = RUNS / nm
    if p.exists():
        ls = p.read_text(encoding='utf-8', errors='replace').splitlines()
        print(f'[{nm}] mtime={age_str(p)} last_lines={ls[-3:]}')

# stage-level live indicators
print('--- stage indicators ---')
for tag, rd in (('P2', 'P2_sxpl_100M'), ('Base', 'P5_base_100M'), ('P3', 'P3_sxpl_struct_30M')):
    ev = RUNS / rd / 'eval'
    for kind in ('gates', 'speed', 'ood_score', 'needle_score'):
        fp = ev / f'{kind}_{"Base_100M" if tag=="Base" else (tag + "_100M" if tag!="P3" else "P3_30M")}.json'
        if tag == 'P2':
            fp = ev / f'{kind}_P2_100M.json'
        if fp.exists():
            try:
                j = json.loads(fp.read_text(encoding='utf-8', errors='replace'))
                extra = ''
                if kind == 'gates':
                    v = j.get('val') or {}
                    extra = f"val_ce={v.get('val_lm_ce')} mrec={v.get('masked_recover_top1_15pct')}"
                elif kind == 'ood_score':
                    extra = f"EM={j.get('overall_em_strict')} cont={j.get('overall_contains_strict')} f1={j.get('six_core_ability_mean_aux_f1')}"
                elif kind == 'needle_score':
                    extra = f"sp={j.get('strict_password_accuracy')} digit={j.get('digit_only_accuracy')}"
                print(f'  {tag}/{kind}: size={fp.stat().st_size} mtime={age_str(fp)} {extra}')
            except Exception as e:
                print(f'  {tag}/{kind}: READ_ERR {e}')
        else:
            print(f'  {tag}/{kind}: not yet')

cs = RUNS / 'cold_lm_eval_final' / 'cold_lm_summary.json'
if cs.exists():
    try:
        c = json.loads(cs.read_text(encoding='utf-8', errors='replace'))
        n_ok = sum(len([k for k, v in (m.get('cold') or {}).items() if isinstance(v, dict) and v.get('val_lm_ce') is not None]) for m in c.values())
        print(f'COLD_LM: {len(c)} models, {n_ok} successful metric blocks; mtime={age_str(cs)}')
        for mn, mv in c.items():
            mc = (mv.get('cold') or {}).get('macro20') or {}
            if mc.get('val_lm_ce') is not None:
                print(f"   {mn}: macro CE={mc.get('val_lm_ce'):.4f} wCE={((mv['cold'].get('lang_w200') or {}).get('val_lm_ce'))}")
    except Exception as e:
        print('cold read err', e)

ct = RUNS / 'continuation_final' / 'continuation_metrics.json'
if ct.exists():
    try:
        j = json.loads(ct.read_text(encoding='utf-8', errors='replace'))
        summary = {m: {s: v.get('loop_rate') for s, v in d.items()} for m, d in j.items()}
        print('CONTINUATION loop_rates:', json.dumps(summary, ensure_ascii=False), f'mtime={age_str(ct)}')
    except Exception as e:
        print('cont read err', e)

ab = RUNS / 'ast_ab_audit_summary.json'
if ab.exists():
    try:
        j = json.loads(ab.read_text(encoding='utf-8', errors='replace'))
        arms = j.get('arms') or {}
        print('AST_AB arms:', {k: {'rc': v.get('rc'), 'wall_s': v.get('wall_s'), 'ast_nonzero': v.get('loss_ast_logged_nonzero_count'),
                                   'ast_last': (v.get('loss_ast_first_val_and_last') or [None, None])[-1],
                                   'val_pts': [(x.get('step'), x.get('ast_top1')) for x in (v.get('val_points') or [])]} for k, v in arms.items()})
        if j.get('comparison'):
            print('AST_AB comparison:', json.dumps(j['comparison'], ensure_ascii=False)[:900])
    except Exception as e:
        print('ast ab read err', e)
for lg in sorted((RUNS / 'formal_suite').glob('audit_ast_joint_*.log')):
    ls = lg.read_text(encoding='utf-8', errors='replace').splitlines()
    print(f'  {lg.name} mtime={age_str(lg)} last={ls[-1][:180] if ls else ""}')

pch = RUNS / 'post_chain_health.json'
if pch.exists():
    print('POST_CHAIN_HEALTH:', pch.read_text(encoding='utf-8'))

print('=== REPORTER ===')
rp = REP
for fn in ('LATEST.md', 'HISTORY.md'):
    p = rp / fn
    print(fn, 'age=', age_str(p) if p.exists() else 'MISSING')
if (rp / 'HISTORY.md').exists():
    ls = [l for l in (rp / 'HISTORY.md').read_text(encoding='utf-8', errors='replace').splitlines() if l.startswith('## ')]
    print('recent HISTORY headers:', ls[-4:])
