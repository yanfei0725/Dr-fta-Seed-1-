"""Cold no-training LM evaluation AFTER master suite finishes on clean GPU.
Eliminates last-training-bucket recency by running sxpl_eval val-only (tiny OOD cap=1) over repeated val schedule entries.
Also computes marginal-weighted val_lm_ce_w with exact integer allocation summing to 200 batches.
"""
import json
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
OUT_DIR = ROOT / 'runs' / 'cold_lm_eval_final'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sched_path = ROOT / 'data' / 'schedule_val.tsv'
raw_lines = sched_path.read_text(encoding='utf-8').splitlines()
data_rows = [l for l in raw_lines if l.strip() and not l.lstrip().startswith('#')]
assert len(data_rows) == 20, f'expected 20 val rows, got {len(data_rows)}'


def parse_row(r):
    parts = r.split('\t')
    return int(parts[0]), float(parts[4])  # lang L (0 zh,1 en,2 other), p


# Macro 60 = 3 contiguous copies of 20 -> entry i%20 hits each bucket 3 times
macro60_tsv = OUT_DIR / 'val_macro60.tsv'
macro60_tsv.write_text('\n'.join(data_rows * 3) + '\n', encoding='utf-8')

# Weighted 200 via largest remainder on p
ps = [parse_row(r)[1] for r in data_rows]
sp = sum(ps)
ps = [p / sp for p in ps]
raw_w = [p * 200.0 for p in ps]
cnts = [int(math.floor(x)) for x in raw_w]
rem = 200 - sum(cnts)
order = sorted(range(20), key=lambda i: raw_w[i] - cnts[i], reverse=True)
for k in range(rem):
    cnts[order[k]] += 1
assert sum(cnts) == 200
w_rows = []
for r, c in zip(data_rows, cnts):
    w_rows.extend([r] * c)
assert len(w_rows) == 200
w200_tsv = OUT_DIR / 'val_weight200.tsv'
w200_tsv.write_text('\n'.join(w_rows) + '\n', encoding='utf-8')

# Per language 3 copies each
lang_tsv = {}
for lcode, lname in [(0, 'zh'), (1, 'en'), (2, 'other')]:
    sub = [r for r in data_rows if parse_row(r)[0] == lcode] * 3
    p = OUT_DIR / f'val_{lname}_x3.tsv'
    p.write_text('\n'.join(sub) + '\n', encoding='utf-8')
    lang_tsv[lname] = (p, len(sub))

# Load per-bucket unigram and p to compute exact unigram baselines for macro60 and weighted200 and per-lang
uni_list = None  # unigram baselines come from runs/bigram_exact_runval_parity.json in report scripts

models = [
    ('P2_sxpl_100M', 'sxpl', ROOT / 'runs/P2_sxpl_100M/ckpt/final.sxw', True),
    ('P3_sxpl_struct_30M', 'sxpl', ROOT / 'runs/P3_sxpl_struct_30M/ckpt/final.sxw', True),
    ('P5_base_100M', 'baseline', ROOT / 'runs/P5_base_100M/ckpt/final.sxw', False),
    ('RegMix_struct2pct', 'sxpl', ROOT / 'runs/RegMix_struct2pct/ckpt/final.sxw', True),
    ('RegMix_struct5pct', 'sxpl', ROOT / 'runs/RegMix_struct5pct/ckpt/final.sxw', True),
    ('RegMix_struct10pct', 'sxpl', ROOT / 'runs/RegMix_struct10pct/ckpt/final.sxw', True),
]

env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')

results = {}
for mname, mkind, ck, full in models:
    if not ck.exists():
        print(f'SKIP missing {ck}')
        continue
    runs_to_do = [('macro20', macro60_tsv, 60), ('lang_w200', w200_tsv, 200)]
    if full:
        for lname in ('zh', 'en', 'other'):
            runs_to_do.append((lname, lang_tsv[lname][0], lang_tsv[lname][1]))
    results[mname] = {'model_kind': mkind, 'ckpt': str(ck), 'cold': {}}
    for tag, tsv, nb in runs_to_do:
        oj = OUT_DIR / f'{mname}_{tag}.json'
        cmd = [
            str(ROOT / 'build' / 'sxpl_eval.exe'),
            f'ckpt={ck}', f'model_kind={mkind}', f'out_json={oj}',
            f'val_tsv={tsv}', f'val_batches={nb}',
            'ood_cap_per_cell=1', 'ood_gen_per_ability=1', 'ood_gen_max_new=8',
            'skip_speed_bench=1', 'run_cpu_parity=0', 'n_chunks=16',
        ]
        slog = OUT_DIR / f'{mname}_{tag}.stdout.log'
        with slog.open('w', encoding='utf-8') as sf:
            sf.write('CMD: ' + ' '.join(cmd) + '\n')
            sf.flush()
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=sf, stderr=subprocess.STDOUT, timeout=900)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -998
        if rc != 0 or not oj.exists():
            tail = slog.read_text(encoding='utf-8', errors='replace')[-800:] if slog.exists() else ''
            results[mname]['cold'][tag] = {'error': True, 'rc': rc, 'stderr_tail': tail}
            print(f'{mname}/{tag} FAILED rc={rc}', flush=True)
            (OUT_DIR / 'cold_lm_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            continue
        try:
            j = json.loads(oj.read_text(encoding='utf-8', errors='replace'))
        except Exception as ex:
            results[mname]['cold'][tag] = {'error': True, 'rc': rc, 'stderr_tail': f'JSON parse failed: {type(ex).__name__}: {ex}'}
            print(f'{mname}/{tag} JSON PARSE FAILED {ex}', flush=True)
            (OUT_DIR / 'cold_lm_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            continue
        v = j.get('val') or {}
        results[mname]['cold'][tag] = {
            'val_lm_ce': v.get('val_lm_ce'), 'val_ppl': v.get('val_ppl'), 'val_top1': v.get('val_top1'),
            'masked_recover_ce_15pct': v.get('masked_recover_ce_15pct'),
            'masked_recover_top1_15pct': v.get('masked_recover_top1_15pct'),
            'val_batches_arg': nb,
        }
        (OUT_DIR / 'cold_lm_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"{mname}/{tag}: CE={v.get('val_lm_ce')} ppl={v.get('val_ppl')} top1={v.get('val_top1')} mrec_top1={v.get('masked_recover_top1_15pct')}", flush=True)

(OUT_DIR / 'cold_lm_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
print('DONE cold lm summary ->', OUT_DIR / 'cold_lm_summary.json')
