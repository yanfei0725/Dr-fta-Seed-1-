import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')

lines = [l for l in (ROOT / 'data/schedule_val.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
tsvs = {}
for lang_id, tag in ((0, 'zh'), (1, 'en'), (2, 'other')):
    sub = [l for l in lines if int(l.split()[0]) == lang_id]
    fp = ROOT / 'runs' / f'val_only_{tag}.tsv'
    fp.write_text('\n'.join(sub) + '\n', encoding='utf-8')
    tsvs[tag] = (str(fp), len(sub))

targets = [
    ('Baseline_600step_lr0004', 'baseline', ROOT / 'runs/lr_v3_refine/B_refine_lr0.0040_600/ckpt/final.sxw'),
    ('SXPL_300step_lr0006', 'sxpl', ROOT / 'runs/lr_v2/S_lr006_cos005/ckpt/final.sxw'),
]

out = {}
for tname, mkind, ck in targets:
    out[tname] = {}
    for tag, (tv, nent) in tsvs.items():
        oj = ROOT / 'runs' / f'lang_eval_{tname}_{tag}.json'
        cmd = [
            str(ROOT / 'build/sxpl_eval.exe'), f'model_kind={mkind}', f'ckpt={ck}',
            f'out_json={oj}', f'tag={tname}_{tag}', f'val_tsv={tv}',
            f'val_batches={nent * 3}', 'run_cpu_parity=0', 'skip_speed_bench=1', 'ood_cap_per_cell=1', 'ood_gen_per_ability=1',
        ]
        # For sxpl, skip expensive OOD by checking if flag exists; safer: run on Baseline & SXPL and let it finish (s_xpl OOD small)
        if mkind == 'sxpl':
            # SXPL eval does OOD etc. regardless; let's instead only use model_train run_val? We'll time it.
            pass
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        j = json.loads(oj.read_text(encoding='utf-8')) if oj.exists() else {}
        v = j.get('val', {})
        out[tname][tag] = {'val_lm_ce': v.get('val_lm_ce'), 'val_ppl': v.get('val_ppl'), 'val_top1': v.get('val_top1'), 'rc': p.returncode}
        print(f"{tname} [{tag}]: CE={v.get('val_lm_ce')} PPL={v.get('val_ppl')} top1={v.get('val_top1')} rc={p.returncode}", flush=True)

(ROOT / 'runs/per_language_eval_partial.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
