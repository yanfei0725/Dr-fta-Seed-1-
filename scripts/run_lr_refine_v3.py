import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
BASE = ROOT / 'runs' / 'lr_v2'
STF = ROOT / 'runs' / 'lr_v2_status.txt'
OUT = ROOT / 'runs' / 'lr_v3_refine'
OUT.mkdir(parents=True, exist_ok=True)
STATUS = ROOT / 'runs' / 'lr_v3_status.txt'

env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')


def log(msg):
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with STATUS.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def final_val_ce(arm_dir):
    vlp = Path(arm_dir) / 'val_log.jsonl'
    if not vlp.exists():
        return None, None
    rows = [json.loads(l) for l in vlp.read_text(encoding='utf-8').splitlines() if l.strip()]
    if not rows:
        return None, None
    last = rows[-1]
    return last.get('val_lm_ce'), last.get('step')


def run_arm(name, kv):
    d = OUT / name
    args = [
        f'mode=train', f'out_dir={d}', f'run_tag={name}', 'start_step=1',
        'stage_lw=warmup', 'allow_cons=0', 'seed=20261214', 'n_chunks=16',
        'warmup_steps=20', 'val_every=100', 'val_batches=20', 'ckpt_every=1000', 'log_every=25',
        'decay=cosine', 'min_lr_ratio=0.03',
    ] + [f'{k}={v}' for k, v in kv]
    log(f'RUNNING {name} :: ' + ' '.join(args[12:]))
    t0 = time.time()
    with (OUT / f'{name}.console.log').open('w', encoding='utf-8') as lf:
        p = subprocess.run([str(ROOT / 'build' / 'sxpl_train.exe')] + args, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    ce, st = final_val_ce(d)
    log(f'DONE {name} exit={p.returncode} sec={dt:.1f} final_step={st} final_val_ce={ce}')


log('REFINE_V3_WAITING_FOR_V2')
while True:
    txt = STF.read_text(encoding='utf-8') if STF.exists() else ''
    if 'ALL_SWEEP_V2_DONE' in txt:
        break
    time.sleep(15)
time.sleep(5)
log('V2_FINISHED_REFINE_START')

b_arms = [
    ('B_lr002_cos', 0.002),
    ('B_lr004_cos', 0.004),
    ('B_lr001_const', 0.001),
    ('B_lr008_cos005', 0.008),
]
best_b_lr, best_b_ce = 0.002, 999.0
for nm, lr in b_arms:
    ce, st = final_val_ce(BASE / nm)
    log(f'V2 summary {nm}: final_val_ce={ce} at step={st} (nominal peak lr={lr})')
    if ce is not None and st == 300 and ce < best_b_ce:
        best_b_ce = ce
        # recover nominal peak lr from arm config mapping
        best_b_lr = {'B_lr002_cos': 0.002, 'B_lr004_cos': 0.004, 'B_lr001_const': 0.001, 'B_lr008_cos005': 0.008}[nm]

s_arms = [
    ('S_lr003_cos', 0.003),
    ('S_lr006_cos005', 0.006),
    ('S_lr015_cos', 0.015),
]
best_s_lr, best_s_ce = 0.006, 999.0
for nm, lr in s_arms:
    ce, st = final_val_ce(BASE / nm)
    log(f'V2 summary {nm}: final_val_ce={ce} at step={st} (nominal peak lr={lr})')
    if ce is not None and st == 300 and ce < best_s_ce:
        best_s_ce = ce
        best_s_lr = lr

log(f'Selected best_b_lr={best_b_lr} (v2 final ce {best_b_ce:.4f}), best_s_lr={best_s_lr} (v2 final ce {best_s_ce:.4f})')

run_arm(f'B_refine_lr{best_b_lr:.4f}_600', [
    ('model_kind', 'baseline'), ('B', 16), ('a', 4), ('seg_chunks', 16), ('bucket_persist', 4),
    ('lr', f'{best_b_lr:.6f}'), ('max_steps', 600),
])
run_arm(f'B_refine_mid_lr{best_b_lr*1.5:.5f}_600', [
    ('model_kind', 'baseline'), ('B', 16), ('a', 4), ('seg_chunks', 16), ('bucket_persist', 4),
    ('lr', f'{best_b_lr*1.5:.6f}'), ('max_steps', 600),
])
run_arm(f'S_refine_lr{best_s_lr:.4f}_600', [
    ('model_kind', 'sxpl'), ('B', 64), ('a', 1), ('seg_chunks', 1), ('bucket_persist', 1),
    ('lr', f'{best_s_lr:.6f}'), ('max_steps', 600),
])

log('ALL_REFINE_V3_DONE')
