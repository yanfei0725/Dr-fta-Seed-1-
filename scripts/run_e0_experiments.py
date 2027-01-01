#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SXPL-4D v0.2 E0 experiments: AST / CONS independent-task-subset fix verification.
Arms (both start from P2 final.sxw, fresh BLAPO, seed=20261214, B=64 a=1 seg=1 n_chunks=16):
  - e0_ast_only_60:       only_c=6 (structured buckets only), lm=1.0 ast=0.2 cons=0 recover=0 stable=0.1, 60 steps (1.97M tok)
  - e0_ast_cons_split_150: full 60-bucket schedule, stage_lw=joint (lm=1.0 ast=0.2 cons=0.1 rec=0.1 stable=0.1),
                           allow_cons=1 with E0 split cons_rows=16 (8 CONS pairs + 48 normal rows keep AST labels), 150 steps (4.92M tok)
Other hyperparams match the earlier audit_ast_joint_consON/consOFF arms exactly
(lr=0.003 cosine min_lr_ratio=0.2 warmup=10 struct_mult=1.0 val_every=50 val_batches=20 log_every=5).
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
BUILD = ROOT / 'build'
sys.path.insert(0, str(ROOT / 'scripts'))
import run_master_stage_suite as m  # noqa: E402

OUT_ROOT = ROOT / 'runs' / 'v02'
OUT_ROOT.mkdir(parents=True, exist_ok=True)
LOGDIR = OUT_ROOT / 'logs'
LOGDIR.mkdir(parents=True, exist_ok=True)

COMMON = [
    'mode', 'train',
    'sched_tsv', str(ROOT / 'data' / 'schedule_train.tsv'),
    'val_tsv', str(ROOT / 'data' / 'schedule_val.tsv'),
    'model_kind', 'sxpl',
    'B', 64, 'a', 1, 'seg_chunks', 1, 'bucket_persist', 1, 'n_chunks', 16,
    'stage_lw', 'joint', 'struct_mult', 1.0,
    'lr', 0.003, 'min_lr_ratio', 0.2, 'decay', 'cosine', 'warmup_steps', 10,
    'seed', 20261214, 'val_batches', 20, 'log_every', 5,
    'init_sxw', str(ROOT / 'runs' / 'P2_sxpl_100M' / 'ckpt' / 'final.sxw'),
    'ref_tok_s', 23000,
]

ARMS = [
    ('e0_ast_only_60', 60, ['only_c', 6, 'lw_lm', 1.0, 'lw_ast', 0.2, 'lw_cons', 0.0, 'lw_recover', 0.0, 'lw_stable', 0.1,
                            'val_every', 30, 'ckpt_every', 60]),
    ('e0_ast_cons_split_150', 150, ['allow_cons', 1, 'cons_rows', 16, 'val_every', 50, 'ckpt_every', 150]),
]


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for ln in p.read_bytes().decode('utf-8', errors='replace').splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def summarize(out_dir):
    trows = read_jsonl(out_dir / 'train_log.jsonl')
    vrows = read_jsonl(out_dir / 'val_log.jsonl')
    vmap = {r.get('step'): r for r in vrows}
    vrows = [vmap[k] for k in sorted(vmap, key=lambda x: (x is None, x))]
    ast_nz = [r for r in trows if (r.get('loss_ast') or 0) > 0]
    cons_nz = [r for r in trows if (r.get('loss_cons') or 0) > 0]
    cnt_ast_nz = [r for r in trows if (r.get('cnt_ast') or 0) > 0]
    done_p = out_dir / 'train_done.json'
    return {
        'n_train_log_rows': len(trows),
        'last_step': trows[-1].get('step') if trows else None,
        'loss_ast_nonzero_rows': len(ast_nz),
        'loss_ast_nonzero_steps': [r.get('step') for r in ast_nz],
        'loss_ast_first_last': ([ast_nz[0]['loss_ast'], ast_nz[-1]['loss_ast']] if ast_nz else None),
        'loss_ast_mean_nonzero': (sum(r['loss_ast'] for r in ast_nz) / len(ast_nz)) if ast_nz else None,
        'cnt_ast_nonzero_rows': len(cnt_ast_nz),
        'cnt_ast_first_last': ([cnt_ast_nz[0]['cnt_ast'], cnt_ast_nz[-1]['cnt_ast']] if cnt_ast_nz else None),
        'loss_cons_nonzero_rows': len(cons_nz),
        'loss_cons_nonzero_steps': [r.get('step') for r in cons_nz],
        'loss_cons_first_last': ([cons_nz[0]['loss_cons'], cons_nz[-1]['loss_cons']] if cons_nz else None),
        'cons_pairs_used_values': sorted(set(r.get('cons_pairs') for r in trows)),
        'val_points': [{'step': r.get('step'), 'val_lm_ce': r.get('val_lm_ce'), 'val_lm_ce_w': r.get('val_lm_ce_w'),
                        'val_top1': r.get('val_top1'), 'ast_top1': r.get('struct_val_ast_top1')} for r in vrows],
        'train_done_exists': done_p.exists(),
        'train_done': (json.loads(done_p.read_text(encoding='utf-8', errors='replace')) if done_p.exists() else None),
        'final_sxw_exists': (out_dir / 'ckpt' / 'final.sxw').exists(),
    }


def main():
    summary_path = OUT_ROOT / 'e0_summary.json'
    res = {'generated_local': time.strftime('%Y-%m-%d %H:%M:%S'), 'fix': 'E0 AST/CONS independent-task-subset split',
           'arms': {}}
    for name, steps, extra in ARMS:
        out_dir = OUT_ROOT / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pairs = list(COMMON) + ['max_steps', str(steps), 'total_tokens', str(steps * 32768),
                                'out_dir', str(out_dir), 'ckpt_dir', str(out_dir / 'ckpt'),
                                'log_jsonl', str(out_dir / 'train_log.jsonl'), 'run_tag', name] + extra
        kv = m.to_kv(pairs)
        cmd = [str(BUILD / 'sxpl_train.exe')] + kv
        env = m.make_env()
        log_path = LOGDIR / f'{name}.log'
        print(f'[E0] starting {name} steps={steps} -> {log_path}', flush=True)
        t0 = time.time()
        rc = -999
        with open(log_path, 'w', encoding='utf-8', newline='\n') as lf:
            lf.write('CMD: ' + ' '.join(cmd) + '\n')
            lf.flush()
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -998
                lf.write('\n[E0 TIMEOUT]\n')
            except Exception as ex:
                rc = -997
                lf.write(f'\n[E0 EXC] {type(ex).__name__}: {ex}\n')
        wall = round(time.time() - t0, 1)
        s = summarize(out_dir)
        s.update({'rc': rc, 'wall_s': wall, 'steps': steps, 'tokens': steps * 32768, 'log': str(log_path),
                  'extra_args': extra})
        res['arms'][name] = s
        summary_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[E0] done {name} rc={rc} wall={wall}s ast_nonzero={s["loss_ast_nonzero_rows"]} '
              f'cnt_ast={s["cnt_ast_first_last"]} cons_nonzero={s["loss_cons_nonzero_rows"]} '
              f'val={[(v["step"], v["ast_top1"], v["val_lm_ce"]) for v in s["val_points"]]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
