#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SXPL-4D v0.2 P1-1 experiments: AST relation head dedicated LR group (gid=5) + long AST training.

Arms (all start from P2 final.sxw, fresh BLAPO, seed=20261214, B=64 a=1 seg=1 n_chunks=16, only_c=6):
  lw_lm=1.0 lw_ast=0.2 lw_cons=0 lw_recover=0 lw_stable=0.1 ; lr=0.003 lr_ast=<arm> ;
  cosine min_lr_ratio=0.2 warmup=10, val every 50 steps (val_batches=20).

Usage: python run_p11_experiments.py [arm_name ...]   (default: all arms)
"""
import json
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
    'only_c', 6, 'lw_lm', 1.0, 'lw_ast', 0.2, 'lw_cons', 0.0, 'lw_recover', 0.0, 'lw_stable', 0.1,
]

ARMS = {
    'p11_lrast02_300': (300, ['lr_ast', 0.02, 'val_every', 50, 'ckpt_every', 300]),
    'p11_lrast005_300': (300, ['lr_ast', 0.05, 'val_every', 50, 'ckpt_every', 300]),
}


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
    ast_rows = [r for r in trows if (r.get('loss_ast') or 0) > 0]
    return {
        'n_train_log_rows': len(trows),
        'last_step': trows[-1].get('step') if trows else None,
        'loss_ast_first_last': ([ast_rows[0]['loss_ast'], ast_rows[-1]['loss_ast']] if ast_rows else None),
        'lr_ast_last': (trows[-1].get('lr_ast') if trows else None),
        'val_points': [{'step': r.get('step'), 'val_lm_ce': r.get('val_lm_ce'), 'val_top1': r.get('val_top1'),
                        'ast_top1': r.get('struct_val_ast_top1'), 'ast_bal': r.get('struct_val_ast_bal'),
                        'ast_major': r.get('struct_val_ast_major')} for r in vrows],
        'final_sxw_exists': (out_dir / 'ckpt' / 'final.sxw').exists(),
    }


def main():
    names = sys.argv[1:] or list(ARMS.keys())
    summary_path = OUT_ROOT / 'p11_summary.json'
    res = {}
    if summary_path.exists():
        try:
            res = json.loads(summary_path.read_text(encoding='utf-8'))
        except Exception:
            res = {}
    res.setdefault('arms', {})
    res['generated_local'] = time.strftime('%Y-%m-%d %H:%M:%S')
    for name in names:
        steps, extra = ARMS[name]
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
        print(f'[P11] starting {name} steps={steps} -> {log_path}', flush=True)
        t0 = time.time()
        rc = -999
        with open(log_path, 'w', encoding='utf-8', newline='\n') as lf:
            lf.write('CMD: ' + ' '.join(cmd) + '\n')
            lf.flush()
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -998
                lf.write('\n[P11 TIMEOUT]\n')
            except Exception as ex:
                rc = -997
                lf.write(f'\n[P11 EXC] {type(ex).__name__}: {ex}\n')
        wall = round(time.time() - t0, 1)
        s = summarize(out_dir)
        s.update({'rc': rc, 'wall_s': wall, 'steps': steps, 'tokens': steps * 32768, 'log': str(log_path),
                  'extra_args': extra})
        res['arms'][name] = s
        summary_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[P11] done {name} rc={rc} wall={wall}s ast={s["loss_ast_first_last"]} '
              f'val={[(v["step"], v["ast_top1"], v["ast_bal"], v["val_lm_ce"]) for v in s["val_points"]]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
