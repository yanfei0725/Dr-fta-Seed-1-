#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Controlled post-audit A/B verification of the AST-label starvation root cause in joint training.
Root cause (source-verified, no recompile needed to reproduce):
  tools/model_train/model_train.cpp:
    line 213: use_cons = ... && allow_cons && (lw.cons > 0) && (pb.n_pairs >= 8) ...
    lines 288-298: if (use_cons) { put_row(..., nullptr); } else { put_row(..., pb.ast ? pb.ast + st : nullptr); }
  src/propagation/sxpl4d_model.cpp:
    line 675: n_ast = std::max<int64_t>(1, cached_n_ast_);
    line 935: out.loss_ast = tot_ast_sum / n_ast;
Because all 9 c==6 training buckets have n_pairs >= 129 (>=8), use_cons=true replaces ALL B rows
with pair halves and passes ap=nullptr (all AST labels -1), so AST loss is identically 0 on
100% of c==6 micro-batches when allow_cons=1 and stage_lw=joint.

This script runs on CLEAN GPU only (invoked at the tail of post_master_gpu_chain.py after master
and all other GPU jobs have finished). It does NOT modify any C++ binary or formal suite artifact.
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

STEPS = 200
COMMON_PAIRS = [
    'mode', 'train',
    'sched_tsv', str(ROOT / 'data' / 'schedule_train.tsv'),
    'val_tsv', str(ROOT / 'data' / 'schedule_val.tsv'),
    'model_kind', 'sxpl',
    'B', 64, 'a', 1, 'seg_chunks', 1, 'bucket_persist', 1, 'n_chunks', 16,
    'max_steps', STEPS, 'total_tokens', STEPS * 32768,
    'stage_lw', 'joint', 'struct_mult', 1.0,
    'lr', 0.003, 'min_lr_ratio', 0.2, 'decay', 'cosine', 'warmup_steps', 10,
    'seed', 20261214, 'val_every', 50, 'val_batches', 20, 'log_every', 5, 'ckpt_every', 200,
    'init_sxw', str(ROOT / 'runs' / 'P2_sxpl_100M' / 'ckpt' / 'final.sxw'),
    'ref_tok_s', 23000,
]

ARMS = [
    ('audit_ast_joint_consON', 1, 'joint 默认 allow_cons=1（复现 cons 挤占 AST 标签）'),
    ('audit_ast_joint_consOFF', 0, 'joint 设 allow_cons=0（关闭 cons 通道，释放 c==6 微步装载 AST 标签）'),
]


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for ln in p.read_bytes().splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln.decode('utf-8', errors='replace')))
            except Exception:
                pass
    return out


def summarize_arm(out_dir):
    trows = read_jsonl(out_dir / 'train_log.jsonl')
    vrows = read_jsonl(out_dir / 'val_log.jsonl')
    # deduplicate val by step keeping last
    vmap = {}
    for r in vrows:
        vmap[r.get('step')] = r
    vrows = [vmap[k] for k in sorted(vmap)]
    ast_vals = [r['loss_ast'] for r in trows if (r.get('loss_ast') or 0) > 0]
    cons_vals = [r['loss_cons'] for r in trows if (r.get('loss_cons') or 0) > 0]
    done_p = out_dir / 'train_done.json'
    done = json.loads(done_p.read_text(encoding='utf-8', errors='replace')) if done_p.exists() else None
    return {
        'n_train_log_rows': len(trows),
        'last_step_logged': trows[-1].get('step') if trows else None,
        'loss_ast_logged_nonzero_count': len(ast_vals),
        'loss_ast_logged_nonzero_steps': [r['step'] for r in trows if (r.get('loss_ast') or 0) > 0],
        'loss_ast_logged_nonzero_mean': (sum(ast_vals) / len(ast_vals)) if ast_vals else None,
        'loss_ast_first_val_and_last': ([ast_vals[0], ast_vals[-1]] if ast_vals else None),
        'loss_cons_logged_nonzero_count': len(cons_vals),
        'loss_cons_logged_nonzero_mean': (sum(cons_vals) / len(cons_vals)) if cons_vals else None,
        'val_points': [
            {
                'step': r.get('step'),
                'val_lm_ce': r.get('val_lm_ce'),
                'val_lm_ce_w': r.get('val_lm_ce_w'),
                'val_top1': r.get('val_top1'),
                'ast_top1': r.get('struct_val_ast_top1'),
            }
            for r in vrows
        ],
        'train_done_exists': done_p.exists(),
        'train_done': done,
        'final_sxw_exists': (out_dir / 'ckpt' / 'final.sxw').exists(),
    }


def main():
    summary_path = ROOT / 'runs' / 'ast_ab_audit_summary.json'
    res = {
        'generated_unix': time.time(),
        'generated_local': time.strftime('%Y-%m-%d %H:%M:%S'),
        'steps_per_arm': STEPS,
        'tokens_per_arm': STEPS * 64 * 512,
        'init_sxw': COMMON_PAIRS[COMMON_PAIRS.index('init_sxw') + 1],
        'blapo_mode': 'fresh (no init_blapo_state passed -> fresh BLAPO optimizer state, version-checked 25261214)',
        'root_cause_lines': {
            'use_cons_cond': 'tools/model_train/model_train.cpp:213',
            'use_cons_ap_nullptr': 'tools/model_train/model_train.cpp:288-298',
            'n_ast_max1': 'src/propagation/sxpl4d_model.cpp:675',
            'loss_ast_div': 'src/propagation/sxpl4d_model.cpp:935',
        },
        'arms': {},
    }
    for name, allow_cons, desc in ARMS:
        out_dir = ROOT / 'runs' / name
        log_dir = ROOT / 'runs' / 'formal_suite'
        log_dir.mkdir(parents=True, exist_ok=True)
        # Clean only our own audit run directories (safe, self-created)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = out_dir / 'ckpt'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        pairs = list(COMMON_PAIRS) + [
            'out_dir', str(out_dir),
            'ckpt_dir', str(ckpt_dir),
            'log_jsonl', str(out_dir / 'train_log.jsonl'),
            'allow_cons', allow_cons,
            'run_tag', name,
        ]
        exe = str(BUILD / 'sxpl_train.exe')
        kv = m.to_kv(pairs)
        cmd = [exe] + kv
        env = m.make_env()
        log_path = log_dir / f'{name}.log'
        print(f'[AST-AB] starting {name} ({desc}) -> {log_path}', flush=True)
        t0 = time.time()
        rc_code = -999
        with open(log_path, 'w', encoding='utf-8', newline='\n') as lf:
            lf.write('CMD: ' + ' '.join(cmd) + '\n')
            lf.flush()
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
                rc_code = p.returncode
            except subprocess.TimeoutExpired:
                rc_code = -998
                lf.write('\n[AST-AB TIMEOUT]\n')
            except Exception as ex:
                rc_code = -997
                lf.write(f'\n[AST-AB EXC] {type(ex).__name__}: {ex}\n')
        dt = time.time() - t0
        s = summarize_arm(out_dir)
        s.update({'rc': rc_code, 'wall_s': round(dt, 1), 'desc': desc, 'allow_cons': allow_cons, 'log': str(log_path)})
        res['arms'][name] = s
        summary_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"[AST-AB] finished {name} rc={s['rc']} wall={dt:.1f}s "
              f"ast_log_nonzero={s['loss_ast_logged_nonzero_count']} "
              f"val_points={[(v['step'], v['ast_top1'], round(v['val_lm_ce'],4) if v['val_lm_ce'] else None) for v in s['val_points']]}", flush=True)

    # Compute factual comparison verdict from measured numbers
    a_on = res['arms']['audit_ast_joint_consON']
    a_off = res['arms']['audit_ast_joint_consOFF']
    v_on_last = a_on['val_points'][-1] if a_on['val_points'] else {}
    v_off_last = a_off['val_points'][-1] if a_off['val_points'] else {}
    ast_on = v_on_last.get('ast_top1')
    ast_off = v_off_last.get('ast_top1')
    ce_on = v_on_last.get('val_lm_ce')
    ce_off = v_off_last.get('val_lm_ce')
    verdict = {
        'consON_loss_ast_nonzero_logged_rows': a_on['loss_ast_logged_nonzero_count'],
        'consOFF_loss_ast_nonzero_logged_rows': a_off['loss_ast_logged_nonzero_count'],
        'consON_final_val_ast_top1': ast_on,
        'consOFF_final_val_ast_top1': ast_off,
        'random_7class_ast_baseline': round(1.0 / 7.0, 6),
        'consON_final_val_lm_ce': ce_on,
        'consOFF_final_val_lm_ce': ce_off,
        'ast_top1_delta_consOFF_minus_consON': (round(ast_off - ast_on, 6) if (ast_on is not None and ast_off is not None) else None),
        'lm_ce_delta_consOFF_minus_consON': (round(ce_off - ce_on, 6) if (ce_on is not None and ce_off is not None) else None),
    }
    if ast_off is not None and ast_on is not None:
        if a_off['loss_ast_logged_nonzero_count'] > 0 and a_off['loss_ast_logged_nonzero_count'] > a_on['loss_ast_logged_nonzero_count'] and ast_off > ast_on + 0.01:
            verdict['causal_conclusion'] = 'SUPPORTED: 关闭 cons 通道后 AST 训练损失真实非零回传且验证 AST top1 高于默认 consON 对照，证实默认 joint 路径 use_cons 挤占了 AST 监督。'
        elif a_off['loss_ast_logged_nonzero_count'] > 0 and a_off['loss_ast_logged_nonzero_count'] > a_on['loss_ast_logged_nonzero_count']:
            verdict['causal_conclusion'] = 'PARTIAL: 关闭 cons 通道后 AST 损失确实开始非零回传（证明标签装载根因成立），但 200 步小预算下验证 AST top1 提升幅度有限或未超过对照。'
        else:
            verdict['causal_conclusion'] = 'CHECK_LOGS: 两臂 loss_ast 计数差异异常，请查原始日志。'
    else:
        verdict['causal_conclusion'] = 'INCOMPLETE: 验证点数据不全，以已有日志为准。'
    res['comparison'] = verdict
    summary_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[AST-AB SUMMARY] ' + json.dumps(verdict, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
