"""Run ONLY after master process has finished (clean GPU). Sequential, no overlap.
Order:
1) recover Eval_P2_100M + Eval_Base_100M (earlier failed only due to missing eval/ directory)
2) verify expected eval JSONs from Eval_RegMix_arms / Eval_P3_final exist (rerun missing infer-only ones if needed via recover_missing_in_master.py)
3) cold LM evaluation (runs/cold_lm_eval_final/cold_lm_summary.json)
4) continuation probe (runs/continuation_final/continuation_metrics.json)
5) refresh final_metrics_bundle, gate_assessment, FINAL_REPORT_DRAFT
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
logp = ROOT / 'runs' / 'post_master_chain.log'


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with logp.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_script(name, timeout_s):
    t0 = time.time()
    log(f'START {name}')
    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')
    out_log = ROOT / 'runs' / f'post_{name}.log'
    try:
        with out_log.open('w', encoding='utf-8') as lf:
            p = subprocess.run([sys.executable, str(ROOT / 'scripts' / name)], cwd=str(ROOT), env=env,
                               stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
        log(f'END {name} rc={p.returncode} wall={time.time()-t0:.1f}s -> {out_log}')
    except subprocess.TimeoutExpired:
        log(f'TIMEOUT in {name} after {timeout_s}s -> {out_log}')
    except Exception as e:
        log(f'EXCEPTION in {name}: {e}')


if __name__ == '__main__':
    run_script('recover_eval_p2_base.py', timeout_s=10800)
    run_script('verify_and_fix_missing_evals.py', timeout_s=5400)
    run_script('run_cold_lm_eval.py', timeout_s=7200)
    run_script('continuation_probe.py', timeout_s=3600)
    run_script('ast_starvation_ab_audit.py', timeout_s=3600)
    run_script('compile_final_report_metrics.py', timeout_s=120)
    run_script('gate_abcd_assess.py', timeout_s=60)
    run_script('build_final_report.py', timeout_s=120)
    # Health check of all expected deliverable artifacts
    expected = [
        'runs/P2_sxpl_100M/eval/gates_P2_100M.json', 'runs/P5_base_100M/eval/gates_Base_100M.json',
        'runs/P3_sxpl_struct_30M/eval/gates_P3_30M.json',
        'runs/P2_sxpl_100M/eval/speed_P2_100M.json', 'runs/P5_base_100M/eval/speed_Base_100M.json',
        'runs/P3_sxpl_struct_30M/eval/speed_P3_30M.json',
        'runs/cold_lm_eval_final/cold_lm_summary.json', 'runs/continuation_final/continuation_metrics.json',
        'runs/formal_suite/p4_test_model_gates.log', 'runs/formal_suite/p4_bench_wgrad.log',
        'reports/gate_assessment.json', 'reports/FINAL_REPORT_DRAFT.md',
        'runs/ast_ab_audit_summary.json',
    ]
    for tag in ('P2_100M', 'Base_100M', 'P3_30M', 'RegMix_struct2pct', 'RegMix_struct5pct', 'RegMix_struct10pct'):
        rdir = 'P2_sxpl_100M' if tag == 'P2_100M' else ('P5_base_100M' if tag == 'Base_100M' else ('P3_sxpl_struct_30M' if tag == 'P3_30M' else tag))
        expected.append(f'runs/{rdir}/eval/ood_score_{tag}.json')
    for tag in ('P2_100M', 'Base_100M', 'P3_30M'):
        rdir = 'P2_sxpl_100M' if tag == 'P2_100M' else ('P5_base_100M' if tag == 'Base_100M' else 'P3_sxpl_struct_30M')
        expected.append(f'runs/{rdir}/eval/needle_score_{tag}.json')
    missing = [p for p in expected if not (ROOT / p).exists() or (ROOT / p).stat().st_size == 0]
    (ROOT / 'runs' / 'post_chain_health.json').write_text(json.dumps({'missing': missing, 'total_checked': len(expected)}, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'HEALTH CHECK: missing={missing}')
    log('ALL_POST_MASTER_CHAIN_DONE')
