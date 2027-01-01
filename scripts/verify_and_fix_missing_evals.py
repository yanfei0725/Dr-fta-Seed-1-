"""Safety net run on clean GPU after master finishes (and after recover_eval_p2_base.py).
Checks whether any eval artifacts expected from master stages are missing despite pre-created dirs,
and re-runs only the missing subprocs in that stage (sequentially). Never touches master_suite_status.json.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
sys.path.insert(0, str(ROOT / 'scripts'))
import run_master_stage_suite as m

BUILD = ROOT / 'build'
SUITE_DIR = ROOT / 'runs' / 'formal_suite'


def expected_outputs(sp):
    outs = []
    for i in range(0, len(sp['args']) - 1, 2):
        if str(sp['args'][i]) in ('out_json', 'out_jsonl'):
            outs.append(Path(str(sp['args'][i + 1])))
    sc = sp.get('score_cmd')
    if sc and len(sc) >= 4:
        outs.append(Path(str(sc[3])))
    return outs


stages = {s['name']: s for s in m.build_stages(1)}
report = []
for name in ('Eval_RegMix_arms', 'Eval_P3_final', 'P4_gates_microbench'):
    st = stages[name]
    for sp in st['subprocs']:
        outs = expected_outputs(sp)
        if outs and all(p.exists() and p.stat().st_size > 0 for p in outs):
            report.append({'stage': name, 'exe': sp['exe'], 'status': 'ALREADY_OK'})
            continue
        if not outs and sp.get('log') and (SUITE_DIR / sp['log']).exists() and (SUITE_DIR / sp['log']).stat().st_size > 100:
            report.append({'stage': name, 'exe': sp['exe'], 'status': 'LOG_EXISTS_ASSUMED_OK'})
            continue
        for i in range(0, len(sp['args']) - 1, 2):
            if str(sp['args'][i]) in ('out_json', 'out_jsonl'):
                Path(str(sp['args'][i + 1])).parent.mkdir(parents=True, exist_ok=True)
        sc = sp.get('score_cmd')
        if sc and len(sc) >= 4:
            Path(str(sc[3])).parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(BUILD / sp['exe'])] + m.to_kv(sp['args'])
        log_path = SUITE_DIR / sp['log']
        rc_code, src = -999, None
        try:
            with log_path.open('w', encoding='utf-8') as lf:
                lf.write('CMD: ' + ' '.join(cmd) + '\n')
                lf.flush()
                p = subprocess.run(cmd, cwd=str(ROOT), env=m.make_env(), stdout=lf, stderr=subprocess.STDOUT,
                                   timeout=sp.get('timeout_s') or 3600)
            rc_code = p.returncode
        except Exception as ex:
            rc_code = -998
            report.append({'stage': name, 'exe': sp['exe'], 'status': 'RERAN_EXC', 'error': f'{type(ex).__name__}: {ex}'})
            (ROOT / 'runs' / 'verify_fix_missing_evals.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            continue
        if rc_code == 0 and sc:
            try:
                sres = subprocess.run([sys.executable] + sc, cwd=str(ROOT), env=m.make_env(), capture_output=True, text=True, timeout=300)
                src = sres.returncode
            except Exception as ex:
                src = -998
        report.append({'stage': name, 'exe': sp['exe'], 'status': 'RERAN', 'rc': rc_code, 'score_rc': src})
        (ROOT / 'runs' / 'verify_fix_missing_evals.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[{name}] reran {sp["exe"]} rc={rc_code} score_rc={src}', flush=True)

(ROOT / 'runs' / 'verify_fix_missing_evals.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('VERIFY/FIX DONE')
