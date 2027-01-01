"""Run AFTER master process has finished (clean GPU) to re-run Eval_P2_100M and Eval_Base_100M
whose earlier failure was caused solely by missing eval/ output directories.
Uses exact stage definitions from run_master_stage_suite.build_stages, never touches master_suite_status.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
sys.path.insert(0, str(ROOT / 'scripts'))
import run_master_stage_suite as m

BUILD = ROOT / 'build'
SUITE_DIR = ROOT / 'runs' / 'formal_suite'
summary = {}


def ensure_paths_exist(args_list, score_cmd=None):
    # create parent dirs for out_json / out_jsonl keys
    for i in range(0, len(args_list) - 1, 2):
        if str(args_list[i]) in ('out_json', 'out_jsonl'):
            Path(str(args_list[i + 1])).parent.mkdir(parents=True, exist_ok=True)
    if score_cmd:
        # score_cmd: [script, mode, pred_jsonl, out_json, tag]
        if len(score_cmd) >= 4:
            Path(str(score_cmd[3])).parent.mkdir(parents=True, exist_ok=True)


stages = {s['name']: s for s in m.build_stages(1)}
for name in ('Eval_P2_100M', 'Eval_Base_100M'):
    st = stages[name]
    summary[name] = {'subprocs': []}
    for sp in st['subprocs']:
        ensure_paths_exist(sp['args'], sp.get('score_cmd'))
        kv = m.to_kv(sp['args'])
        cmd = [str(BUILD / sp['exe'])] + kv
        log_path = SUITE_DIR / sp['log']
        orig_tail = log_path.read_text(encoding='utf-8', errors='replace')[-2000:] if log_path.exists() else ''
        orig_mtime = log_path.stat().st_mtime if log_path.exists() else None
        t0 = time.time()
        rc_code = -999
        try:
            with log_path.open('w', encoding='utf-8') as lf:
                lf.write('CMD: ' + ' '.join(cmd) + '\n')
                lf.flush()
                p = subprocess.run(cmd, cwd=str(ROOT), env=m.make_env(), stdout=lf, stderr=subprocess.STDOUT,
                                   timeout=sp.get('timeout_s') or 3600)
            rc_code = p.returncode
        except subprocess.TimeoutExpired:
            rc_code = -998
            with log_path.open('a', encoding='utf-8') as lf:
                lf.write('\n[RECOVER TIMEOUT] subprocess timed out\n')
        except Exception as ex:
            rc_code = -997
            with log_path.open('a', encoding='utf-8') as lf:
                lf.write(f'\n[RECOVER EXC] {type(ex).__name__}: {ex}\n')
        rec = {'exe': sp['exe'], 'log': log_path.name, 'rc': rc_code, 'wall_s': round(time.time() - t0, 2), 'score_rc': None,
               'pre_recover_log_mtime': orig_mtime, 'pre_recover_log_tail': orig_tail}
        out_p = None
        for ii in range(0, len(sp['args']) - 1, 2):
            if str(sp['args'][ii]) in ('out_json', 'out_jsonl'):
                out_p = Path(str(sp['args'][ii + 1]))
                break
        rec['out_file_exists_nonempty'] = bool(out_p is not None and out_p.exists() and out_p.stat().st_size > 0)
        if rec['rc'] == 0 and sp.get('score_cmd'):
            try:
                sc = subprocess.run([sys.executable] + sp['score_cmd'], cwd=str(ROOT), env=m.make_env(),
                                    capture_output=True, text=True, timeout=300)
                rec['score_rc'] = sc.returncode
                if sc.returncode != 0:
                    rec['score_stderr'] = (sc.stderr or '')[-800:]
            except Exception as ex:
                rec['score_rc'] = -997
                rec['score_stderr'] = f'{type(ex).__name__}: {ex}'
        summary[name]['subprocs'].append(rec)
        print(f"[{name}] {sp['exe']} -> rc={rec['rc']}, score_rc={rec['score_rc']}, out_nonempty={rec['out_file_exists_nonempty']}, wall={rec['wall_s']}s", flush=True)
        out_sum = ROOT / 'runs' / 'recover_eval_p2_base_summary.json'
        out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

out_sum = ROOT / 'runs' / 'recover_eval_p2_base_summary.json'
out_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print('RECOVERY DONE ->', out_sum)
