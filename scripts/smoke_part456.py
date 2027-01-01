import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\scripts')
import run_master_stage_suite as rms

ROOT = Path(r'K:\SXPL4D')
BUILD = ROOT / 'build'
SMK = ROOT / 'runs' / 'smoke_eval_infer'
import os
env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')

S7_CK = str(ROOT / 'runs' / 'S7_sxpl_rr1_warm_lr001' / 'ckpt' / 'final.sxw')
B6_CK = str(ROOT / 'runs' / 'B6_base_rr1_joint_lr001' / 'ckpt' / 'final.sxw')

def run_exe(exe_name, kv_pairs, log_name, timeout=600):
    cmd = [str(BUILD / exe_name)] + rms.to_kv(kv_pairs)
    log_p = SMK / log_name
    t0 = time.time()
    with log_p.open('w', encoding='utf-8') as lf:
        lf.write('CMD: ' + ' '.join(cmd) + '\n')
        lf.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
    dt = time.time() - t0
    print(f'[{exe_name}] rc={p.returncode} wall={dt:.1f}s log={log_p.name}', flush=True)
    if p.returncode != 0:
        print(log_p.read_text(encoding='utf-8', errors='ignore')[-1500:])
        raise RuntimeError(f'{exe_name} rc={p.returncode}')
    return log_p

ood_lines = [l for l in (ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:3]
in3 = SMK / 'ood_in3.jsonl'
in3.write_text('\n'.join(ood_lines) + '\n', encoding='utf-8')
for mk, ck in [('sxpl', S7_CK), ('baseline', B6_CK)]:
    outp = SMK / f'pred3_{mk}.jsonl'
    run_exe('sxpl_infer.exe', [
        'model_kind', mk, 'mode', 'batch_jsonl', 'ckpt', ck,
        'input_jsonl', str(in3), 'out_jsonl', str(outp),
        'max_new', 24, 'temp', 0, 'top_k', 1, 'stop_tok', 14,
    ], f'infer3_{mk}.log')
    prows = [json.loads(l) for l in outp.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(prows) == 3 and all('pred_raw' in r and 'id' in r for r in prows)
    print(f'  infer3 {mk} n_new={[r["n_new"] for r in prows]} pred0={prows[0]["pred_raw"][:60]!r}')
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', str(outp),
                    str(SMK / f'score3_{mk}.json'), f'smoke3_{mk}'], check=True, cwd=str(ROOT))

meta_ood = [json.loads(l) for l in (ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
perf_ood = SMK / 'perfect_ood_pred.jsonl'
with perf_ood.open('w', encoding='utf-8') as f:
    for m in meta_ood:
        f.write(json.dumps({'id': m['id'], 'pred_raw': '<ans>' + m['gt'] + '<end>', 'pred_clean': m['gt'], 'prefill_ms': 1.0, 'decode_ms_per_tok': 1.0, 'n_new': 5}, ensure_ascii=False) + '\n')
subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', str(perf_ood), str(SMK / 'perfect_ood_score.json'), 'perfect'], check=True, cwd=str(ROOT))
perf_s = json.loads((SMK / 'perfect_ood_score.json').read_text(encoding='utf-8'))
print('perfect OOD non-list keys:', {k: v for k, v in perf_s.items() if not isinstance(v, (list,)) and k not in ('by_ability', 'by_source', 'examples')})

meta_nd = [json.loads(l) for l in (ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
perf_nd = SMK / 'perfect_nd_pred.jsonl'
with perf_nd.open('w', encoding='utf-8') as f:
    for m in meta_nd:
        f.write(json.dumps({'id': m['id'], 'pred_raw': '<ans>' + m['password'] + '<end>', 'pred_clean': m['password'], 'prefill_ms': 1.0, 'decode_ms_per_tok': 1.0, 'n_new': 5}, ensure_ascii=False) + '\n')
subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'needle', str(perf_nd), str(SMK / 'perfect_nd_score.json'), 'perfect'], check=True, cwd=str(ROOT))
perf_ns = json.loads((SMK / 'perfect_nd_score.json').read_text(encoding='utf-8'))
print('perfect needle summary:', {k: v for k, v in perf_ns.items() if not isinstance(v, (list, dict))})

for mk, ck in [('sxpl', S7_CK), ('baseline', B6_CK)]:
    log_sp = run_exe('sxpl_infer.exe', [
        'model_kind', mk, 'mode', 'speed', 'ckpt', ck, 'speed_steps', 10, 'out_json', str(SMK / f'speed_{mk}.json'),
    ], f'speed_{mk}.log')
    sp = json.loads((SMK / f'speed_{mk}.json').read_text(encoding='utf-8'))
    print(f'  speed {mk}: type={type(sp).__name__} sample={str(sp)[:300]}')
    print('  speed log tail:', log_sp.read_text(encoding='utf-8', errors='ignore')[-400:])

print('PART456_ALL_PASSED')

# Extra: baseline sxpl_eval with skip_speed_bench=1
run_exe('sxpl_eval.exe', [
    'model_kind', 'baseline', 'ckpt', B6_CK, 'out_json', str(SMK / 'gates_smoke_base_nospeed.json'),
    'tag', 'smoke_base_ns', 'val_batches', 2, 'run_cpu_parity', 0, 'skip_speed_bench', 1,
], 'eval_base_smoke_ns.log', timeout=600)
gb = json.loads((SMK / 'gates_smoke_base_nospeed.json').read_text(encoding='utf-8'))
print('baseline skip_speed_bench keys:', sorted(gb.keys()), 'bmm count:', gb.get('gate_b', {}).get('token_by_token_bmm_count'))
print('BASE_NOSPEED_OK')

