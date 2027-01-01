import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\scripts')
import run_master_stage_suite as rms

ROOT = Path(r'K:\SXPL4D')
BUILD = ROOT / 'build'
SMK = ROOT / 'runs' / 'smoke_eval_infer'
SMK.mkdir(parents=True, exist_ok=True)

for exe in ['sxpl_train.exe', 'sxpl_eval.exe', 'sxpl_infer.exe', 'test_model_gates.exe']:
    p = BUILD / exe
    assert p.exists(), f'Missing {p}'

env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')

S7_CK = str(ROOT / 'runs' / 'S7_sxpl_rr1_warm_lr001' / 'ckpt' / 'final.sxw')
B6_CK = str(ROOT / 'runs' / 'B6_base_rr1_joint_lr001' / 'ckpt' / 'final.sxw')
assert Path(S7_CK).exists() and Path(B6_CK).exists()


def run_exe(exe_name, kv_pairs, log_name, timeout=300):
    kv = rms.to_kv(kv_pairs)
    log_p = SMK / log_name
    cmd = [str(BUILD / exe_name)] + kv
    t0 = time.time()
    with log_p.open('w', encoding='utf-8') as lf:
        lf.write('CMD: ' + ' '.join(cmd) + '\n')
        lf.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
    dt = time.time() - t0
    print(f'[{exe_name}] rc={p.returncode} wall={dt:.1f}s log={log_p.name}', flush=True)
    if p.returncode != 0:
        print('--- tail of log ---')
        print(log_p.read_text(encoding='utf-8', errors='ignore')[-2000:])
        raise RuntimeError(f'{exe_name} failed rc={p.returncode}')
    return dt, log_p


# 1. train 3 steps key=value check
od1 = SMK / 'train_3step'
run_exe('sxpl_train.exe', [
    'mode', 'train', 'model_kind', 'sxpl', 'out_dir', str(od1), 'B', 16, 'a', 1, 'n_chunks', 16, 'seg_chunks', 1,
    'max_steps', 3, 'warmup_steps', 1, 'min_lr_ratio', 1.0, 'lr', 0.005, 'stage_lw', 'warmup',
    'val_every', 1000, 'no_val', 1, 'ckpt_every', 1000, 'log_every', 1, 'init_sxw', S7_CK, 'seed', 20261214,
], 'train_3step.log', timeout=180)
dn = json.loads((od1 / 'train_done.json').read_text(encoding='utf-8'))
assert dn['done'] and dn['steps_run'] == 3 and dn['run_tokens'] == 3 * 16 * 512, f'bad train_done: {dn}'
print('  [OK] key=value train 3 steps verified:', dn['steps_run'], dn['run_tokens'])

# 1b. baseline model_kind=baseline honored check (2 steps)
od1b = SMK / 'train_base_2step'
_, lg1b = run_exe('sxpl_train.exe', [
    'mode', 'train', 'model_kind', 'baseline', 'out_dir', str(od1b), 'B', 8, 'a', 1, 'n_chunks', 16, 'seg_chunks', 4,
    'max_steps', 2, 'warmup_steps', 1, 'min_lr_ratio', 1.0, 'lr', 0.005, 'stage_lw', 'warmup',
    'val_every', 1000, 'no_val', 1, 'ckpt_every', 1000, 'log_every', 1, 'init_sxw', B6_CK, 'seed', 20261214,
], 'train_base_2step.log', timeout=180)
dn_b = json.loads((od1b / 'train_done.json').read_text(encoding='utf-8'))
tl_b = [json.loads(l) for l in (od1b / 'train_log.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
print('  [OK] baseline train 2 steps: run_tokens=', dn_b['run_tokens'], 'bwd_ms=', tl_b[-1]['bwd_ms'], 'fwd_ms=', tl_b[-1]['fwd_ms'])
assert dn_b['run_tokens'] == 2 * 8 * 512

# 2. sxpl_eval small SXPL
t_sx, lg_sx = run_exe('sxpl_eval.exe', [
    'model_kind', 'sxpl', 'ckpt', S7_CK, 'out_json', str(SMK / 'gates_smoke_sxpl.json'),
    'tag', 'smoke_sxpl', 'val_batches', 2, 'ood_cap_per_cell', 2, 'ood_gen_per_ability', 4,
    'ood_gen_max_new', 16, 'run_cpu_parity', 1, 'cpu_parity_nch', 1,
], 'eval_sx_smoke.log', timeout=1800)
gj_sx = json.loads((SMK / 'gates_smoke_sxpl.json').read_text(encoding='utf-8'))
print('  SXPL eval keys:', sorted(gj_sx.keys()))
print('  val:', gj_sx.get('val'))
print('  cpu_hip_parity:', gj_sx.get('cpu_hip_parity'))
gb = gj_sx.get('gate_b', {})
print('  gate_b token_by_token_bmm_count:', gb.get('token_by_token_bmm_count'), 'fixed_state_bytes:', gb.get('fixed_state_bytes_per_seq'))
gd = gj_sx.get('gate_d_ablations', {})
print('  gate_d keys:', sorted(gd.keys()) if isinstance(gd, dict) else type(gd))

# 3. sxpl_eval small Baseline
t_b, lg_b = run_exe('sxpl_eval.exe', [
    'model_kind', 'baseline', 'ckpt', B6_CK, 'out_json', str(SMK / 'gates_smoke_base.json'),
    'tag', 'smoke_base', 'val_batches', 2, 'run_cpu_parity', 0,
], 'eval_base_smoke.log', timeout=600)
gj_b = json.loads((SMK / 'gates_smoke_base.json').read_text(encoding='utf-8'))
print('  Baseline eval keys:', sorted(gj_b.keys()))
print('  Baseline val:', gj_b.get('val'), 'gate_b bmm_count:', gj_b.get('gate_b', {}).get('token_by_token_bmm_count'))

# 4. infer batch_jsonl (first 3 prompts)
ood_lines = [l for l in (ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()][:3]
in3 = SMK / 'ood_in3.jsonl'
in3.write_text('\n'.join(ood_lines) + '\n', encoding='utf-8')
for mk, ck in [('sxpl', S7_CK), ('baseline', B6_CK)]:
    outp = SMK / f'pred3_{mk}.jsonl'
    run_exe('sxpl_infer.exe', [
        'model_kind', mk, 'mode', 'batch_jsonl', 'ckpt', ck,
        'input_jsonl', str(in3), 'out_jsonl', str(outp),
        'max_new', 24, 'temp', 0, 'top_k', 1, 'stop_tok', 14,
    ], f'infer3_{mk}.log', timeout=300)
    prows = [json.loads(l) for l in outp.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert len(prows) == 3 and all('pred_raw' in r and 'id' in r for r in prows)
    print(f'  infer3 {mk} sample n_new={[r["n_new"] for r in prows]} pred0={prows[0]["pred_raw"][:80]!r}')
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', str(outp),
                    str(SMK / f'score3_{mk}.json'), f'smoke3_{mk}'], check=True, cwd=str(ROOT))

# 5. synthetic perfect scorer test on full 154 + 40
meta_ood = [json.loads(l) for l in (ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
perf_ood = SMK / 'perfect_ood_pred.jsonl'
with perf_ood.open('w', encoding='utf-8') as f:
    for m in meta_ood:
        f.write(json.dumps({'id': m['id'], 'pred_raw': '<ans>' + m['gt'] + '<end>', 'pred_clean': m['gt'], 'prefill_ms': 1.0, 'decode_ms_per_tok': 1.0, 'n_new': 5}, ensure_ascii=False) + '\n')
subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', str(perf_ood), str(SMK / 'perfect_ood_score.json'), 'perfect'], check=True, cwd=str(ROOT))
perf_s = json.loads((SMK / 'perfect_ood_score.json').read_text(encoding='utf-8'))
print('  perfect OOD top keys:', sorted(perf_s.keys()))
for k in ['overall_em', 'em_norm_exact_match', 'overall', 'six_core_mean_em']:
    if k in perf_s:
        print(f'    {k}: {perf_s[k]}')

meta_nd = [json.loads(l) for l in (ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
perf_nd = SMK / 'perfect_nd_pred.jsonl'
with perf_nd.open('w', encoding='utf-8') as f:
    for m in meta_nd:
        f.write(json.dumps({'id': m['id'], 'pred_raw': '<ans>' + m['gt'] + '<end>', 'pred_clean': m['gt'], 'prefill_ms': 1.0, 'decode_ms_per_tok': 1.0, 'n_new': 5}, ensure_ascii=False) + '\n')
subprocess.run([sys.executable, str(ROOT / 'scripts' / 'score_ood_needle.py'), 'needle', str(perf_nd), str(SMK / 'perfect_nd_score.json'), 'perfect'], check=True, cwd=str(ROOT))
perf_ns = json.loads((SMK / 'perfect_nd_score.json').read_text(encoding='utf-8'))
print('  perfect needle summary:', {k: v for k, v in perf_ns.items() if not isinstance(v, (list, dict))})

# 6. infer speed mode tiny
run_exe('sxpl_infer.exe', [
    'model_kind', 'sxpl', 'mode', 'speed', 'ckpt', S7_CK, 'speed_steps', 3, 'out_json', str(SMK / 'speed_smoke.json'),
], 'speed_smoke.log', timeout=300)
sp = json.loads((SMK / 'speed_smoke.json').read_text(encoding='utf-8'))
print('  infer speed entries:', len(sp), 'first entry keys:', sorted(sp[0].keys()) if isinstance(sp, list) and sp else sp)

print('ALL_SMOKE_PASSED')
