"""SXPL-4D Master Stage Suite Orchestrator (P2 / P5 / RegMix / P3 / P4 / Gate A-D).
Detached background Python process. Pure BLAPO (never touches any ADA-family optimizer).
Writes K:\\SXPL4D\\runs\\master_suite_status.json atomically every 5 seconds for reporter & user.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
BUILD = ROOT / 'build'
RUNS = ROOT / 'runs'
SUITE_DIR = RUNS / 'formal_suite'
SUITE_DIR.mkdir(parents=True, exist_ok=True)
STATUS_JSON = RUNS / 'master_suite_status.json'
EVENTS_JSONL = SUITE_DIR / 'events.jsonl'

STAGE_TIMEOUT_S = {
    'train': 3 * 3600,
    'eval': 3600,
    'infer': 3600,
    'bench': 1800,
}

STATE = {
    'pid': os.getpid(),
    'started_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'state': 'RUNNING',
    'current_stage': None,
    'stages_total': 0,
    'stages_done': 0,
    'stages': [],
    'formal_token_accounting': {
        'note': '正式阶段独立统计互不混加；20 亿 Token 是用户指定的目标混合配比规模，不是已训练 Token 数；诊断实验 Token 不计入正式预训练。',
        'P2_sxpl_formal_pretrain_tokens': 0,
        'P3_sxpl_structural_tokens': 0,
        'P5_baseline_tokens': 0,
        'RegMix_total_tokens': 0,
    },
    'speed_alerts': [],
    'train_live': {},
}
LOCK = threading.Lock()


def log_event(kind, msg, extra=None):
    rec = {'ts': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'kind': kind, 'msg': msg}
    if extra is not None:
        rec['extra'] = extra
    with LOCK:
        with EVENTS_JSONL.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if kind in ('SPEED_ALERT', 'STALL_ALERT', 'STAGE_FAIL'):
            STATE['speed_alerts'].append(rec)
            STATE['speed_alerts'] = STATE['speed_alerts'][-40:]


def make_env():
    env = dict(os.environ)
    env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')
    env.pop('SXPL_LOGIT_SCALE', None)  # ensure default 1.0
    env['PYTHONUNBUFFERED'] = '1'
    return env


def fresh_train_out_dir(name):
    d = RUNS / name
    if d.exists() and (d / 'train_log.jsonl').exists():
        bak = RUNS / (name + '_bak_' + datetime.now().strftime('%H%M%S'))
        shutil.move(str(d), str(bak))
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_last_jsonl_line(p):
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        with p.open('rb') as f:
            f.seek(0, 2)
            sz = f.tell()
            f.seek(max(0, sz - 8000))
            data = f.read().decode('utf-8', errors='ignore')
        lines = [l for l in data.strip().split('\n') if l.strip()]
        for l in reversed(lines):
            try:
                return json.loads(l)
            except Exception:
                continue
    except Exception:
        pass
    return None


def to_kv(args_list):
    """Convert flat ['k', v, 'k2', v2] CLI args into KVArgs 'k=v' tokens required by all C++ tools."""
    if len(args_list) % 2 != 0:
        raise ValueError(f"Odd number of CLI args (cannot pair into key=value): {args_list}")
    out = []
    for i in range(0, len(args_list), 2):
        k = str(args_list[i])
        if '=' in k:
            raise ValueError(f"Expected bare key at pos {i}, got {k!r}")
        out.append(f"{k}={args_list[i+1]}")
    return out


class Runner:
    def __init__(self, stage):
        self.stage = stage
        self.proc = None
        self.last_alert_key = None

    def run_subprocess(self, exe_name, args_list, log_name, kind='infer', timeout_s=None):
        exe = str(BUILD / exe_name)
        kv_args = to_kv(args_list)
        log_path = SUITE_DIR / log_name
        timeout_s = timeout_s or STAGE_TIMEOUT_S.get(kind, 3600)
        full_cmd = [exe] + kv_args
        log_event('SUBPROC_START', f'{self.stage["name"]}: {exe_name} {len(kv_args)} kv args -> {kv_args[:4]}')
        t0 = time.time()
        with log_path.open('w', encoding='utf-8') as lf:
            lf.write('CMD: ' + ' '.join(full_cmd) + '\n')
            lf.flush()
            self.proc = subprocess.Popen(
                full_cmd,
                cwd=str(ROOT), env=make_env(), stdout=lf, stderr=subprocess.STDOUT,
            )
            with LOCK:
                self.stage['current_pid'] = self.proc.pid
            # poll with timeout & heartbeat updates
            while True:
                rc = self.proc.poll()
                if rc is not None:
                    break
                if time.time() - t0 > timeout_s:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                    log_event('SUBPROC_TIMEOUT', f'{exe_name} exceeded {timeout_s}s, killed child PID {self.proc.pid}')
                    return -999
                time.sleep(3)
        dt = time.time() - t0
        self.stage['current_pid'] = None
        log_event('SUBPROC_END', f'{exe_name} rc={rc} wall={dt:.1f}s log={log_path.name}', {'rc': rc, 'wall_s': round(dt, 1)})
        return rc

    def run_train(self):
        st = self.stage
        out_dir = fresh_train_out_dir(st['name'])
        st['out_dir'] = str(out_dir)
        cmd = [
            'mode', 'train',
            'out_dir', str(out_dir),
            'run_tag', st['name'],
            'max_steps', st['max_steps'],
            'start_step', st.get('start_step', 1),
            'B', st['B'], 'a', st['a'],
            'n_chunks', 16, 'seg_chunks', st['seg_chunks'],
            'stage_lw', st['stage_lw'],
            'lr', st['lr'], 'warmup_steps', st['warmup_steps'], 'min_lr_ratio', st.get('min_lr_ratio', 1.0), 'decay', st.get('decay', 'cosine'),
            'bucket_persist', st['bucket_persist'],
            'allow_cons', st.get('allow_cons', 0),
            'struct_mult', st.get('struct_mult', 1.0),
            'val_every', st['val_every'], 'val_batches', 20,
            'ckpt_every', st['ckpt_every'], 'log_every', 15,
            'seed', st.get('seed', 20261214),
            'ref_tok_s', st['ref_tok_s'],
        ]
        if st.get('model_kind') == 'baseline':
            cmd += ['model_kind', 'baseline']
        if st.get('init_sxw'):
            cmd += ['init_sxw', st['init_sxw']]
        if st.get('init_blapo_state'):
            cmd += ['init_blapo_state', st['init_blapo_state']]
        kv_cmd = to_kv(cmd)
        full_cmd = [str(BUILD / 'sxpl_train.exe')] + kv_cmd
        log_path = SUITE_DIR / (st['name'] + '.console.log')
        log_event('STAGE_START', f"{st['name']} ({st['role']}) max_steps={st['max_steps']} B={st['B']} a={st['a']} model_kind={st.get('model_kind', 'sxpl')}")
        t0 = time.time()
        with log_path.open('w', encoding='utf-8') as lf:
            lf.write('CMD: ' + ' '.join(full_cmd) + '\n')
            lf.flush()
            self.proc = subprocess.Popen(
                full_cmd,
                cwd=str(ROOT), env=make_env(), stdout=lf, stderr=subprocess.STDOUT,
            )
            st['pid'] = self.proc.pid
            timeout_s = st.get('timeout_s', 3 * 3600)
            recent_tps = []
            while True:
                rc = self.proc.poll()
                # update live training telemetry every 5s
                last = read_last_jsonl_line(out_dir / 'train_log.jsonl')
                vlast = read_last_jsonl_line(out_dir / 'val_log.jsonl')
                live = {}
                if last:
                    live = {
                        'step': last.get('step'), 'max_steps': st['max_steps'],
                        'run_tokens': last.get('run_tokens'), 'loss_lm_win': last.get('loss_lm_win'),
                        'top1_lm': last.get('top1_lm'), 'wall_tokens_per_s': last.get('wall_tokens_per_s'),
                        'blapo_ms': last.get('blapo_ms'), 'vram_used_gb': last.get('vram_used_gb'),
                        'nan_skips': last.get('nan_skips'), 'elapsed_s': last.get('elapsed_s'), 'eta_s': last.get('eta_s'),
                    }
                    tps = last.get('wall_tokens_per_s') or 0
                    step_v = last.get('step') or 0
                    if step_v >= 30 and tps > 0:
                        recent_tps.append(tps)
                        recent_tps = recent_tps[-4:]
                        thresh = 45000 if st.get('model_kind') == 'baseline' else 11000
                        if len(recent_tps) == 4 and all(x < thresh for x in recent_tps):
                            key = f"{st['name']}_low_tps_{step_v // 60}"
                            if key != self.last_alert_key:
                                self.last_alert_key = key
                                log_event('SPEED_ALERT', f"{st['name']} wall tok/s 连续 4 次低于 {thresh}: {recent_tps} (step {step_v})")
                if vlast:
                    live['last_val_lm_ce'] = vlast.get('val_lm_ce')
                    live['last_val_lm_ce_w'] = vlast.get('val_lm_ce_w')
                    live['last_val_ce_zh'] = vlast.get('val_ce_zh')
                    live['last_val_ce_en'] = vlast.get('val_ce_en')
                    live['last_val_ce_other'] = vlast.get('val_ce_other')
                    live['last_val_ppl'] = vlast.get('val_ppl')
                    live['last_val_top1'] = vlast.get('val_top1')
                    live['last_struct_ast_top1'] = vlast.get('struct_val_ast_top1')
                # stall detection: train_log mtime older than 360s while process alive
                tl = out_dir / 'train_log.jsonl'
                if tl.exists():
                    age = time.time() - tl.stat().st_mtime
                    if age > 360:
                        key = f"{st['name']}_stall_{int(time.time()) // 300}"
                        if key != self.last_alert_key:
                            self.last_alert_key = key
                            log_event('STALL_ALERT', f"{st['name']} 进程存活但 train_log.jsonl 已 {age:.0f}s 未更新 (step {live.get('step')})")
                with LOCK:
                    STATE['train_live'] = live
                if rc is not None:
                    break
                if time.time() - t0 > timeout_s:
                    self.proc.kill()
                    log_event('STAGE_TIMEOUT', f"{st['name']} exceeded timeout {timeout_s}s")
                    return False
                time.sleep(5)

        st['wall_s'] = round(time.time() - t0, 1)
        st['exit_code'] = rc
        st['current_pid'] = None
        dn = out_dir / 'train_done.json'
        done_obj = None
        if dn.exists():
            try:
                done_obj = json.loads(dn.read_text(encoding='utf-8'))
            except Exception:
                pass
        if done_obj and st.get('role') in ('P5_BASE', 'P2', 'P3', 'REGMIX'):
            # read exact run tokens from done file or max_steps*per_step
            rt = done_obj.get('run_tokens') or (st['max_steps'] * st['B'] * 32 * 16 * st['a'])
            with LOCK:
                if st['role'] == 'P5_BASE':
                    STATE['formal_token_accounting']['P5_baseline_tokens'] += int(rt)
                elif st['role'] == 'P2':
                    STATE['formal_token_accounting']['P2_sxpl_formal_pretrain_tokens'] += int(rt)
                elif st['role'] == 'P3':
                    STATE['formal_token_accounting']['P3_sxpl_structural_tokens'] += int(rt)
                elif st['role'] == 'REGMIX':
                    STATE['formal_token_accounting']['RegMix_total_tokens'] += int(rt)
        st['tokens_trained'] = (done_obj or {}).get('run_tokens', st['max_steps'] * st['B'] * 512 * st['a'])
        # include last val summary in stage summary for quick reporting
        vl = out_dir / 'val_log.jsonl'
        vals = []
        if vl.exists():
            for line in vl.read_text(encoding='utf-8').splitlines():
                try:
                    vals.append(json.loads(line))
                except Exception:
                    pass
        st['val_curve'] = [{'step': v.get('step'), 'val_lm_ce': v.get('val_lm_ce'), 'val_lm_ce_w': v.get('val_lm_ce_w'), 'val_ce_zh': v.get('val_ce_zh'), 'val_ce_en': v.get('val_ce_en'), 'val_ce_other': v.get('val_ce_other'), 'val_ppl': v.get('val_ppl'), 'ast_top1': v.get('struct_val_ast_top1')} for v in vals[-8:]]
        ok = (rc == 0 and done_obj is not None)
        st['status'] = 'DONE' if ok else 'FAILED'
        log_event('STAGE_DONE' if ok else 'STAGE_FAIL', f"{st['name']} exit={rc} wall={st['wall_s']:.1f}s tokens={st.get('tokens_trained')} final_val={st['val_curve'][-1] if st['val_curve'] else None}")
        return ok

    def run_job(self):
        st = self.stage
        st['status'] = 'RUNNING'
        st['start_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        t0 = time.time()
        ok = True
        try:
            if st['type'] == 'train':
                ok = self.run_train()
            else:
                for sub in st['subprocs']:
                    rc = self.run_subprocess(sub['exe'], sub['args'], sub['log'], kind=sub.get('kind', 'infer'), timeout_s=sub.get('timeout_s'))
                    if rc != 0:
                        log_event('SUBPROC_FAIL', f"{st['name']} subproc {sub['exe']} exited {rc}")
                        ok = False
                        if sub.get('critical', False):
                            break
                    else:
                        if sub.get('score_cmd'):
                            rc2 = subprocess.run([sys.executable] + sub['score_cmd'], cwd=str(ROOT), env=make_env(), timeout=120).returncode
                            log_event('SCORE_DONE' if rc2 == 0 else 'SCORE_FAIL', f"{st['name']} score rc={rc2}")
        except Exception as e:
            log_event('STAGE_EXCEPTION', f"{st['name']} exception: {e}")
            ok = False
        st['wall_s'] = round(time.time() - t0, 1)
        st['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        if st['status'] != 'FAILED':
            st['status'] = 'DONE' if ok else 'FAILED'
        return st['status'] == 'DONE'


def heartbeat_loop():
    tmp = str(STATUS_JSON) + '.tmp'
    while True:
        try:
            with LOCK:
                payload = dict(STATE)
                payload['updated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                payload['updated_epoch'] = time.time()
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, STATUS_JSON)
        except Exception:
            pass
        time.sleep(5)


def build_stages(p2_bp):
    """Construct ordered suite stages given chosen SXPL bucket_persist."""
    S = []
    base_bp = 4 * p2_bp

    # ---- 1. P5 Baseline 100M (same 64-row blocks, B=16 a=4 bp=4*p2_bp) ----
    S.append({
        'name': 'P5_base_100M', 'type': 'train', 'model_kind': 'baseline', 'role': 'P5_BASE',
        'desc': 'P5 同数据同 Token 数基线（Transformer 44.81M，纯 BLAPO，warmup 纯 LM，100.04M Token）',
        'B': 16, 'a': 4, 'seg_chunks': 16, 'bucket_persist': base_bp,
        'stage_lw': 'warmup', 'lr': 0.01, 'warmup_steps': 20, 'max_steps': 3052,
        'allow_cons': 0, 'struct_mult': 1.0, 'val_every': 150, 'ckpt_every': 600,
        'ref_tok_s': 110000, 'timeout_s': 5400,
    })

    # ---- 2. Formal P2 SXPL 100M pretraining ----
    S.append({
        'name': 'P2_sxpl_100M', 'type': 'train', 'model_kind': 'sxpl', 'role': 'P2',
        'desc': '正式 P2 基础语言预训练（SXPL-4D 44.20M，纯 BLAPO，warmup 纯 LM，100.04M Token，55/40/5 与 30/20/15/10/10/10/5 配比）',
        'B': 64, 'a': 1, 'seg_chunks': 1, 'bucket_persist': p2_bp,
        'stage_lw': 'warmup', 'lr': 0.01, 'warmup_steps': 20, 'max_steps': 3052,
        'allow_cons': 0, 'struct_mult': 1.0, 'val_every': 150, 'ckpt_every': 300,
        'ref_tok_s': 23000, 'timeout_s': 7200,
    })

    p2_ck = str(RUNS / 'P2_sxpl_100M' / 'ckpt' / 'final.sxw')
    base_ck = str(RUNS / 'P5_base_100M' / 'ckpt' / 'final.sxw')
    ood_in = str(ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.jsonl')
    needle_in = str(ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.jsonl')

    def infer_ood_subs(tag, model_kind, ckpt, out_dir):
        od = str(out_dir)
        pred_ood = od + f'/ood_pred_{tag}.jsonl'
        pred_nd = od + f'/needle_pred_{tag}.jsonl'
        return [
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': f'infer_ood_{tag}.log', 'args': [
                'model_kind', model_kind, 'mode', 'batch_jsonl', 'ckpt', ckpt,
                'input_jsonl', ood_in, 'out_jsonl', pred_ood, 'max_new', 40, 'temp', 0, 'top_k', 1, 'stop_tok', 14,
            ], 'score_cmd': [str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', pred_ood, od + f'/ood_score_{tag}.json', tag]},
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': f'infer_needle_{tag}.log', 'args': [
                'model_kind', model_kind, 'mode', 'batch_jsonl', 'ckpt', ckpt,
                'input_jsonl', needle_in, 'out_jsonl', pred_nd, 'max_new', 24, 'temp', 0, 'top_k', 1, 'stop_tok', 14,
            ], 'score_cmd': [str(ROOT / 'scripts' / 'score_ood_needle.py'), 'needle', pred_nd, od + f'/needle_score_{tag}.json', tag]},
        ]

    # ---- 3. Eval P2 SXPL ----
    od_p2 = RUNS / 'P2_sxpl_100M' / 'eval'
    S.append({
        'name': 'Eval_P2_100M', 'type': 'eval_group', 'role': 'EVAL', 'depends_on': 'P2_sxpl_100M',
        'desc': 'P2 100M 检查点的 Gate A/B/C/D、CPU/HIP 一致性、严格 OOD、2K needle、推理速度与 OOD 开环评测',
        'subprocs': [
            {'exe': 'sxpl_eval.exe', 'kind': 'eval', 'timeout_s': 5400, 'log': 'eval_P2_100M.log', 'args': [
                'model_kind', 'sxpl', 'ckpt', p2_ck, 'out_json', str(od_p2 / 'gates_P2_100M.json'),
                'tag', 'P2_100M', 'val_batches', 20, 'ood_cap_per_cell', 24, 'ood_gen_per_ability', 20,
                'ood_gen_max_new', 40, 'run_cpu_parity', 1, 'cpu_parity_nch', 1,
            ]},
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': 'speed_P2_100M.log', 'args': [
                'model_kind', 'sxpl', 'mode', 'speed', 'ckpt', p2_ck,
                'speed_steps', 25, 'out_json', str(od_p2 / 'speed_P2_100M.json'),
            ]},
        ] + infer_ood_subs('P2_100M', 'sxpl', p2_ck, od_p2),
    })

    # ---- 4. Eval Baseline 100M ----
    od_b = RUNS / 'P5_base_100M' / 'eval'
    S.append({
        'name': 'Eval_Base_100M', 'type': 'eval_group', 'role': 'EVAL', 'depends_on': 'P5_base_100M',
        'desc': 'P5 基线 100M 检查点的验证 PPL、Gate B/speed 与相同 OOD/needle prompt 开环对比',
        'subprocs': [
            {'exe': 'sxpl_eval.exe', 'kind': 'eval', 'timeout_s': 1800, 'log': 'eval_Base_100M.log', 'args': [
                'model_kind', 'baseline', 'ckpt', base_ck, 'out_json', str(od_b / 'gates_Base_100M.json'),
                'tag', 'Base_100M', 'val_batches', 20, 'run_cpu_parity', 0, 'skip_speed_bench', 1,
            ]},
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': 'speed_Base_100M.log', 'args': [
                'model_kind', 'baseline', 'mode', 'speed', 'ckpt', base_ck,
                'speed_steps', 25, 'out_json', str(od_b / 'speed_Base_100M.json'),
            ]},
        ] + infer_ood_subs('Base_100M', 'baseline', base_ck, od_b),
    })

    # ---- 5-7. RegMix 3 arms from common P2-100M checkpoint (fresh BLAPO, joint aux on, only struct_mult varies) ----
    reg_arms = [
        ('RegMix_struct2pct', 0.387755, '2% 目标结构化质量份额（其余 6 类相对比例不变）'),
        ('RegMix_struct5pct', 1.0, '5% 基准结构化质量份额（用户指定初始配比）'),
        ('RegMix_struct10pct', 2.111111, '10% 目标结构化质量份额（其余 6 类相对比例不变）'),
    ]
    for rname, smult, rdesc in reg_arms:
        S.append({
            'name': rname, 'type': 'train', 'model_kind': 'sxpl', 'role': 'REGMIX',
            'desc': f'RegMix 配比消融（共同 P2-100M 起点、全新 BLAPO、joint 权重、同 seed）：{rdesc}，14.75M Token',
            'B': 64, 'a': 1, 'seg_chunks': 1, 'bucket_persist': p2_bp,
            'stage_lw': 'joint', 'lr': 0.01, 'warmup_steps': 10, 'max_steps': 450,
            'allow_cons': 1, 'struct_mult': smult, 'val_every': 150, 'ckpt_every': 450,
            'init_sxw': p2_ck, 'ref_tok_s': 23000, 'timeout_s': 3600, 'depends_on': 'P2_sxpl_100M',
        })

    # RegMix OOD open-loop comparison
    rm_subs = []
    for rname, smult, _ in reg_arms:
        rck = str(RUNS / rname / 'ckpt' / 'final.sxw')
        rdir = RUNS / rname / 'eval'
        rm_subs.extend([
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': f'infer_ood_{rname}.log', 'args': [
                'model_kind', 'sxpl', 'mode', 'batch_jsonl', 'ckpt', rck,
                'input_jsonl', ood_in, 'out_jsonl', str(rdir / f'ood_pred_{rname}.jsonl'), 'max_new', 40, 'temp', 0, 'top_k', 1, 'stop_tok', 14,
            ], 'score_cmd': [str(ROOT / 'scripts' / 'score_ood_needle.py'), 'ood', str(rdir / f'ood_pred_{rname}.jsonl'),
                             str(rdir / f'ood_score_{rname}.json'), rname]},
        ])
    S.append({
        'name': 'Eval_RegMix_arms', 'type': 'eval_group', 'role': 'EVAL',
        'depends_on': ['RegMix_struct2pct', 'RegMix_struct5pct', 'RegMix_struct10pct'],
        'desc': 'RegMix 三臂（2%/5%/10% 结构化份额）在同一固定 OOD prompt 集上的开环能力对比',
        'subprocs': rm_subs,
    })

    # ---- 8. P3 Structural capability training (30M tokens from P2-100M, joint weights) ----
    S.append({
        'name': 'P3_sxpl_struct_30M', 'type': 'train', 'model_kind': 'sxpl', 'role': 'P3',
        'desc': '正式 P3 结构能力训练（在 P2-100M 基础上续训 BLAPO 状态，加入 AST/一致性/恢复辅助目标 joint，30.0M Token）',
        'B': 64, 'a': 1, 'seg_chunks': 1, 'bucket_persist': p2_bp,
        'stage_lw': 'joint', 'lr': 0.005, 'warmup_steps': 10, 'max_steps': 915,
        'allow_cons': 1, 'struct_mult': 1.0, 'val_every': 75, 'ckpt_every': 150,
        'init_sxw': p2_ck, 'init_blapo_state': str(RUNS / 'P2_sxpl_100M' / 'ckpt' / 'final.blapo'),
        'ref_tok_s': 23000, 'timeout_s': 5400, 'depends_on': 'P2_sxpl_100M',
    })

    # ---- 9. Final P3 full evaluation ----
    p3_ck = str(RUNS / 'P3_sxpl_struct_30M' / 'ckpt' / 'final.sxw')
    od_p3 = RUNS / 'P3_sxpl_struct_30M' / 'eval'
    S.append({
        'name': 'Eval_P3_final', 'type': 'eval_group', 'role': 'EVAL', 'depends_on': 'P3_sxpl_struct_30M',
        'desc': 'P3 结构训练后终验：Gate A/B/C/D、CPU/HIP parity、OOD 教师强制与 OOD/AGE 消融、开环 OOD、2K 检索、速度',
        'subprocs': [
            {'exe': 'sxpl_eval.exe', 'kind': 'eval', 'timeout_s': 5400, 'log': 'eval_P3_final.log', 'args': [
                'model_kind', 'sxpl', 'ckpt', p3_ck, 'out_json', str(od_p3 / 'gates_P3_30M.json'),
                'tag', 'P3_30M', 'val_batches', 20, 'ood_cap_per_cell', 24, 'ood_gen_per_ability', 40,
                'ood_gen_max_new', 40, 'run_cpu_parity', 1, 'cpu_parity_nch', 1,
            ]},
            {'exe': 'sxpl_infer.exe', 'kind': 'infer', 'log': 'speed_P3_final.log', 'args': [
                'model_kind', 'sxpl', 'mode', 'speed', 'ckpt', p3_ck,
                'speed_steps', 30, 'out_json', str(od_p3 / 'speed_P3_30M.json'),
            ]},
        ] + infer_ood_subs('P3_30M', 'sxpl', p3_ck, od_p3),
    })

    # ---- 10. P4 operator / module microbenchmarks ----
    S.append({
        'name': 'P4_gates_microbench', 'type': 'eval_group', 'role': 'P4',
        'desc': 'P4 算子微基准与模块前反向耗时分解（test_model_gates + bench_wgrad 融合 vs 未融合 GEMM 基线）',
        'subprocs': [
            {'exe': 'test_model_gates.exe', 'kind': 'bench', 'timeout_s': 900, 'log': 'p4_test_model_gates.log', 'args': []},
            {'exe': 'bench_wgrad.exe', 'kind': 'bench', 'timeout_s': 900, 'log': 'p4_bench_wgrad.log', 'args': []},
        ],
    })
    # ---- Optional whitelisted hyperparameter overrides from validated LR sweep ----
    ov_path = RUNS / 'chosen_master_hparams.json'
    if ov_path.exists():
        ov = json.loads(ov_path.read_text(encoding='utf-8'))
        allowed = {'lr', 'min_lr_ratio', 'decay', 'warmup_steps'}
        for st in S:
            upd = ov.get(st['name'])
            if upd:
                for k, v in upd.items():
                    if k not in allowed:
                        raise ValueError(f"Disallowed override key {k} for {st['name']}")
                st.update({k: upd[k] for k in upd if k in allowed})
                st['desc'] = (st.get('desc', '') + f" [实际校准超参: lr={st['lr']}, min_lr_ratio={st.get('min_lr_ratio')}, decay={st.get('decay')}, warmup_steps={st['warmup_steps']}]")
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p2-bp', type=int, default=1, help='Chosen bucket_persist for SXPL formal runs')
    ap.add_argument('--only', type=str, default='', help='Optional comma-separated stage names subset (for debugging/partial runs)')
    args = ap.parse_args()

    stages = build_stages(args.p2_bp)
    if args.only:
        keep = set(args.only.split(','))
        stages = [s for s in stages if s['name'] in keep]
    for s in stages:
        s['status'] = 'PENDING'
        s['out_dir'] = str(RUNS / s['name']) if s['type'] == 'train' else ''
    with LOCK:
        STATE['stages'] = stages
        STATE['stages_total'] = len(stages)
        STATE['stages_done'] = 0

    th = threading.Thread(target=heartbeat_loop, daemon=True)
    th.start()
    log_event('SUITE_START', f'Master suite started with p2_bp={args.p2_bp}, stages={len(stages)}')

    by_name = {s['name']: s for s in stages}
    failed_names = set()

    for idx, st in enumerate(stages):
        with LOCK:
            STATE['current_stage'] = st['name']
        dep = st.get('depends_on')
        if dep:
            deps = dep if isinstance(dep, list) else [dep]
            bad_deps = [d for d in deps if (d in failed_names or (d in by_name and by_name[d]['status'] != 'DONE'))]
            if bad_deps:
                st['status'] = 'SKIPPED_DEP_FAILED'
                failed_names.add(st['name'])
                log_event('STAGE_SKIP', f"{st['name']} skipped because dependencies failed/not DONE: {bad_deps}")
                continue
        with LOCK:
            st['status'] = 'RUNNING'
        runner = Runner(st)
        ok = runner.run_job()
        with LOCK:
            STATE['stages_done'] += 1
        if not ok:
            failed_names.add(st['name'])

    with LOCK:
        STATE['state'] = 'ALL_DONE' if not failed_names else 'DONE_WITH_FAILURES'
        STATE['current_stage'] = None
        STATE['failed_stages'] = sorted(failed_names)
    log_event('SUITE_END', f'Master suite finished, failed={sorted(failed_names)}')
    # keep process alive briefly so last heartbeat flushes
    time.sleep(6)
    return 0


if __name__ == '__main__':
    sys.exit(main())
