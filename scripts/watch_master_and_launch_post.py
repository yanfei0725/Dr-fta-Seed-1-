"""Detached CPU-only watcher:
1. Wait until master PID 20276 AND all GPU exe processes have exited (3 consecutive clean checks, 20s apart).
2. Launch post_master_gpu_chain.py ONCE (guarded by marker file) on clean GPU.
Writes runs/post_chain_watcher.log.
"""
import csv
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
RUNS = ROOT / 'runs'
LOG = RUNS / 'post_chain_watcher.log'
MARKER = RUNS / 'post_master_chain.launched'
MASTER_PID = 20276
GPU_EXES = {'sxpl_train.exe', 'sxpl_eval.exe', 'sxpl_infer.exe', 'test_model_gates.exe', 'bench_wgrad.exe'}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def running_pids_and_exes():
    out = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True, text=True).stdout
    pids = set()
    exes = set()
    for row in csv.reader(io.StringIO(out)):
        if len(row) >= 2:
            name = row[0].strip().lower()
            try:
                pid = int(row[1])
            except Exception:
                continue
            pids.add(pid)
            if name in GPU_EXES:
                exes.add(name)
    return pids, exes


def main():
    log(f'Watcher started, waiting for master PID {MASTER_PID} and GPU exes to exit. Marker={MARKER}')
    clean_streak = 0
    while True:
        pids, exes = running_pids_and_exes()
        master_alive = MASTER_PID in pids
        if not master_alive and not exes:
            clean_streak += 1
            log(f'Clean check {clean_streak}/3: master_pid_alive=False, gpu_exes=[]')
            if clean_streak >= 3:
                break
        else:
            if clean_streak > 0 or int(time.time()) % 120 < 25:
                log(f'Still busy: master_pid_alive={master_alive}, gpu_exes={sorted(exes)}')
            clean_streak = 0
        time.sleep(20)

    # Extra 15s settle so master flushes final status JSON and closes handles
    time.sleep(15)
    pids, exes = running_pids_and_exes()
    if MASTER_PID in pids or exes:
        log(f'Abort auto-launch: GPU became busy again (master={MASTER_PID in pids}, exes={exes}). Marker not written.')
        return

    if MARKER.exists():
        log('Marker already exists; post chain already launched elsewhere. Exiting.')
        return
    MARKER.write_text(json.dumps({'launched_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid_of_watcher': os.getpid()}), encoding='utf-8')
    log('GPU confirmed clean. Launching post_master_gpu_chain.py...')
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    p = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'post_master_gpu_chain.py')], cwd=str(ROOT), env=env)
    log(f'post_master_gpu_chain.py finished with rc={p.returncode}')


if __name__ == '__main__':
    main()
