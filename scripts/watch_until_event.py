"""Event-driven CPU-only watcher. Sleeps internally and returns on stage change, val update, done/failure, or timeout.
Usage: python watch_until_event.py [budget_seconds=270] [expect_stage=]
"""
import json
import re
import sys
import time
from pathlib import Path

R = Path(r'K:\SXPL4D')
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 270.0
t0 = time.time()


def snap():
    st_p = R / 'runs/master_suite_status.json'
    st = json.loads(st_p.read_text(encoding='utf-8'))
    tl = st.get('train_live') or {}
    sig = (st.get('state'), st.get('current_stage') or st.get('current'), tl.get('step') if (tl.get('step') or 0) % 150 == 0 else -1,
           round(tl.get('last_val_lm_ce') or 0, 5), st.get('failed_stages') or st.get('failed'), tl.get('nan_skips') or 0)
    lat = (R / 'reports/LATEST.md').stat().st_mtime if (R / 'reports/LATEST.md').exists() else 0
    return st, tl, sig, time.time() - lat


st0, tl0, sig0, _ = snap()
# Track last seen step bucket so same-step live refresh doesn't spam; trigger on val_lm_ce change, stage/state change, done, nan>0, reporter stale
def done_list_of(st):
    out = []
    if isinstance(st.get('stages'), list):
        for s in st['stages']:
            if isinstance(s, dict) and s.get('status') not in ('PENDING', 'RUNNING'):
                out.append((s.get('name'), s.get('status')))
    return tuple(out)


last_key = (st0.get('state'), st0.get('current_stage') or st0.get('current'), round(tl0.get('last_val_lm_ce') or 0, 4), done_list_of(st0), tl0.get('nan_skips') or 0)

reason = 'timeout'
while time.time() - t0 < budget:
    time.sleep(min(10.0, max(1.0, budget - (time.time() - t0))))
    try:
        st, tl, sig, lat_age = snap()
    except Exception as e:
        print('SNAP ERROR:', e)
        continue
    cur_key = (st.get('state'), st.get('current_stage') or st.get('current'), round(tl.get('last_val_lm_ce') or 0, 4), done_list_of(st), tl.get('nan_skips') or 0)
    if (time.time() - t0) >= 120.0 and cur_key != last_key:
        reason = f'change: state={cur_key[0]} cur={cur_key[1]} last_val={cur_key[2]} done_list={list(cur_key[3])} nan={cur_key[4]}'
        break
    if (time.time() - t0) >= 30.0 and str(st.get('state')).upper() not in ('RUNNING', 'STARTING'):
        reason = f'TERMINAL_STATE: {st.get("state")}'
        break
    if lat_age > 660:
        reason = f'ALERT: reporter LATEST.md stale for {int(lat_age)}s'
        break

st, tl, sig, lat_age = snap()
his_txt = (R / 'reports/HISTORY.md').read_text(encoding='utf-8', errors='ignore') if (R / 'reports/HISTORY.md').exists() else ''
ts = re.findall(r'## \[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]', his_txt)
now = time.time()
his_age = int(now - time.mktime(time.strptime(ts[-1], '%Y-%m-%d %H:%M:%S'))) if ts else -1
print(f"WATCH_RETURN reason={reason} waited={time.time()-t0:.0f}s")
print(f"NOW={time.strftime('%H:%M:%S')} state={st.get('state')} cur={st.get('current_stage') or st.get('current')} failed={st.get('failed_stages') or st.get('failed')}")
if tl:
    print(f"live step={tl.get('step')}/{tl.get('max_steps')} run_tok={tl.get('run_tokens')} wall={tl.get('wall_tokens_per_s')} blapo={tl.get('blapo_ms')} vram={tl.get('vram_used_gb')} nan={tl.get('nan_skips')}")
    print(f"val macro={tl.get('last_val_lm_ce')} w={tl.get('last_val_lm_ce_w')} zh={tl.get('last_val_ce_zh')} en={tl.get('last_val_ce_en')} ot={tl.get('last_val_ce_other')} ast={tl.get('last_struct_ast_top1')}")
if isinstance(st.get('stages'), list):
    for s in st['stages']:
        if isinstance(s, dict) and s.get('status') not in ('PENDING',):
            lv = s.get('last_val') or {}
            print(f"  stage {s.get('name')}: {s.get('status')} wall_s={s.get('wall_s')} lv_ce={lv.get('val_lm_ce')}")
print(f"reporter: LATEST age={int(lat_age)}s, HISTORY age={his_age}s, last={ts[-2:] if ts else 'NONE'}")
