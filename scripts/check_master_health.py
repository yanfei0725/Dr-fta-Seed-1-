import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
print('NOW:', datetime.now().strftime('%H:%M:%S'))


def rj(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception as e:
        return {'err': str(e)}


def lastj(p):
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return None
    with p.open('rb') as f:
        f.seek(0, 2)
        sz = f.tell()
        f.seek(max(0, sz - 12000))
        txt = f.read().decode('utf-8', errors='ignore')
    for l in reversed(txt.strip().split('\n')):
        try:
            return json.loads(l)
        except Exception:
            continue
    return None


st = rj(ROOT / 'runs/master_suite_status.json') or {}
print(f"state={st.get('state')} current={st.get('current_stage')} done={st.get('stages_done')}/{st.get('stages_total')} failed={st.get('failed_stages')}")
print('formal_tokens=', json.dumps(st.get('formal_token_accounting'), ensure_ascii=False))
print('speed_alerts_count=', len(st.get('speed_alerts') or []))
tl = st.get('train_live') or {}
if tl:
    keys = ['step', 'max_steps', 'run_tokens', 'loss_lm_win', 'top1_lm', 'wall_tokens_per_s', 'blapo_ms', 'vram_used_gb', 'nan_skips', 'last_val_lm_ce', 'last_val_lm_ce_w', 'last_val_ce_zh', 'last_val_ce_en', 'last_val_ce_other', 'last_struct_ast_top1']
    print('train_live=', {k: tl.get(k) for k in keys if k in tl})
for s in st.get('stages') or []:
    if s.get('status') not in ('PENDING',):
        vc = s.get('val_curve') or []
        lastv = vc[-1] if vc else None
        print(f"  - {s['name']}: status={s['status']} rc={s.get('exit_code')} wall_s={s.get('wall_s')} last_val={ {k: lastv.get(k) for k in ('step','val_lm_ce','val_lm_ce_w','val_ce_zh','val_ce_en','val_ce_other','ast_top1')} if lastv else None }")

lat = ROOT / 'reports/LATEST.md'
if lat.exists():
    age = time.time() - lat.stat().st_mtime
    print(f"LATEST.md age={age:.0f}s ({datetime.fromtimestamp(lat.stat().st_mtime).strftime('%H:%M:%S')})")
ev = ROOT / 'runs/formal_suite/events.jsonl'
if ev.exists():
    lines = ev.read_text(encoding='utf-8', errors='ignore').splitlines()[-6:]
    print('recent_events:')
    for l in lines:
        try:
            d = json.loads(l)
            print(' ', d.get('ts'), d.get('kind'), d.get('msg', '')[:150])
        except Exception:
            pass
