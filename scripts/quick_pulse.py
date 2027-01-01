import json
import time
from pathlib import Path

R = Path(r'K:\SXPL4D')
now = time.time()
st = json.loads((R / 'runs/master_suite_status.json').read_text(encoding='utf-8'))
tl = st.get('train_live') or {}
cur = st.get('current_stage') or st.get('current') or '?'
done_stages = {k: v for k, v in (st.get('stages') or {}).items() if isinstance(v, dict) and v.get('status') not in ('PENDING', None)} if isinstance(st.get('stages'), dict) else st.get('stages')
print(f"NOW={time.strftime('%H:%M:%S')} state={st.get('state')} cur={cur} failed={st.get('failed_stages') or st.get('failed') or None} speed_alerts={len(st.get('speed_alerts') or []) if isinstance(st.get('speed_alerts'), list) else st.get('speed_alerts_count')}")
if tl:
    print(f"live step={tl.get('step')}/{tl.get('max_steps')} run_tok={tl.get('run_tokens')} wall={tl.get('wall_tokens_per_s')} blapo={tl.get('blapo_ms')} vram={tl.get('vram_used_gb')} nan={tl.get('nan_skips')}")
    print(f"val macro={tl.get('last_val_lm_ce')} w={tl.get('last_val_lm_ce_w')} zh={tl.get('last_val_ce_zh')} en={tl.get('last_val_ce_en')} ot={tl.get('last_val_ce_other')} ast={tl.get('last_struct_ast_top1')}")
if isinstance(st.get('stages'), list):
    for s in st['stages']:
        if isinstance(s, dict) and s.get('status') != 'PENDING':
            lv = s.get('last_val') or {}
            print(f"  stage {s.get('name')}: {s.get('status')} wall_s={s.get('wall_s')} rc={s.get('rc')} last_val={lv.get('val_lm_ce')} ast={lv.get('ast_top1')}")
lat = R / 'reports/LATEST.md'
his = R / 'reports/HISTORY.md'
lat_age = round(now - lat.stat().st_mtime) if lat.exists() else -1
his_txt = his.read_text(encoding='utf-8', errors='ignore') if his.exists() else ''
import re
ts = re.findall(r'## \[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]', his_txt)
his_age = -1
if ts:
    his_age = int(now - time.mktime(time.strptime(ts[-1], '%Y-%m-%d %H:%M:%S')))
print(f"reporter: LATEST age={lat_age}s ({time.strftime('%H:%M:%S', time.localtime(lat.stat().st_mtime)) if lat.exists() else 'NA'}), HISTORY age={his_age}s, last HISTORY stamps={ts[-3:] if ts else 'NONE'}")
