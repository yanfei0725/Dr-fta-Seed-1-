import json
import sys
from pathlib import Path

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r'K:\SXPL4D\runs\P5_base_100M')
p = d / 'val_log.jsonl'
if not p.exists():
    print('NO val_log yet:', p)
    sys.exit(0)
rows = [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
seen = {r['step']: r for r in rows}
for s, r in sorted(seen.items()):
    print(f"s={s:4d} macro={r['val_lm_ce']:.4f} w={r.get('val_lm_ce_w',0):.4f} zh={r.get('val_ce_zh',0):.4f} en={r.get('val_ce_en',0):.4f} other={r.get('val_ce_other',0):.4f} top1={r['val_top1']:.4f} ast={r.get('struct_val_ast_top1',-1)}")
