import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(r'K:\SXPL4D')
meta = [json.loads(l) for l in (ROOT / 'data/structured_gen/ood_eval_prompts_fixed.meta.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
meta_by_id = {m['id']: m for m in meta}

pred_path = ROOT / 'runs/RegMix_struct2pct/eval/ood_pred_RegMix_struct2pct.jsonl'
preds = {}
for raw_line in pred_path.read_bytes().splitlines():
    if raw_line.strip():
        r = json.loads(raw_line.decode('utf-8', errors='replace'))
        preds[r['id']] = r

print('total pred rows =', len(preds), 'sample keys =', list(next(iter(preds.values())).keys()))
by_ab = defaultdict(list)
for mid, m in meta_by_id.items():
    if mid in preds:
        by_ab[m['ability']].append((m, preds[mid]))

for ab, items in by_ab.items():
    print(f'\n================ {ab} (n={len(items)}) ================')
    for m, p in items[:3]:
        pr = p.get('pred_raw', '')
        pc = p.get('pred_clean', '')
        print(f"ID={m['id']} lang={m.get('lang')} src={m.get('source_kind')}")
        print(f"  prompt tail: ...{m['prompt'][-180:]!r}")
        print(f"  GT         : {m.get('answer_text')!r}")
        print(f"  pred_raw   : {pr[:200]!r}")
        print(f"  pred_clean : {pc[:200]!r}")
