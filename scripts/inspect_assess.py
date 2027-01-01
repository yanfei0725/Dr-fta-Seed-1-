# -*- coding: utf-8 -*-
import json
from pathlib import Path

ga = json.loads(Path(r'K:\SXPL4D\reports\gate_assessment.json').read_text(encoding='utf-8', errors='replace'))
print('SUMMARY:', ga.get('summary_counts'))
for it in ga.get('gate_items', []):
    g, idx, v, r = it.get('gate'), it.get('index'), it.get('verdict'), it.get('requirement')
    m = str(it.get('measured') or '')[:190]
    print(f'{g} #{idx} [{v}] {r}\n    M: {m}')
print('==== SEC 12.2 ====')
for it in ga.get('sec12_2_items', []):
    st, v, e = it.get('stage'), it.get('verdict'), str(it.get('evidence') or '')[:240]
    print(f'{st} [{v}]\n    E: {e}')
print('==== SEC 11.5 ====')
for it in ga.get('sec11_5_items', []):
    i, t, v, m = it.get('idx'), it.get('task'), it.get('verdict'), str(it.get('measured') or '')[:190]
    print(f'#{i} {t} [{v}]\n    M: {m}')
