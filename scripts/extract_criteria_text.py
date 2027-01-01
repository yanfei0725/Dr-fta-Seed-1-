from pathlib import Path

txt = Path(r'K:\SXPL4D\docs\design_doc_v1_extracted.txt').read_text(encoding='utf-8')
keys = ['11.4', '11.5', '12.2', '13.']
out = []
for start_kw, end_kw in [
    ('11.4', '11.5'), ('11.5', '11.6' if '11.6' in txt else '12.'),
    ('12.2', '12.3' if '12.3' in txt else '13.'),
    ('13.1', '14.') if '13.1' in txt else ('13', '14'),
]:
    i = txt.find(start_kw)
    j = txt.find(end_kw, i + len(start_kw)) if i >= 0 else -1
    if i >= 0:
        seg = txt[i:j if j > i else i + 2000]
        out.append(f'===== [{start_kw} .. {end_kw}] (pos {i}..{j}) =====\n{seg}')
    else:
        out.append(f'NOT FOUND {start_kw}')

# Also grab P2/P3/P5 wording in section 12
for kw in ['P2', 'P3', 'P5', 'Gate A', 'Gate B', 'Gate C', 'Gate D']:
    idx = 0
    hits = []
    while True:
        k = txt.find(kw, idx)
        if k < 0:
            break
        hits.append(k)
        idx = k + len(kw)
    out.append(f'POSITIONS {kw}: {hits[:20]}')

Path(r'K:\SXPL4D\docs\gate_criteria_excerpt.txt').write_text('\n\n'.join(out), encoding='utf-8')
print('\n\n'.join(out)[:6000])
