import array
import json
import math
from collections import Counter
from pathlib import Path

V = 24000

# global train unigram from sample of each train bucket (sigma=1 preferred)
tr_counts = Counter()
n_tr = 0
seen = set()
for l in Path(r'K:\SXPL4D\data\schedule_train.tsv').read_text(encoding='utf-8').splitlines():
    if not l.strip() or l.startswith('#'):
        continue
    p = l.split()
    l_id, c_id, sg = int(p[0]), int(p[1]), int(p[2])
    key = (l_id, c_id)
    if key in seen and sg != 1:
        continue
    seen.add(key)
    fp = Path(p[3].replace('\\', '/')) / 'tokens.u16'
    with open(fp, 'rb') as f:
        a = array.array('H')
        a.frombytes(f.read(300000 * 2))
    tr_counts.update(a)
    n_tr += len(a)

alpha = 0.1
rows = []
for l in Path(r'K:\SXPL4D\data\schedule_val.tsv').read_text(encoding='utf-8').splitlines():
    if not l.strip() or l.startswith('#'):
        continue
    p = l.split()
    l_id, c_id, sg = int(p[0]), int(p[1]), int(p[2])
    fp = Path(p[3].replace('\\', '/')) / 'tokens.u16'
    a = array.array('H')
    with open(fp, 'rb') as f:
        a.frombytes(f.read(min(400000, int(p[5])) * 2))
    vc = Counter(a)
    n = len(a)
    ce = -sum(cnt * math.log((tr_counts[tok] + alpha) / (n_tr + alpha * V)) for tok, cnt in vc.items()) / n
    rows.append({'l': l_id, 'c': c_id, 'sigma': sg, 'unigram_ce': round(ce, 4), 'ppl': round(math.exp(ce), 1)})

rows.sort(key=lambda r: (r['l'], r['c']))
for r in rows:
    print(f"L{r['l']} C{r['c']} S{r['sigma']}: unigram_ce={r['unigram_ce']:.3f} PPL={r['ppl']}")
Path(r'K:\SXPL4D\runs\val_per_bucket_unigram.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
