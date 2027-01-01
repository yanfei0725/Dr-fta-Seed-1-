import csv
import re
from pathlib import Path

p = Path(r'K:\SXPL4D\data\manifests\all_books_catalog_clean.csv')
rows = list(csv.DictReader(p.open(encoding='utf-8-sig')))
by_gid = {r['gid']: r for r in rows}
for g in ('23863', '23950', '23962', '25202'):
    r = by_gid.get(g)
    print(g, r['书名_title'] if r else None, '|', r['作者_author'] if r else None, '|', r['体裁类型_genre'] if r else None)


def norm_title(t):
    t = t.split(';')[0].split(',')[0] if len(t) > 45 else t
    t = re.sub(r'[^0-9a-zA-Z\u4e00-\u9fff]+', '', t.lower())
    return t


nt = set(norm_title(r['书名_title']) for r in rows)
print('distinct normalized title prefixes =', len(nt), 'from rows =', len(rows), 'distinct raw titles =', len(set(r['书名_title'] for r in rows)))
