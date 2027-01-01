import csv
from collections import Counter
from pathlib import Path

p = Path(r'K:\SXPL4D\data\manifests\all_books_catalog_clean.csv')
rows = list(csv.DictReader(p.open(encoding='utf-8-sig')))
print('total rows:', len(rows))
print('marked used:', Counter(r['是否入训练分桶'] for r in rows))
print('目录语种 top:', Counter(r['目录语种'] for r in rows).most_common(12))
g = Counter(r['体裁类型_genre'] for r in rows)
print('genres:', g.most_common(25))

kws = ['Pride and Prejudice', 'Jane Eyre', 'Moby', 'Frankenstein', 'Dracula', 'Carmilla', 'Sherlock',
       'Arsène Lupin', 'Alice', 'Christmas Carol', '補紅樓', '紅樓夢', '紅樓', '西游', '西遊', '水滸', '三國志', '三国志',
       '聊齋', '聊斋', '儒林', '鏡花緣', '伊索', '唐詩', '唐诗', '詩經', '史记', '史記', 'Lewis Carroll', 'Dickens', 'Austen']
print('\n--- keyword matches (max 3 each) ---')
for kw in kws:
    ms = [r for r in rows if kw.lower() in (r['书名_title'] + r['作者_author']).lower()]
    for m in ms[:3]:
        print(f"gid={m['gid']} | {m['书名_title']} | {m['作者_author']} | {m['体裁类型_genre']} | bytes={m['字节数']} | used={m['是否入训练分桶']}")
    if not ms:
        print(f'{kw}: NONE')
