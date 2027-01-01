import sys, time, shutil
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

# Remove mis-downloaded non-KG files from MS popular-list false positives (created by our own script this session)
ms_dir = Path(r'K:\SXPL4D\data\raw\structured_real\modelscope')
if ms_dir.exists():
    shutil.rmtree(ms_dir)
    print('Cleaned non-KG false-positive dir:', ms_dir)

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4DResearchBot/1.0 (educational prototype)'})
props = 'P31|P27|P19|P106|P17|P36|P38|P50|P108|P39|P112|P26|P69'
for n, start_q in ((20, 1), (20, 200), (30, 400), (50, 700)):
    qids = '|'.join(f'Q{i}' for i in range(start_q, start_q + n))
    t0 = time.time()
    r = S.get('https://www.wikidata.org/w/api.php', params={
        'action': 'wbgetentities', 'ids': qids, 'props': 'claims|labels',
        'languages': 'en|zh', 'property': props, 'format': 'json', 'formatversion': '2'
    }, timeout=(10, 40))
    dt = time.time() - t0
    txt_head = r.text[:120] if len(r.content) < 2000 else 'OK_LARGE'
    print(f'n={n} start={start_q}: status={r.status_code} bytes={len(r.content)} time={dt:.2f}s head={txt_head}')
