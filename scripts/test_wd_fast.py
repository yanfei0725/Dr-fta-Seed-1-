import sys, json, time
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

with open(r'K:\SXPL4D\data\manifests\kg_books_progress.json', encoding='utf-8') as f:
    s = json.load(f)
print('DBpedia files:', len(s['kg_dbpedia_files']), 'total triples:', sum(x['triples'] for x in s['kg_dbpedia_files']))
for x in s['kg_dbpedia_files']:
    print('  DBP:', x)
print('MS KG files:', len(s['kg_ms_files']))
for x in s['kg_ms_files']:
    print('  MS:', x['slug'], x['repo_file'], x['bytes'])

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4DResearchBot/1.0 (educational prototype)'})
props = 'P31|P27|P19|P20|P106|P69|P108|P26|P36|P38|P17|P50|P112|P39|P39|P571|P569|P570|P577'
for n, start_q in ((20, 1), (50, 1000), (80, 5000)):
    qids = '|'.join(f'Q{i}' for i in range(start_q, start_q + n))
    t0 = time.time()
    r = S.get('https://www.wikidata.org/w/api.php', params={
        'action': 'wbgetentities', 'ids': qids, 'props': 'claims|labels',
        'languages': 'en|zh', 'property': props, 'format': 'json', 'formatversion': '2'
    }, timeout=(10, 40))
    dt = time.time() - t0
    print(f'n={n}: status={r.status_code} bytes={len(r.content)} time={dt:.2f}s')
