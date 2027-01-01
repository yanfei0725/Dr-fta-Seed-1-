import sys, os, json, concurrent.futures
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0'})

def tree_root(slug, root=''):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree',
                  params={'Revision': 'master', 'Root': root}, timeout=12)
        j = r.json()
        if j.get('Code') == 200:
            return [(x.get('Path'), x.get('Type'), int(x.get('Size') or 0)) for x in ((j.get('Data') or {}).get('Files') or [])]
        return [('ERR:' + str(j.get('Code')), '', 0)]
    except Exception as e:
        return [('EXC:' + str(e)[:30], '', 0)]

queries = [
    ('AI-ModelScope/starcoderdata', 'cpp'),
    ('AI-ModelScope/starcoderdata', 'c'),
    ('AI-ModelScope/starcoderdata', 'rust'),
    ('AI-ModelScope/starcoderdata', 'cuda'),
    ('AI-ModelScope/starcoderdata', 'go'),
    ('AI-ModelScope/starcoderdata', 'java'),
    ('AI-ModelScope/starcoderdata', 'python'),
    ('AI-ModelScope/NuminaMath-CoT', 'data'),
    ('AI-ModelScope/ultrachat_200k', 'data'),
    ('opencsg/chinese-cosmopedia', 'data'),
    ('AI-ModelScope/chinese-cosmopedia', 'data'),
    ('AI-ModelScope/fineweb-edu', 'sample'),
    ('AI-ModelScope/fineweb-edu', 'sample/10BT'),
    ('AI-ModelScope/fineweb-edu', 'data'),
    ('AI-ModelScope/c4', 'data'),
    ('AI-ModelScope/c4', 'en'),
    ('modelscope/gsm8k', 'main'),
    ('modelscope/competition_math', 'data'),
    ('AI-ModelScope/wikipedia', ''),
    ('modelscope/wikitext', 'wikitext-103-raw-v1'),
    ('OpenDataLab/WanJuan', ''),
    ('AI-ModelScope/WanJuan', ''),
    ('BAAI/COIG', ''),
    ('AI-ModelScope/SkyPile-150B', ''),
    ('AI-ModelScope/UniMAX', ''),
]

print('--- Root file lists ---')
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    results = list(ex.map(lambda q: (q, tree_root(q[0], q[1])), queries))
for q, fs in results:
    blobs = [(p, round(s/1e6, 1)) for p, t, s in fs if t == 'blob' and s > 100_000]
    trees = [p for p, t, s in fs if t == 'tree']
    print(f'{q[0]} [Root={q[1]}]: {len(fs)} items | trees={trees[:8]} | blobs={blobs[:5]}')

# ModelScope search param test (Keyword vs Name vs Search in PUT body)
for body in [
    {'PageNumber': 1, 'PageSize': 6, 'Keyword': '小说'},
    {'PageNumber': 1, 'PageSize': 6, 'Name': '小说'},
    {'PageNumber': 1, 'PageSize': 6, 'Search': '小说'},
    {'PageNumber': 1, 'PageSize': 6, 'Query': '小说'},
]:
    try:
        r = S.put('https://www.modelscope.cn/api/v1/dolphin/datasets', json=body, timeout=8).json()
        items = r.get('Data') or []
        if isinstance(items, dict):
            items = items.get('Datasets') or items.get('Items') or []
        slugs = [f"{d.get('Namespace')}/{d.get('Name')}" for d in items[:5] if isinstance(d, dict)]
        print('PUT body key', list(body.keys())[2], '=>', slugs)
    except Exception as e:
        print('PUT err', e)

# DBpedia / Wikidata reachability & download test
for url in [
    'https://databus.dbpedia.org/dbpedia/mappings/mappingbased-literals/',
    'https://databus.dbpedia.org/api/search?query=mappingbased-literals',
    'https://query.wikidata.org/sparql?query=SELECT%20%3Fs%20WHERE%20%7B%20%3Fs%20wdt%3AP31%20wd%3AQ5%20%7D%20LIMIT%202&format=json',
]:
    try:
        r = S.get(url, timeout=10, headers={'Accept': 'application/json, text/html;q=0.9'})
        print('REACH', url[:70], '->', r.status_code, len(r.content), r.text[:120].replace('\n', ' '))
    except Exception as e:
        print('FAIL', url[:70], '->', str(e)[:70])
