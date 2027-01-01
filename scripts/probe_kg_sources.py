import sys, json, concurrent.futures
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) SXPL4DResearch/1.0'})

# 1) ModelScope search param variants (PUT JSON and GET params)
print('=== ModelScope search variants ===')
variants = [
    ('PUT', {'PageSize': 6, 'PageNumber': 1, 'Query': '知识图谱'}, {}),
    ('PUT', {'PageSize': 6, 'PageNumber': 1, 'Keyword': '知识图谱'}, {}),
    ('PUT', {'PageSize': 6, 'PageNumber': 1, 'Name': '知识图谱'}, {}),
    ('PUT', {'PageSize': 6, 'PageNumber': 1, 'Search': '知识图谱', 'Sort': 'downloads'}, {}),
    ('POST', {'PageSize': 6, 'PageNumber': 1, 'Query': 'knowledge graph'}, {}),
    ('GET', None, {'PageSize': 6, 'PageNumber': 1, 'Name': 'knowledge'}),
]
for method, body, params in variants:
    try:
        if method == 'PUT':
            r = S.put('https://www.modelscope.cn/api/v1/dolphin/datasets', json=body, params=params, timeout=10)
        elif method == 'POST':
            r = S.post('https://www.modelscope.cn/api/v1/dolphin/datasets', json=body, params=params, timeout=10)
        else:
            r = S.get('https://www.modelscope.cn/api/v1/dolphin/datasets', params=params, timeout=10)
        j = r.json()
        data = j.get('Data')
        names = []
        if isinstance(data, list):
            names = [f"{d.get('Namespace')}/{d.get('Name')}" for d in data[:6]]
        elif isinstance(data, dict):
            dl = data.get('Datasets') or data.get('Data') or data.get('Items') or []
            if isinstance(dl, list):
                names = [f"{d.get('Namespace')}/{d.get('Name')}" for d in dl[:6]]
        print(method, str(body or params)[:70], '->', j.get('Code'), names)
    except Exception as e:
        print(method, 'ERR', str(e)[:100])

# 2) Direct candidate slugs
slugs = [
    'modelscope/KGQA', 'modelscope/kgqa', 'AI-ModelScope/KgqaData', 'modelscope/CnOpenData',
    'AI-ModelScope/DBpedia', 'AI-ModelScope/dbpedia', 'AI-ModelScope/Wikidata', 'AI-ModelScope/wikidata',
    'modelscope/DBpedia', 'modelscope/Wikidata', 'modelscope/ConceptNet', 'AI-ModelScope/ConceptNet',
    'OmniData/KG', 'OmniData/KnowledgeGraph', 'OpenKG/OpenKG', 'openkg/cn-dbpedia', 'openkg/CN-DBpedia',
    'swift/kgqa', 'LLM-Research/kgqa', 'LLM-Research/KGQA', 'TIGER-Lab/WebInstructSub',
    'BAAI/COIG-CQIA', 'BAAI/COIG', 'OpenCSG/COIG-CQIA', 'opencsg/chinese-cosmopedia',
    'AI-ModelScope/natural_questions', 'AI-ModelScope/TriviaQA', 'AI-ModelScope/hotpot_qa',
    'modelscope/hotpot_qa', 'modelscope/2WikiMultihopQA', 'AI-ModelScope/2WikiMultihopQA',
    'AI-ModelScope/MuSiQue', 'AI-ModelScope/GrailQA', 'AI-ModelScope/KQA_Pro', 'modelscope/KQAPro',
    'AI-ModelScope/WebQuestions', 'AI-ModelScope/Freebase', 'modelscope/yago', 'AI-ModelScope/yago',
    'modelscope/NELL', 'AI-ModelScope/FB15k-237', 'modelscope/FB15k', 'AI-ModelScope/FB15k',
    'modelscope/wn18rr', 'AI-ModelScope/wn18rr', 'modelscope/CN-DBpedia', 'AI-ModelScope/CN-DBpedia',
    'modelscope/duie', 'AI-ModelScope/DuIE', 'modelscope/DuIE2.0', 'modelscope/百度的信息抽取数据集',
    'swanhub/duie', 'Tangguo/duie', 'ksarge/duie', 'earthseait/duie',
    'AI-ModelScope/wikidata5m', 'modelscope/Wikidata5M', 'OmniData/Wikidata5M', 'OmniData/WikiData',
    'AI-ModelScope/kilt', 'AI-ModelScope/KILT', 'facebook/kilt', 'AI-ModelScope/BLINK',
    'AI-ModelScope/LongBench', 'modelscope/LongBench', 'AI-ModelScope/babi', 'AI-ModelScope/bAbI',
    'modelscope/clue', 'AI-ModelScope/CLUE', 'CLUEbenchmark/CLUE', 'modelscope/C3', 'AI-ModelScope/c3',
    'AI-ModelScope/FinQA', 'AI-ModelScope/GSM8K', 'modelscope/squad', 'AI-ModelScope/SQuAD',
    'AI-ModelScope/wikicorpus', 'AI-ModelScope/wikimedia', 'wikimedia/wikipedia',
]
def check_slug(sl):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{sl}', timeout=8)
        j = r.json()
        if j.get('Code') == 200 and j.get('Data'):
            d = j['Data']
            return (sl, True, d.get('ChineseName', ''), d.get('Description', '')[:80])
    except Exception:
        pass
    return (sl, False, '', '')

print('=== Candidate slugs ===')
with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
    for sl, ok, cn, desc in ex.map(check_slug, slugs):
        if ok:
            print('OK:', sl, '|', cn, '|', desc.replace('\n', ' '))

# 3) Wikidata non-SPARQL endpoints
print('=== Wikidata non-SPARQL ===')
for url in [
    'https://www.wikidata.org/wiki/Special:EntityData/Q42.json',
    'https://www.wikidata.org/w/api.php?action=wbgetentities&ids=Q42|Q64|Q90&props=labels|claims&languages=en&format=json',
    'https://www.wikidata.org/w/api.php?action=wbsearchentities&search=Paris&language=en&format=json',
]:
    try:
        r = S.get(url, timeout=12)
        print(r.status_code, len(r.content), url[:90])
    except Exception as e:
        print('ERR', str(e)[:80], url[:80])

# 4) DBpedia direct JSON & SPARQL simple
print('=== DBpedia ===')
for url in [
    'https://dbpedia.org/data/Paris.json',
    'https://dbpedia.org/data/Victor_Hugo.json',
]:
    try:
        r = S.get(url, headers={'Accept': 'application/ld+json, application/json'}, timeout=15)
        print(r.status_code, len(r.content), url)
    except Exception as e:
        print('ERR', str(e)[:80], url)
try:
    r = S.get('https://dbpedia.org/sparql', params={'query': 'SELECT * WHERE { <http://dbpedia.org/resource/Paris> ?p ?o } LIMIT 20', 'format': 'application/sparql-results+json'}, timeout=15)
    print('DBpedia sparql simple:', r.status_code, len(r.content), r.text[:200])
except Exception as e:
    print('DBpedia sparql simple ERR', str(e)[:100])

# 5) Gutenberg pagination check (start_index)
r = S.get('https://www.gutenberg.org/ebooks/search/', params={'query': 'science fiction', 'start_index': 26}, timeout=12)
import re
blocks = re.findall(r'class="booklink"', r.text)
mids = re.findall(r'/ebooks/(\d+)', r.text)
print('Gutenberg start_index=26 booklinks:', len(blocks), 'first ids:', mids[:10])
