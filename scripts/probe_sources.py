import sys, os, json, time, concurrent.futures
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session()
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0'})
S.trust_env = False  # ignore system proxy env that may break HF/GitHub

def ms_info(ns_name):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{ns_name}', timeout=10)
        j = r.json()
        if j.get('Code') == 200 and isinstance(j.get('Data'), dict):
            d = j['Data']
            return ('OK', ns_name, d.get('Downloads', 0), (d.get('ChineseName') or '')[:30], (d.get('ReadmeContent') or '')[:120].replace('\n', ' '))
        return ('NO', ns_name, str(j.get('Message'))[:40], '', '')
    except Exception as e:
        return ('ERR', ns_name, str(e)[:40], '', '')

def ms_tree(ns_name, path='/'):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{ns_name}/repo/tree',
                  params={'Revision': 'master', 'Path': path}, timeout=12)
        j = r.json()
        if j.get('Code') == 200:
            return j['Data'].get('Files', []) or []
    except Exception:
        pass
    return []

cands = [
    # Wikipedia / general / encyclopedic
    'AI-ModelScope/wikipedia-cn-20230720-filtered', 'AI-ModelScope/wikipedia', 'modelscope/wikitext',
    'AI-ModelScope/wiki40b', 'AI-ModelScope/wikitext-2-raw-v1', 'AI-ModelScope/mC4', 'AI-ModelScope/c4',
    'AI-ModelScope/redpajama', 'AI-ModelScope/fineweb-edu', 'AI-ModelScope/FineWeb-Edu', 'AI-ModelScope/refinedweb',
    'AI-ModelScope/oscar', 'AI-ModelScope/unshuffled_hq', 'AI-ModelScope/CCI3.0', 'opencsg/chinese-cosmopedia',
    'swanhub/chinese-cosmopedia', 'opencsg/cosmopedia', 'AI-ModelScope/chinese-cosmopedia',
    'modelscope/chinese-cosmopedia', 'M-A-P/Matrix', 'opencsg/UniAI',
    # Books / novels
    'AI-ModelScope/gutenberg', 'AI-ModelScope/pg19', 'AI-ModelScope/bookcorpus', 'AI-ModelScope/books3',
    'modelscope/chinese-novel', 'AI-ModelScope/chinese-novel', 'AI-ModelScope/novel', 'iic/ms_ds_...',
    # Math & logic
    'modelscope/gsm8k', 'AI-ModelScope/gsm8k', 'modelscope/competition_math', 'AI-ModelScope/competition_math',
    'AI-ModelScope/MATH', 'AI-ModelScope/MetaMathQA', 'AI-ModelScope/NuminaMath-CoT', 'AI-ModelScope/NuminaMath-1.5',
    'AI-ModelScope/MathInstruct', 'AI-ModelScope/mathinstruct', 'AI-ModelScope/Orca-Math-200K',
    'modelscope/math', 'AI-ModelScope/CMATH', 'AI-ModelScope/ape210k', 'AI-ModelScope/math23k',
    # Code
    'AI-ModelScope/github-code-cleaned', 'AI-ModelScope/codeparrot', 'AI-ModelScope/the-stack',
    'AI-ModelScope/the-stack-dedup', 'AI-ModelScope/starcoderdata', 'AI-ModelScope/Magicoder-OSS-Instruct-75K',
    'AI-ModelScope/evol-codealpaca-v1', 'AI-ModelScope/CodeAlpaca-20k', 'modelscope/code',
    # Dialogue / instruction
    'modelscope/ultrachat_200k', 'AI-ModelScope/ultrachat_200k', 'AI-ModelScope/UltraChat', 'AI-ModelScope/OpenHermes-2.5',
    'AI-ModelScope/alpaca-gpt4-data-zh', 'AI-ModelScope/alpaca-gpt4-data-en', 'AI-ModelScope/alpaca_data_gpt4_zh',
    'AI-ModelScope/Firefly-train-1.1M', 'AI-ModelScope/COIG', 'AI-ModelScope/BelleGroup', 'AI-ModelScope/sharegpt_gpt4',
    'modelscope/COIG', 'modelscope/Firefly-train-1.1M', 'AI-ModelScope/SlimOrca', 'AI-ModelScope/Dolly-15k',
    # Knowledge/science
    'AI-ModelScope/cosmopedia', 'AI-ModelScope/openstax', 'AI-ModelScope/sciq', 'AI-ModelScope/scienceqa',
    'AI-ModelScope/pubmed', 'AI-ModelScope/arxiv', 'AI-ModelScope/peS2o', 'AI-ModelScope/nq_open',
    # Structured relations / KG / QA pairs
    'AI-ModelScope/web_questions', 'AI-ModelScope/grail_qa', 'AI-ModelScope/wn18', 'AI-ModelScope/fb15k',
    'AI-ModelScope/Wikidata', 'AI-ModelScope/dbpedia', 'modelscope/kg', 'AI-ModelScope/nyt10', 'AI-ModelScope/tacred',
]

# Also try ModelScope dolphin search API
print('--- Try MS search endpoints ---')
for method, url, kw in [
    ('POST', 'https://www.modelscope.cn/api/v1/dolphin/datasets', {'json': {'PageSize': 10, 'PageNumber': 1, 'Search': 'wikipedia'}}),
    ('GET', 'https://www.modelscope.cn/api/v1/dolphin/datasets', {'params': {'PageSize': 10, 'PageNumber': 1, 'Search': 'wikipedia'}}),
]:
    try:
        r = S.request(method, url, timeout=10, **kw)
        txt = r.text[:350].replace('\n', ' ')
        print(method, url, r.status_code, txt)
    except Exception as e:
        print(method, url, 'ERR', str(e)[:80])

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    for res in ex.map(ms_info, cands):
        results.append(res)
        if res[0] == 'OK':
            print('MS_OK:', res[1], 'dl=', res[2], 'zh=', res[3])

ok_names = [r[1] for r in results if r[0] == 'OK']
out_dir = r'K:\SXPL4D\data\manifests'
os.makedirs(out_dir, exist_ok=True)
manifest_probe = {}

def inspect_repo(ns_name):
    tree = []
    stack = [('', 0)]
    seen_paths = set()
    while stack:
        path, depth = stack.pop()
        for f in ms_tree(ns_name, '/' + path if path else '/'):
            p = f['Path']
            if p in seen_paths: continue
            seen_paths.add(p)
            if f['Type'] == 'tree' and depth < 3 and not p.startswith('.git'):
                stack.append((p, depth + 1))
            elif f['Type'] == 'blob':
                tree.append((p, int(f.get('Size') or 0), bool(f.get('IsLFS'))))
    return ns_name, tree

with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    for ns_name, tree in ex.map(inspect_repo, ok_names):
        big = [(p, sz, lfs) for p, sz, lfs in tree if sz > 100000 and not p.endswith(('.md', '.py', '.json'))][:6]
        manifest_probe[ns_name] = tree
        print(f'TREE {ns_name}: {len(tree)} blobs; sample big files: {big[:4]}')

with open(os.path.join(out_dir, 'modelscope_tree_probe.json'), 'w', encoding='utf-8') as f:
    json.dump(manifest_probe, f, ensure_ascii=False, indent=2)
print('Saved modelscope_tree_probe.json')
