import sys, os, json, concurrent.futures
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session()
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0'})
S.trust_env = False

# 1) Find default branch field from dataset info Data keys
r = S.get('https://www.modelscope.cn/api/v1/datasets/modelscope/wikitext', timeout=10).json()
dkeys = list((r.get('Data') or {}).keys())
print('MS Data keys:', dkeys)
for k in dkeys:
    if 'rev' in k.lower() or 'branch' in k.lower() or 'sha' in k.lower() or 'default' in k.lower():
        print('  branch-like:', k, '=', r['Data'][k])

# 2) Proper tree listing using Root param (earlier probe_sources used repo/tree with Revision & Path? Check what worked!)
# probe_sources.py called: /repo/tree params={'Revision': 'master', 'Path': '/' + path if path else '/'}
# That gave 100 blobs for M-A-P/Matrix! Let's reuse EXACTLY that and try both master and main.
def list_tree(slug):
    for rev in ('main', 'master'):
        def get_children(p):
            rr = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree',
                       params={'Revision': rev, 'Path': p}, timeout=15)
            j = rr.json()
            if j.get('Code') != 200: return None
            dd = j.get('Data')
            if not isinstance(dd, dict): return []
            return dd.get('Files') or []
        root_files = get_children('/')
        if root_files is None:
            continue
        all_files = []
        seen = set()
        def walk(prefix, depth):
            if depth > 4: return
            items = get_children(prefix) or []
            for f in items:
                fp = f.get('Path', '')
                if fp in seen: continue
                seen.add(fp)
                ftype = str(f.get('Type', '')).lower()
                if ftype in ('tree', 'dir', 'directory'):
                    if not fp.startswith('.git'):
                        # ModelScope subfolder Path needs no leading double slash, test as returned
                        walk(fp if fp.startswith('/') else '/' + fp, depth + 1)
                else:
                    all_files.append((fp, int(f.get('Size') or 0), bool(f.get('IsLFS'))))
        walk('/', 0)
        if all_files:
            return rev, all_files
    return None, []

repos = [
    'M-A-P/Matrix', 'AI-ModelScope/wikipedia', 'AI-ModelScope/fineweb-edu',
    'modelscope/wikitext', 'modelscope/gsm8k', 'AI-ModelScope/gsm8k',
    'AI-ModelScope/NuminaMath-CoT', 'AI-ModelScope/ultrachat_200k',
    'AI-ModelScope/starcoderdata', 'opencsg/chinese-cosmopedia',
    'modelscope/competition_math', 'AI-ModelScope/competition_math',
    'AI-ModelScope/scienceqa', 'AI-ModelScope/c4',
    'AI-ModelScope/wikipedia-cn-20230720-filtered', 'AI-ModelScope/chinese-cosmopedia',
    'AI-ModelScope/MetaMathQA', 'AI-ModelScope/MathInstruct', 'AI-ModelScope/COIG',
    'AI-ModelScope/Firefly-train-1.1M', 'AI-ModelScope/sharegpt_gpt4',
    'AI-ModelScope/alpaca-gpt4-data-zh', 'AI-ModelScope/alpaca-gpt4-data-en',
    'AI-ModelScope/CodeAlpaca-20k'
]

trees = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    for slug, (rev, files) in zip(repos, ex.map(list_tree, repos)):
        trees[slug] = {'revision': rev, 'files': files}
        data_like = [(p, s) for p, s, lfs in files if s > 1_000_000 and not p.lower().endswith(('.jpg', '.png', '.pdf'))]
        print(f'{slug} (rev={rev}, total={len(files)} files, {len(data_like)} data files):')
        # show summary by folder and top 5 largest data files
        data_like.sort(key=lambda x: -x[1])
        for p, s in data_like[:5]:
            print(f'   {s/1e6:9.1f} MB  {p}')
        if slug == 'M-A-P/Matrix':
            import collections
            groups = collections.defaultdict(list)
            for p, s, _ in files:
                top = p.strip('/').split('/')[0] if '/' in p.strip('/') else p[:12]
                groups[top].append(s)
            print('   Matrix top-level groups (count, GB):', {k: (len(v), round(sum(v)/1e9, 2)) for k, v in groups.items()})

# 3) hf-mirror siblings for wikimedia/wikipedia (find exact language folder names!)
try:
    hj = S.get('https://hf-mirror.com/api/datasets/wikimedia/wikipedia', timeout=15).json()
    sib = [x['rfilename'] for x in hj.get('siblings', []) if x['rfilename'].endswith('.parquet')]
    prefixes = sorted(set(x.rsplit('/', 1)[0] for x in sib))
    print('HF wikipedia config prefixes (count={}):'.format(len(prefixes)), prefixes[:60])
    for want in ['20231101.zh', '20231101.en', '20231101.fr', '20231101.de', '20231101.ja', '20231101.es']:
        fs = [x for x in sib if x.startswith(want + '/')]
        print('  ', want, 'shards:', len(fs))
except Exception as e:
    print('HF siblings error:', e)

with open(r'K:\SXPL4D\data\manifests\locked_ms_trees.json', 'w', encoding='utf-8') as f:
    json.dump(trees, f, ensure_ascii=False, indent=2)
