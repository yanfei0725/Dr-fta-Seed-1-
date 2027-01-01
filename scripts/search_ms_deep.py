import sys, os, json, concurrent.futures
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session()
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0'})
S.trust_env = False

def search_ms(q, size=12):
    try:
        r = S.get('https://www.modelscope.cn/api/v1/dolphin/datasets',
                  params={'PageSize': size, 'PageNumber': 1, 'Search': q}, timeout=12)
        j = r.json()
        if j.get('Code') == 200 and isinstance(j.get('Data'), list):
            out = []
            for d in j['Data']:
                out.append({
                    'slug': f"{d.get('Namespace')}/{d.get('Name')}",
                    'dl': d.get('Downloads', 0),
                    'likes': d.get('Likes', 0),
                    'tags': d.get('UserDefineTags', ''),
                    'zh': d.get('ChineseName', ''),
                    'desc': (d.get('Description') or '')[:100].replace('\n', ' '),
                    'license': d.get('License', ''),
                    'size': d.get('Size') or d.get('StorageSize')
                })
            return q, out
    except Exception as e:
        pass
    return q, []

queries = [
    'wikipedia', '维基百科', '百科', '通用语料', '预训练语料', 'Chinese corpus',
    '小说', '书籍', 'book corpus', 'gutenberg', 'novel',
    '数学', 'math reasoning', '逻辑推理', 'gsm8k', 'math',
    '代码', 'source code', 'programming',
    '指令', 'instruction', '多轮对话', 'dialogue',
    '知识图谱', '关系抽取', '实体关系', 'knowledge graph', 'Wikidata', 'DBpedia', 'triple',
    '多语言', 'multilingual', 'French', 'German', 'Japanese',
    '教科书', 'science textbook', 'arxiv', '科学'
]

found = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    for q, items in ex.map(search_ms, queries):
        print(f'=== SEARCH [{q}] ({len(items)}) ===')
        for it in items[:8]:
            key = it['slug']
            if key not in found or it['dl'] > found[key]['dl']:
                found[key] = it
            if it['dl'] >= 2000:
                print(f"  {it['slug']} (dl={it['dl']}, likes={it['likes']}) tags={it['tags']} zh={it['zh']} desc={it['desc']}")

# Full trees without Revision (default branch)
def list_tree(slug):
    all_files = []
    def walk(path, depth):
        if depth > 4: return
        try:
            params = {'Path': path} if path else {}
            r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree', params=params, timeout=15)
            j = r.json()
            files = (j.get('Data') or {}).get('Files') or []
            if isinstance(files, dict): files = files.get('Files', [])
            for f in files:
                ftype = str(f.get('Type', ''))
                fp = f.get('Path', '')
                if ftype.lower() in ('tree', 'dir', 'directory'):
                    if not fp.startswith('.git'):
                        walk(fp, depth + 1)
                else:
                    all_files.append((fp, int(f.get('Size') or 0)))
        except Exception as e:
            pass
    walk('', 0)
    return slug, all_files

targets = [
    'M-A-P/Matrix', 'AI-ModelScope/wikipedia', 'AI-ModelScope/fineweb-edu',
    'modelscope/wikitext', 'modelscope/gsm8k', 'AI-ModelScope/NuminaMath-CoT',
    'AI-ModelScope/ultrachat_200k', 'AI-ModelScope/starcoderdata', 'opencsg/chinese-cosmopedia',
    'modelscope/competition_math', 'AI-ModelScope/scienceqa'
]

os.makedirs(r'K:\SXPL4D\data\manifests', exist_ok=True)
with open(r'K:\SXPL4D\data\manifests\ms_search_candidates.json', 'w', encoding='utf-8') as f:
    json.dump(sorted(found.values(), key=lambda x: -x['dl']), f, ensure_ascii=False, indent=2)

with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
    for slug, files in ex.map(list_tree, targets):
        files_sorted = sorted(files, key=lambda x: -x[1])
        print(f'TREE_FULL {slug}: {len(files)} files, total {sum(s for _, s in files)/1e9:.2f} GB; top: {files_sorted[:5]}')
        if slug == 'M-A-P/Matrix':
            # print non-huge files or distinct prefixes
            prefixes = {}
            for p, s in files:
                pref = p.split('.')[0][:20] if '/' not in p else p.rsplit('/', 1)[0] + '/'
                prefixes.setdefault(pref, []).append((p, s))
            print('  Matrix prefixes count:', {k: len(v) for k, v in list(prefixes.items())[:40]})
