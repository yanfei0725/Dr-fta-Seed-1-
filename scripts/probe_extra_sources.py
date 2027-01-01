import subprocess, json, concurrent.futures, time, sys
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
CURL = r'C:\Windows\System32\curl.exe'
OUT = r'K:\SXPL4D\runs\probe_extra_sources.json'

def curl_get(url, timeout=10):
    try:
        p = subprocess.run([CURL, '-sS', '-L', '--max-time', str(timeout), '-w', '\n__HTTP__%{http_code}', url],
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
        s = p.stdout
        if '\n__HTTP__' in s:
            body, code = s.rsplit('\n__HTTP__', 1)
            return int(code.strip()), body
        return -1, p.stderr[:200]
    except Exception as e:
        return -2, str(e)

results = {'ms_search': {}, 'ms_slugs': {}, 'gut_zh': None}

# 1) ModelScope non-dolphin search endpoint variants
for name, url in [
    ('api_datasets_search_novel', 'https://modelscope.cn/api/v1/datasets?PageNumber=1&PageSize=15&Search=novel'),
    ('api_datasets_search_xiaoshuo', 'https://modelscope.cn/api/v1/datasets?PageNumber=1&PageSize=15&Search=%E5%B0%8F%E8%AF%B4'),
    ('api_datasets_search_books', 'https://modelscope.cn/api/v1/datasets?PageNumber=1&PageSize=15&Search=books'),
    ('api_datasets_search_c4', 'https://modelscope.cn/api/v1/datasets?PageNumber=1&PageSize=10&Search=c4'),
]:
    code, body = curl_get(url, 12)
    items = []
    try:
        j = json.loads(body)
        d = j.get('Data') or {}
        arr = d.get('Datasets') if isinstance(d, dict) else None
        if arr is None and isinstance(d, list): arr = d
        if isinstance(arr, list):
            for it in arr[:15]:
                if isinstance(it, dict):
                    items.append({k: it.get(k) for k in ('Namespace', 'Name', 'Path', 'ChineseName', 'Likes', 'Downloads', 'LastUpdatedTime') if k in it})
                else:
                    items.append(str(it)[:100])
        results['ms_search'][name] = {'http': code, 'total': (d.get('TotalCount') if isinstance(d, dict) else None), 'items': items, 'raw_head': body[:200] if not items else ''}
    except Exception as e:
        results['ms_search'][name] = {'http': code, 'err': str(e), 'raw_head': body[:200]}

# 2) Probe specific ModelScope slugs
slugs = [
    'AI-ModelScope/c4', 'modelscope/c4', 'AI-ModelScope/c4_zh', 'modelscope/c4_zh',
    'AI-ModelScope/GSM8K', 'opencompass/BBH', 'modelscope/GSM8K',
    'AI-ModelScope/books_zh', 'AI-ModelScope/ChineseNovel', 'LiangJia/ChineseNovel',
    'swift/Chinese-Novel', 'iic/ChineseBooks', 'AI-ModelScope/ChineseBooks',
    'AI-ModelScope/novel_zh', 'modelscope/novel', 'AI-ModelScope/novel',
    'AI-ModelScope/CCI', 'BAAI/COIG', 'AI-ModelScope/WanJuan1_dot_0', 'OpenDataLab/WanJuan1_dot_0',
    'AI-ModelScope/dolma', 'AI-ModelScope/CC-News', 'AI-ModelScope/Wikipedia',
    'swift/chinese-novel', 'chatgpt/Chinese-novel', 'ZhipuAI/Chinese-novel',
]
def probe_slug(sl):
    code, body = curl_get('https://modelscope.cn/api/v1/datasets/' + sl, 8)
    ok = False; info = {}
    try:
        j = json.loads(body)
        if j.get('Success') and isinstance(j.get('Data'), dict):
            ok = True
            d = j['Data']
            info = {'Name': d.get('Name'), 'Namespace': (d.get('Namespace') or {}).get('Name') if isinstance(d.get('Namespace'), dict) else d.get('Namespace'), 'ChineseName': d.get('ChineseName'), 'Downloads': d.get('Downloads')}
    except Exception:
        pass
    return sl, {'http': code, 'exists': ok, 'info': info}

with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for sl, r in ex.map(probe_slug, slugs):
        results['ms_slugs'][sl] = r

# 3) Gutenberg Chinese via gutendex & gutenberg direct
code, body = curl_get('https://gutendex.com/books?languages=zh', 12)
results['gut_zh'] = {'http': code}
if code == 200:
    try:
        j = json.loads(body)
        results['gut_zh']['count'] = j.get('count')
        results['gut_zh']['next'] = j.get('next')
        results['gut_zh']['sample'] = [
            {'id': b.get('id'), 'title': b.get('title'), 'authors': [a.get('name') for a in b.get('authors', [])], 'subjects': b.get('subjects', [])[:3]}
            for b in j.get('results', [])[:20]
        ]
    except Exception as e:
        results['gut_zh']['err'] = str(e)
else:
    # Try gutenberg search html
    code2, body2 = curl_get('https://www.gutenberg.org/ebooks/search/?query=language%3Azh', 10)
    results['gut_zh']['html_http'] = code2

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(json.dumps(results, ensure_ascii=False, indent=2)[:8000])
