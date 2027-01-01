"""
SXPL-4D Wave-2 bulk downloader.
Writes status to K:\\SXPL4D\\data\\manifests\\download_status_w2.json atomically.
"""
import sys, os, json, time, re, threading, subprocess, concurrent.futures
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

ROOT = Path(r'K:\SXPL4D\data\raw')
MANI = Path(r'K:\SXPL4D\data\manifests')
MANI.mkdir(parents=True, exist_ok=True)
CURL = r'C:\Windows\System32\curl.exe'

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0 (academic prototype research)'})
S_WD = requests.Session()
S_WD.trust_env = False
S_WD.headers.update({'User-Agent': 'SXPL4DResearchBot/1.0 (https://example.org/sxpl4d; research) Python-requests'})

lock = threading.Lock()
items = {}

def ms_tree_root(slug, root=''):
    for attempt in range(3):
        try:
            r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree',
                      params={'Revision': 'master', 'Root': root}, timeout=20)
            j = r.json()
            if j.get('Code') == 200:
                return (j.get('Data') or {}).get('Files') or []
        except Exception:
            time.sleep(1.5)
    return []

def set_item(key, **kw):
    with lock:
        d = items.setdefault(key, {})
        d.update(kw)
        d['updated_at'] = time.time()
        d['updated_iso'] = time.strftime('%Y-%m-%d %H:%M:%S')

def status_loop():
    while True:
        try:
            with lock:
                vals = list(items.values())
                agg = {}
                for v in vals:
                    b = str(v.get('bucket', 'unknown'))
                    lang = str(v.get('lang', 'unknown'))
                    a = agg.setdefault(f'{b}|{lang}', {'files_done': 0, 'files_total': 0, 'bytes_done': 0, 'bytes_total': 0})
                    a['files_total'] += 1
                    if v.get('state') == 'done':
                        a['files_done'] += 1
                    bd = int(v.get('bytes_done_local', v.get('bytes_downloaded', 0)) or 0)
                    bt = int(v.get('bytes_total', 0) or 0)
                    # only add local progress for non-done to avoid double counting completed files
                    if v.get('state') != 'done':
                        a['bytes_done'] += bd
                    else:
                        a['bytes_done'] += int(v.get('bytes_total', 0) or 0)
                    a['bytes_total'] += bt
                snap = {
                    'updated_iso': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'updated_at': time.time(),
                    'wave': 2,
                    'overall': {
                        'files_done': sum(1 for v in vals if v.get('state') == 'done'),
                        'files_total': len(vals),
                        'bytes_done_gb': round(sum(int(v.get('bytes_total', 0) or 0) if v.get('state') == 'done' else int(v.get('bytes_done_local', v.get('bytes_downloaded', 0)) or 0) for v in vals) / 1e9, 3),
                        'bytes_total_gb': round(sum(int(v.get('bytes_total', 0) or 0) for v in vals) / 1e9, 3),
                    },
                    'bucket_lang_totals': agg,
                    'items': items,
                }
            tmp = MANI / 'download_status_w2.json.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)
            os.replace(tmp, MANI / 'download_status_w2.json')
        except Exception:
            pass
        time.sleep(2)

def dl_file(key, url, out_path, bucket, lang, source_name, purpose, expected_size=0, extra_meta=None):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and expected_size > 0 and out_path.stat().st_size == expected_size:
        set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name, purpose=purpose,
                 state='done', bytes_total=expected_size, bytes_done_local=expected_size, extra=extra_meta or {})
        return True
    stop = threading.Event()
    def tick():
        last_b, last_t = 0, time.time()
        while not stop.is_set():
            try:
                b = out_path.stat().st_size
            except Exception:
                b = 0
            now = time.time()
            rate = (b - last_b) / max(now - last_t, 1e-3)
            last_b, last_t = b, now
            set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name, purpose=purpose,
                     state='downloading', bytes_done_local=b, bytes_total=expected_size, speed_mbs=round(rate/1e6, 1), extra=extra_meta or {})
            time.sleep(1.0)
    set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name, purpose=purpose,
             state='queued', bytes_done_local=out_path.stat().st_size if out_path.exists() else 0, bytes_total=expected_size, extra=extra_meta or {})
    th = threading.Thread(target=tick, daemon=True)
    th.start()
    cmd = [CURL, '-sS', '-L', '--fail', '--connect-timeout', '15', '--max-time', '2400', '--retry', '3', '--retry-delay', '2', '-o', str(out_path), url]
    p = subprocess.run(cmd, capture_output=True, timeout=2500)
    stop.set()
    ok = (p.returncode == 0 and out_path.exists() and (expected_size == 0 or out_path.stat().st_size >= expected_size * 0.995))
    err = '' if ok else p.stderr.decode('utf-8', errors='replace')[-200:]
    set_item(key, state='done' if ok else 'failed', bytes_total=expected_size or (out_path.stat().st_size if out_path.exists() else 0),
             bytes_done_local=out_path.stat().st_size if out_path.exists() else 0,
             returncode=p.returncode, error=err, finished_iso=time.strftime('%Y-%m-%d %H:%M:%S'))
    return ok

def dl_ms(rel_slug_rev_sz, bucket, lang, source_slug, purpose):
    slug, rev, rel, sz = rel_slug_rev_sz
    url = f'https://www.modelscope.cn/datasets/{slug}/resolve/{rev}/{rel}'
    out = ROOT / bucket / 'modelscope' / slug.replace('/', '__') / (rel.replace('/', '__'))
    key = f'ms2::{slug}::{rel}'
    return dl_file(key, url, out, bucket, lang, f'摩搭 ModelScope: {source_slug or slug}', purpose, sz,
                   extra_meta={'slug': slug, 'rel': rel, 'revision': rev})

def build_ms_list():
    tasks = []  # tuples (slug, rev, rel, sz, bucket, lang, source_slug, purpose)
    def add(slug, root_prefix, bucket, lang, source_slug, purpose, limit=None):
        fs = ms_tree_root(slug, root_prefix)
        blobs = [(x['Path'], int(x.get('Size') or 0)) for x in fs if x.get('Type') == 'blob' and x.get('Path', '').endswith(('.parquet', '.jsonl', '.json', '.csv')) and int(x.get('Size') or 0) > 1_000_000]
        blobs.sort()
        if limit:
            blobs = blobs[:limit]
        for rel, sz in blobs:
            tasks.append((slug, 'master', rel, sz, bucket, lang, source_slug, purpose))
        print(f'Planned {len(blobs)} blobs from {slug} Root={root_prefix} ({sum(s for _, s in blobs)/1e9:.2f} GB)', flush=True)

    # 1) Code (10% target = 200M tokens): real GitHub source code from StarCoder corpus on ModelScope
    code_dirs = [('python', 5), ('cpp', 4), ('c', 3), ('cuda', 1), ('rust', 2), ('go', 3), ('java', 3), ('javascript', 3), ('typescript', 2)]
    for d, lim in code_dirs:
        add('AI-ModelScope/starcoderdata', d, 'code', 'code', '摩搭 AI-ModelScope/starcoderdata (StarCoder 开源代码语料，源自 GitHub 去重代码库)',
            f'代码（真实 {d} 开源仓库源码文件：学习语法结构、算法逻辑、缩进与长程代码块依赖）', limit=lim)

    # 2) Math & logic (10% target)
    add('AI-ModelScope/NuminaMath-CoT', 'data', 'math_logic', 'en', '摩搭 AI-ModelScope/NuminaMath-CoT (AI-MO NuminaMath 竞赛与奥数思维链数据集)',
        '逻辑与数学（86 万道数学竞赛/代数/几何/数论题的多步推理过程 CoT）', limit=5)

    # 3) Knowledge & Science (15% target)
    add('AI-ModelScope/fineweb-edu', 'sample/10BT', 'knowledge_sci', 'en', '摩搭 AI-ModelScope/fineweb-edu (HuggingFace FineWeb-Edu 10BT 样本，教育类网页精选)',
        '知识与科学（经教育价值打分筛选的英文科普/科学/历史/人文网页文本）', limit=2)
    add('opencsg/chinese-cosmopedia', 'data', 'knowledge_sci', 'zh', '摩搭 opencsg/chinese-cosmopedia (OpenCSG 中文合成百科/教科书语料)',
        '知识与科学（中文长文百科、教材、科普与跨学科知识叙述，兼顾中文长上下文）', limit=4)

    # 4) General text (30% target)
    add('AI-ModelScope/wikipedia', '20231101.zh', 'general', 'zh', '摩搭 AI-ModelScope/wikipedia (Wikimedia Wikipedia 2023-11-01 中文版完整转储)',
        '通用文本（中文维基百科全量词条自然段落：事实表述与百科语言）', limit=6)
    add('AI-ModelScope/wikipedia', '20231101.en', 'general', 'en', '摩搭 AI-ModelScope/wikipedia (Wikimedia Wikipedia 2023-11-01 英文版完整转储)',
        '通用文本（英文维基百科词条自然段落，同时作为自然文本关系抽取原料）', limit=6)
    add('AI-ModelScope/wikipedia', '20231101.fr', 'general', 'fr', '摩搭 AI-ModelScope/wikipedia (Wikimedia Wikipedia 法文版)',
        '其他语言 5%（法语维基百科自然文本）', limit=1)
    add('AI-ModelScope/wikipedia', '20231101.de', 'general', 'de', '摩搭 AI-ModelScope/wikipedia (Wikimedia Wikipedia 德文版)',
        '其他语言 5%（德语维基百科自然文本）', limit=1)
    # SkyPile data
    sp_files = ms_tree_root('AI-ModelScope/SkyPile-150B', 'data')
    sp_blobs = [(x['Path'], int(x.get('Size') or 0)) for x in sp_files if x.get('Type') == 'blob' and int(x.get('Size') or 0) > 10_000_000]
    sp_blobs.sort()
    for rel, sz in sp_blobs[:4]:
        tasks.append(('AI-ModelScope/SkyPile-150B', 'master', rel, sz, 'general', 'zh', '摩搭 AI-ModelScope/SkyPile-150B (昆仑万维天工 Skywork 开源中英文网页预训练语料)', '通用文本（大规模清洗后的中文互联网网页文本，增加日常新闻/社区语体多样性）'))
    print(f'Planned {min(4, len(sp_blobs))} SkyPile blobs from {len(sp_blobs)} total', flush=True)

    # 5) Dialogue (10% target)
    add('AI-ModelScope/ultrachat_200k', 'data', 'dialogue', 'en', '摩搭 AI-ModelScope/ultrachat_200k (HuggingFace UltraChat 200k 多轮对话语料)',
        '对话与指令（大规模 GPT-3.5/4 生成多轮问答与指令对话，补足英文对话桶）', limit=0)  # placeholder overwritten below
    tasks = [t for t in tasks if t[0] != 'AI-ModelScope/ultrachat_200k']
    uc_files = ms_tree_root('AI-ModelScope/ultrachat_200k', 'data')
    sft = [(x['Path'], int(x.get('Size') or 0)) for x in uc_files if x.get('Type') == 'blob' and 'train_sft' in x.get('Path', '')]
    sft.sort()
    for rel, sz in sft:
        tasks.append(('AI-ModelScope/ultrachat_200k', 'master', rel, sz, 'dialogue', 'en', '摩搭 AI-ModelScope/ultrachat_200k (UltraChat SFT 多轮对话)', '对话与指令（英文多轮对话 SFT 训练样本）'))
    print(f'Planned {len(sft)} UltraChat SFT files', flush=True)

    # 6) Extra Chinese Wikipedia 20231101 zhs? Check zh-min-nan or zh classical? Not needed. Instead check structured KG datasets on ModelScope!
    return tasks

def run_ms_tasks(tasks):
    mapped = [(slug, rev, rel, sz, bucket, lang, src, purp) for (slug, rev, rel, sz, bucket, lang, src, purp) in tasks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(lambda m: dl_ms((m[0], m[1], m[2], m[3]), m[4], m[5], m[6], m[7]), m) for m in mapped]
        for f in futs:
            f.result()

# Gutenberg Chinese classic search queries (named famous novels with explicit genres)
CN_NOVEL_QUERIES = [
    ('紅樓夢', '章回体古典世情长篇小说（四大名著）'),
    ('紅樓夢', '章回体古典世情长篇小说（四大名著）'),
    ('三國演義', '章回体长篇历史演义小说（四大名著）'),
    ('水滸傳', '章回体英雄传奇白话长篇小说（四大名著）'),
    ('西遊記', '章回体神魔白话长篇小说（四大名著）'),
    ('金瓶梅', '章回体明代世情白话长篇小说'),
    ('儒林外史', '古典讽刺长篇小说'),
    ('聊齋志異', '文言短篇志怪/狐鬼传奇小说集'),
    ('鏡花緣', '古典神魔/才女百科式长篇小说'),
    ('封神演義', '古典神魔演义长篇小说'),
    ('官場現形記', '晚清谴责/讽刺官场小说'),
    ('二十年目睹之怪現狀', '晚清谴责社会小说'),
    ('老殘遊記', '晚清游记体社会小说'),
    ('孽海花', '晚清历史谴责小说'),
    ('東周列國志', '历史演义长篇小说'),
    ('隋唐演義', '历史英雄演义小说'),
    ('三俠五義', '古典侠义公案小说'),
    ('包公案', '公案断案小说'),
    ('世說新語', '文言志人笔记小说集'),
    ('太平廣記', '古代文言志怪/传奇类书'),
    ('史記', '纪传体通史（史学经典叙事）'),
    ('資治通鑑', '编年体通史（历史叙事）'),
    ('山海經', '上古地理志怪典籍'),
    ('搜神記', '六朝文言志怪小说集'),
    ('長生殿', '古典传奇戏曲（长篇幅）'),
    ('西廂記', '古典杂剧戏曲（爱情题材）'),
]

EN_AUTHOR_QUERIES = [
    ('Jules Verne', '科幻冒险/地理探险小说 (Verne science-fiction adventure)', 6),
    ('H. G. Wells', '科幻小说/社会讽刺 (Wells science fiction)', 6),
    ('Edgar Allan Poe', '哥特恐怖/推理小说 (Poe gothic & detective tales)', 4),
    ('Arthur Conan Doyle', '侦探推理/冒险小说 (Doyle mystery & adventure)', 6),
    ('Charles Dickens', '维多利亚现实主义小说 (Dickens realist novel)', 6),
    ('George Eliot', '心理现实主义/乡村社会小说 (George Eliot novel)', 3),
    ('Thomas Hardy', '威塞克斯乡土悲剧小说 (Hardy Wessex tragedy)', 3),
    ('Alexandre Dumas', '历史冒险/侠义小说 (Dumas historical adventure)', 4),
    ('Victor Hugo', '浪漫主义历史社会小说 (Hugo romantic epic)', 3),
    ('Gustave Flaubert', '现实主义心理小说 (Flaubert realist novel)', 3),
    ('Leo Tolstoy', '俄国现实主义长篇小说 (Tolstoy novel)', 4),
    ('Anton Chekhov', '短篇小说/现实主义戏剧 (Chekhov short stories)', 3),
    ('Homer', '古希腊英雄史诗 (Homeric epic poetry)', 2),
    ('Dante Alighieri', '中世纪寓言叙事长诗 (Dante epic allegory)', 1),
]

def gut_search_ids(query, max_ids=3):
    try:
        r = S.get('https://www.gutenberg.org/ebooks/search/', params={'query': query}, timeout=20,
                  headers={'User-Agent': 'Mozilla/5.0'})
        if r.status_code != 200:
            return []
        out = []
        for block in re.findall(r'<li class="booklink">(.*?)</li>', r.text, re.S):
            mid = re.search(r'/ebooks/(\d+)', block)
            mt = re.search(r'class="title">(.*?)</span>', block, re.S)
            ma = re.search(r'class="subtitle">(.*?)</span>', block, re.S)
            if mid:
                gid = int(mid.group(1))
                title = re.sub(r'<.*?>', '', mt.group(1)).strip() if mt else query
                author = re.sub(r'<.*?>', '', ma.group(1)).strip() if ma else ''
                if gid not in [x[0] for x in out]:
                    out.append((gid, title, author))
        return out[:max_ids]
    except Exception:
        return []

def dl_gut_item(job):
    gid, hint_title, hint_author, genre, lang_expected, source_label = job
    key = f'gut2::{gid}'
    url = f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt'
    try:
        r = S.get(url, timeout=(15, 90))
        if r.status_code != 200 or len(r.content) < 45000:
            set_item(key, state='failed', url=url, bucket='books', error=f'HTTP {r.status_code} len={len(r.content)}')
            return
        raw = r.content.decode('utf-8-sig', errors='replace')
        head = raw[:6000]
        def field(name):
            m = re.search(rf'^{re.escape(name)}:\s*(.+)$', head, re.M)
            return m.group(1).strip() if m else ''
        title = field('Title') or hint_title
        author = field('Author') or hint_author
        lang = field('Language').lower()
        lang_map = {'english': 'en', 'chinese': 'zh', 'french': 'fr', 'german': 'de', 'spanish': 'es', 'latin': 'la', 'ancient greek': 'grc'}
        lc = lang_map.get(lang, lang[:2] or lang_expected)
        if lang_expected and lc != lang_expected:
            # Keep French classics if explicitly French and lang expected matches, else skip to keep clean
            if not (lang_expected == 'en' and lc == 'fr'):
                set_item(key, state='skipped_lang_mismatch', url=url, bucket='books', extra={'lang_found': lc})
                return
        s = re.search(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
        e = re.search(r'\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
        body = raw[s.end():e.start()] if (s and e and e.start() > s.end()) else raw
        body = body.strip()
        if len(body) < 35000:
            set_item(key, state='failed', url=url, bucket='books', error='body too short')
            return
        d = ROOT / 'books' / 'gutenberg'
        d.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[^A-Za-z0-9_\u4e00-\u9fff]+', '_', title)[:40]
        out = d / f'pg{gid}_{safe}.txt'
        with open(out, 'w', encoding='utf-8') as f:
            f.write(body)
        nb = len(body.encode('utf-8'))
        set_item(key, url=url, path=str(out), local_path=str(out), raw_path=str(out),
                 bucket='books', lang=lc, title=title, author=author, genre=genre, chars=len(body),
                 source_name=f'Project Gutenberg (古腾堡计划) #PG{gid} — {title} ({author})',
                 purpose='书籍与长篇文本（具名公版原著全文，明确书名、作者、语言、体裁）',
                 state='done', bytes_total=nb, bytes_done_local=nb, finished_iso=time.strftime('%Y-%m-%d %H:%M:%S'))
    except Exception as ex:
        set_item(key, state='failed', url=url, bucket='books', error=str(ex)[:160])

def run_gutenberg_wave2():
    jobs = {}
    # Chinese classics via queries
    def cn_job(q):
        q_str, genre = q
        ids = gut_search_ids(q_str, max_ids=3)
        return [(gid, t, a, genre, 'zh', q_str) for gid, t, a in ids]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(cn_job, CN_NOVEL_QUERIES):
            for job in res:
                jobs.setdefault(job[0], job)
        # Author queries for EN (and FR where French works preferred for 'fr')
        def en_author_job(aq):
            author, genre, n = aq
            ids = gut_search_ids(author, max_ids=n)
            return [(gid, t, a, genre, 'en', author) for gid, t, a in ids]
        for res in ex.map(en_author_job, EN_AUTHOR_QUERIES):
            for job in res:
                jobs.setdefault(job[0], job)
        # More French novels for 'fr' or other
        for q, genre in [('Alexandre Dumas', '法语历史冒险长篇小说 (Roman historique)'), ('Victor Hugo', '法语浪漫主义小说 (Roman romantique)'), ('Molière', '法语古典喜剧 (Comédie classique)')]:
            for gid, t, a in gut_search_ids(q, max_ids=4):
                jobs.setdefault(gid, (gid, t, a, genre, 'fr', q))
    job_list = list(jobs.values())
    print(f'Gutenberg Wave2 jobs: {len(job_list)} unique candidate IDs', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(dl_gut_item, job_list))
    # Save catalog
    with lock:
        cat = [v for v in items.values() if str(v.get('url', '')).startswith('https://www.gutenberg.org') and v.get('state') == 'done']
    with open(MANI / 'gutenberg_catalog_wave2.json', 'w', encoding='utf-8') as f:
        json.dump(cat, f, ensure_ascii=False, indent=2)
    print(f'Gutenberg Wave2 done: {len(cat)} books saved', flush=True)

# Real knowledge triples: DBpedia + Wikidata SPARQL
def fetch_dbpedia_links():
    # Find artifact latest version files for mappingbased-literals (en, zh) and labels (en)
    targets = [
        ('https://databus.dbpedia.org/dbpedia/mappings/mappingbased-literals/', 'mappingbased-literals_lang=', ['en', 'zh']),
        ('https://databus.dbpedia.org/dbpedia/mappings/mappingbased-objects/', 'mappingbased-objects_lang=', ['en']),
    ]
    found_urls = []
    for page_url, prefix, langs in targets:
        try:
            r = S.get(page_url, timeout=20, headers={'Accept': 'text/html'})
            # find version links like /dbpedia/mappings/mappingbased-literals/2022.12.01
            vers = re.findall(r'href="(/dbpedia/[^"]*/\d{4}\.\d{2}\.\d{2}[^"]*)"', r.text)
            # unique sorted descending
            vers = sorted(set(v.rstrip('/') for v in vers), reverse=True)
            print(f'DBpedia {page_url} version pages found: {vers[:5]}', flush=True)
            picked = set()
            for v in vers[:6]:
                vr = S.get('https://databus.dbpedia.org' + v, timeout=20)
                links = re.findall(r'href="([^"]+\.ttl\.bz2)"', vr.text)
                for lk in links:
                    full = lk if lk.startswith('http') else ('https://databus.dbpedia.org' + lk if lk.startswith('/') else v + '/' + lk)
                    for lang in langs:
                        fname = full.split('/')[-1]
                        if fname.startswith(prefix + lang) or f'_lang={lang}.' in fname or fname.endswith(f'_{lang}.ttl.bz2'):
                            # Prefer exact language suffix like lang=en.ttl.bz2 (not en-gb)
                            if f'lang={lang}.ttl.bz2' in fname or fname.endswith(f'_{lang}.ttl.bz2'):
                                if fname not in picked:
                                    picked.add(fname)
                                    found_urls.append((full, fname, lang, page_url))
            if not found_urls or len([x for x in found_urls if x[2] in langs]) < len(langs):
                pass
        except Exception as e:
            print('DBpedia link fetch error', page_url, e, flush=True)
    # Deduplicate by filename (prefer first = latest version)
    seen = set()
    out = []
    for u, fn, lang, page in found_urls:
        if fn not in seen:
            seen.add(fn)
            out.append((u, fn, lang, page))
    return out

def run_dbpedia():
    links = fetch_dbpedia_links()
    print('DBpedia download files selected:', links, flush=True)
    jobs = []
    for u, fn, lang, page in links:
        jobs.append((f'dbp::{fn}', u, ROOT / 'structured_real' / 'dbpedia' / fn, 'structured_rel', lang,
                     f'DBpedia Databus 官方知识图谱映射三元组 ({fn})', '结构化关系数据-真实知识来源：维基百科信息框真实实体属性/关系三元组（含数值与年份字面值）'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(lambda a: dl_file(*a), jobs))

def sparql_query(name, query, purpose):
    d = ROOT / 'structured_real' / 'wikidata'
    d.mkdir(parents=True, exist_ok=True)
    url = 'https://query.wikidata.org/sparql'
    out_json = d / f'{name}.json'
    key = f'wd::{name}'
    set_item(key, url=url, bucket='structured_rel', lang='zh/en', source_name=f'Wikidata Query Service 官方 SPARQL ({name})',
             purpose=purpose, state='queued', bytes_total=0)
    try:
        r = S_WD.get(url, params={'query': query, 'format': 'json'}, timeout=(15, 180),
                     headers={'Accept': 'application/sparql-results+json'})
        if r.status_code != 200:
            set_item(key, state='failed', error=f'HTTP {r.status_code} {r.text[:100]}', bytes_total=0)
            return
        j = r.json()
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(j, f, ensure_ascii=False)
        n = len(j.get('results', {}).get('bindings', []))
        nb = out_json.stat().st_size
        set_item(key, state='done', path=str(out_json), local_path=str(out_json), bytes_total=nb, bytes_done_local=nb,
                 rows=n, extra={'sparql_rows': n})
        print(f'Wikidata SPARQL {name}: {n} rows ({nb/1e6:.1f} MB)', flush=True)
    except Exception as e:
        set_item(key, state='failed', error=str(e)[:200], bytes_total=0)

def run_wikidata():
    queries = [
        ('office_tenure',
         '''SELECT ?person ?personLabel ?pos ?posLabel ?start ?end WHERE {
           ?person wdt:P31 wd:Q5; p:P39 ?stmt .
           ?stmt pq:P580 ?start .
           OPTIONAL { ?stmt pq:P582 ?end }
           ?person rdfs:label ?personLabel . FILTER(LANG(?personLabel) IN ("zh", "en"))
           ?pos rdfs:label ?posLabel . FILTER(LANG(?posLabel) IN ("zh", "en"))
           ?person wdt:P27 wd:Q148 . # Chinese citizens officeholders (well-structured Chinese labels)
           SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
         } LIMIT 15000''',
         '结构化关系-真实知识来源：真实人物职务任期（起始与结束时间限定词 P580/P582），用于“同一实体不同时间属性变化”与“矛盾检测”'),
        ('country_population_time',
         '''SELECT ?country ?countryLabel ?pop ?point_in_time ?cap ?capLabel WHERE {
           ?country wdt:P31 wd:Q6256; p:P1082 ?stmt .
           ?stmt ps:P1082 ?pop; pq:P585 ?point_in_time .
           OPTIONAL { ?country wdt:P36 ?cap }
           SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
         } ORDER BY ?country ?point_in_time LIMIT 40000''',
         '结构化关系-真实知识来源：世界各国多年人口统计（带时点 P585 限定词）与首都关系，用于时间属性更新、跨实体比较、远近引用'),
        ('chemical_elements',
         '''SELECT ?elem ?elemLabel ?sym ?num ?melt ?boil ?discoverer ?discovererLabel ?discyear WHERE {
           ?elem wdt:P31 wd:Q11344; wdt:P246 ?sym; wdt:P1086 ?num .
           OPTIONAL { ?elem wdt:P2101 ?melt }
           OPTIONAL { ?elem wdt:P2102 ?boil }
           OPTIONAL { ?elem wdt:P61 ?discoverer }
           OPTIONAL { ?elem wdt:P575 ?discyear }
           SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
         } LIMIT 2000''',
         '结构化关系-真实知识来源：化学元素符号、原子序数、熔沸点、发现者与发现年份，提供实体属性组合与多关系合并的新事实推理'),
        ('people_birth_death_citizenship',
         '''SELECT ?person ?personLabel ?dob ?dod ?pob ?pobLabel ?cit ?citLabel ?occ ?occLabel WHERE {
           ?person wdt:P31 wd:Q5; wdt:P569 ?dob; wdt:P19 ?pob; wdt:P27 ?cit .
           OPTIONAL { ?person wdt:P570 ?dod }
           OPTIONAL { ?person wdt:P106 ?occ }
           ?person wdt:P27 ?cFilter .
           FILTER(?cit IN (wd:Q148, wd:Q30, wd:Q16, wd:Q145, wd:Q183, wd:Q142, wd:Q28, wd:Q17))
           SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
         } LIMIT 60000''',
         '结构化关系-真实知识来源：真实人物生卒年、出生地、国籍、职业多属性三元组，用于属性组合、自然知识关系构建与冲突测试'),
        ('cities_country_location',
         '''SELECT ?city ?cityLabel ?country ?countryLabel ?pop ?inception WHERE {
           ?city wdt:P31/wdt:P279* wd:Q515; wdt:P17 ?country; wdt:P1082 ?pop .
           OPTIONAL { ?city wdt:P571 ?inception }
           ?country wdt:P31 wd:Q6256 .
           SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
         } LIMIT 40000''',
         '结构化关系-真实知识来源：城市-国家所属关系、人口与建立年份，用于空间/从属关系组合、远距离指代与图结构转文本'),
    ]
    # Run sequentially with small polite pause for Wikidata rate limits
    for name, q, purp in queries:
        sparql_query(name, q, purp)
        time.sleep(3.0)

def main():
    t0 = time.time()
    threading.Thread(target=status_loop, daemon=True).start()
    print(f'[{time.strftime("%H:%M:%S")}] Wave 2 downloader started', flush=True)

    tasks = build_ms_list()
    print(f'Total ModelScope Wave 2 files: {len(tasks)}, total GB = {sum(t[3] for t in tasks)/1e9:.2f}', flush=True)

    # Also pull 2 named book slices from Matrix textbook/science only if verified clean (skip here; Gutenberg covers named books)
    threads = [
        threading.Thread(target=run_ms_tasks, args=(tasks,), daemon=True),
        threading.Thread(target=run_gutenberg_wave2, daemon=True),
        threading.Thread(target=run_dbpedia, daemon=True),
        threading.Thread(target=run_wikidata, daemon=True),
    ]
    for t in threads: t.start()
    for t in threads: t.join()
    print(f'[{time.strftime("%H:%M:%S")}] WAVE 2 ALL COMPLETE in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
