"""
Background fetcher for SXPL-4D:
1) Real structured knowledge data (structured_real bucket) from:
   - ModelScope knowledge graph / relation extraction datasets (exact slugs logged)
   - DBpedia SPARQL (English rdfs:label triples, multiple relation types)
   - Wikidata SPARQL (QID-only fast queries + wbgetentities batch label resolution)
2) More named Gutenberg books across genres/languages (books bucket thickening)
Writes progress JSON atomically every 10s to data/manifests/kg_books_progress.json.
"""
import sys, os, json, time, re, threading, subprocess, concurrent.futures
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

ROOT = Path(r'K:\SXPL4D\data\raw')
MANI = Path(r'K:\SXPL4D\data\manifests')
KG_MS = ROOT / 'structured_real' / 'modelscope'
KG_DB = ROOT / 'structured_real' / 'dbpedia_sparql'
KG_WD = ROOT / 'structured_real' / 'wikidata_sparql'
GB_DIR = ROOT / 'books' / 'gutenberg'
for p in (KG_MS, KG_DB, KG_WD, GB_DIR, MANI):
    p.mkdir(parents=True, exist_ok=True)

CURL = r'C:\Windows\System32\curl.exe'
S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4DResearchBot/1.0 (https://example.org/sxpl4d; academic prototype)'})
S_HTML = requests.Session()
S_HTML.trust_env = False
S_HTML.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})

lock = threading.Lock()
state = {'start_iso': time.strftime('%Y-%m-%d %H:%M:%S'), 'kg_ms_files': [], 'kg_dbpedia_files': [],
         'kg_wikidata_files': [], 'books_new': 0, 'books_failed': 0, 'notes': [], 'done': False}

def save_state():
    with lock:
        snap = dict(state)
        snap['updated_iso'] = time.strftime('%Y-%m-%d %H:%M:%S')
        tmp = MANI / 'kg_books_progress.json.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(snap, f, ensure_ascii=False, indent=2)
        os.replace(tmp, MANI / 'kg_books_progress.json')

def note(msg):
    with lock:
        state['notes'].append(f"{time.strftime('%H:%M:%S')} {msg}")
        state['notes'] = state['notes'][-60:]
    print(msg, flush=True)
    save_state()

def curl_dl(url, out_path, timeout=180):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + '.part'
    cmd = [CURL, '-sS', '-L', '--fail', '--connect-timeout', '20', '--max-time', str(timeout), '-o', tmp, url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 512:
        os.replace(tmp, out_path)
        return True, os.path.getsize(out_path)
    if os.path.exists(tmp):
        try: os.remove(tmp)
        except Exception: pass
    return False, r.stderr[-200:] if r.stderr else 'curl fail'

def ms_tree(slug, root=''):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree',
                  params={'Revision': 'master', 'Root': root}, timeout=15)
        j = r.json()
        if j.get('Code') == 200:
            return (j.get('Data') or {}).get('Files') or []
    except Exception:
        pass
    return []

def ms_walk_files(slug, root='', depth=0):
    if depth > 3:
        return []
    out = []
    for f in ms_tree(slug, root):
        t = f.get('Type', '')
        path = f.get('Path', '')
        if t == 'tree' or f.get('IsDir'):
            out.extend(ms_walk_files(slug, path, depth + 1))
        else:
            out.append(f)
    return out

def search_ms(q, size=10):
    try:
        r = S.get('https://www.modelscope.cn/api/v1/dolphin/datasets',
                  params={'PageSize': size, 'PageNumber': 1, 'Search': q}, timeout=12)
        j = r.json()
        if j.get('Code') == 200 and isinstance(j.get('Data'), list):
            return [f"{d.get('Namespace')}/{d.get('Name')}" for d in j['Data']]
    except Exception:
        pass
    return []

# ---------------- 1A: ModelScope KG datasets ----------------
def fetch_ms_kg():
    queries = ['知识图谱', 'DBpedia', 'Wikidata', '关系抽取', '实体关系', 'knowledge graph', 'relation extraction', '知识三元组']
    slugs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for lst in ex.map(search_ms, queries):
            for s in lst:
                if s and s not in slugs and not s.startswith('modelscope/'):
                    slugs.append(s)
    note(f'MS KG candidate slugs: {len(slugs)} -> {slugs[:12]}')
    # Prefer slugs whose name/tags relate to KG (first 16) plus inspect trees
    def inspect_and_dl(slug):
        files = ms_walk_files(slug)
        good = []
        for f in files:
            name = f.get('Name', '')
            path = f.get('Path', '')
            sz = int(f.get('Size') or 0)
            low = name.lower()
            if low.endswith(('.json', '.jsonl', '.csv', '.tsv', '.txt', '.nt', '.triples')):
                if 20_000 < sz <= 250_000_000 and ('readme' not in low):
                    good.append((path, name, sz))
        if not good:
            return []
        # pick up to 2 files per dataset, total <= 300MB per slug
        picked = []
        tot = 0
        for path, name, sz in sorted(good, key=lambda x: -x[2]):
            if tot + sz <= 300_000_000 and len(picked) < 2:
                picked.append((path, name, sz))
                tot += sz
        got = []
        sdir = KG_MS / slug.replace('/', '__')
        for path, name, sz in picked:
            url = f'https://www.modelscope.cn/datasets/{slug}/resolve/master/{path}'
            outp = sdir / path.replace('/', '__')
            ok, info = curl_dl(url, outp, timeout=240)
            if ok:
                got.append({'slug': slug, 'repo_file': path, 'local': str(outp), 'bytes': info,
                            'source_url': url, 'origin': 'ModelScope dataset'})
        return got

    # Prioritize slugs containing kg/relation/triple/dbpedia/wikidata/知识
    pri = [s for s in slugs if any(k in s.lower() for k in ['kg', 'graph', 'relation', 'triple', 'dbpedia', 'wiki', '知识', 'rel'])]
    ordered = pri[:18] + [s for s in slugs[:12] if s not in pri[:18]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(inspect_and_dl, ordered):
            if res:
                with lock:
                    state['kg_ms_files'].extend(res)
                save_state()
    note(f"MS KG downloaded files: {len(state['kg_ms_files'])}")

# ---------------- 1B: DBpedia SPARQL ----------------
DBP_QUERIES = [
    ('person_birthPlace', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Person ; dbo:birthPlace ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 12000"),
    ('person_deathPlace', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Person ; dbo:deathPlace ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
    ('person_occupation', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Person ; dbo:occupation ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 12000"),
    ('person_almaMater', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Person ; dbo:almaMater ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
    ('country_capital', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Country ; dbo:capital ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 4000"),
    ('country_currency', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Country ; dbo:currency ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 4000"),
    ('book_author', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Book ; dbo:author ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 10000"),
    ('book_publisher', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Book ; dbo:publisher ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
    ('city_country', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:City ; dbo:country ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 12000"),
    ('city_population', "SELECT DISTINCT ?s ?sl ?o WHERE { ?s a dbo:City ; dbo:populationTotal ?o ; rdfs:label ?sl . FILTER(lang(?sl)='en' && isLiteral(?o)) } LIMIT 12000"),
    ('person_spouse', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Person ; dbo:spouse ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 10000"),
    ('company_founder', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Company ; dbo:founder ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
    ('organisation_keyPerson', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:Organisation ; dbo:keyPerson ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
    ('writtenWork_genre', "SELECT DISTINCT ?s ?sl ?o ?ol WHERE { ?s a dbo:WrittenWork ; dbo:genre ?o ; rdfs:label ?sl . ?o rdfs:label ?ol . FILTER(lang(?sl)='en' && lang(?ol)='en') } LIMIT 8000"),
]

def fetch_dbpedia():
    def one(item):
        tag, q = item
        try:
            r = S.get('https://dbpedia.org/sparql',
                      params={'query': 'PREFIX dbo: <http://dbpedia.org/ontology/> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> ' + q,
                              'format': 'application/sparql-results+json'},
                      headers={'Accept': 'application/sparql-results+json', 'User-Agent': 'Mozilla/5.0 SXPL4D-Research'},
                      timeout=(10, 35))
            if r.status_code != 200:
                return (tag, 0, f'HTTP {r.status_code}')
            j = r.json()
            b = j.get('results', {}).get('bindings', [])
            outp = KG_DB / f'{tag}.jsonl'
            n = 0
            with open(outp, 'w', encoding='utf-8') as f:
                for row in b:
                    s_lab = row.get('sl', {}).get('value', '').strip()
                    rel = tag
                    o_val = row.get('ol', row.get('o', {})).get('value', '').strip()
                    if s_lab and o_val and len(s_lab) < 120 and len(str(o_val)) < 120:
                        f.write(json.dumps({'s': s_lab, 'r': rel, 'o': str(o_val), 's_uri': row.get('s', {}).get('value', ''),
                                           'o_uri': row.get('o', {}).get('value', ''), 'source': 'DBpedia SPARQL'}, ensure_ascii=False) + '\n')
                        n += 1
            if n > 0:
                with lock:
                    state['kg_dbpedia_files'].append({'local': str(outp), 'triples': n, 'rel': tag})
                save_state()
            return (tag, n, 'ok')
        except Exception as e:
            return (tag, 0, str(e)[:120])

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for tag, n, msg in ex.map(one, DBP_QUERIES):
            note(f'DBpedia {tag}: n={n} ({msg})')

# ---------------- 1C: Wikidata SPARQL (no label service) + wbgetentities ----------------
WD_QUERIES = [
    ('P31_P27', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 ?type . FILTER(?type IN (wd:Q5, wd:Q515)) ?s wdt:P27 ?o . } LIMIT 8000"),
    ('P31_Q5_P19', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 wd:Q5 ; wdt:P19 ?o . } LIMIT 8000"),
    ('P31_Q5_P106', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 wd:Q5 ; wdt:P106 ?o . } LIMIT 8000"),
    ('P31_Q6256_P36', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 wd:Q6256 ; wdt:P36 ?o . } LIMIT 3000"),
    ('P31_Q6256_P38', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 wd:Q6256 ; wdt:P38 ?o . } LIMIT 3000"),
    ('P31_Q571_P50', "SELECT DISTINCT ?s ?o WHERE { ?s wdt:P31 wd:Q571 ; wdt:P50 ?o . } LIMIT 8000"),
]
WD_REL_NAMES = {
    'P31_P27': 'country_of_citizenship', 'P31_Q5_P19': 'place_of_birth', 'P31_Q5_P106': 'occupation',
    'P31_Q6256_P36': 'capital_city', 'P31_Q6256_P38': 'currency', 'P31_Q571_P50': 'author',
}

def resolve_labels(qids, lang='en'):
    out = {}
    qlist = sorted(set(qids))
    for i in range(0, len(qlist), 50):
        batch = qlist[i:i+50]
        try:
            r = S.get('https://www.wikidata.org/w/api.php',
                      params={'action': 'wbgetentities', 'ids': '|'.join(batch), 'props': 'labels',
                              'languages': lang, 'format': 'json'}, timeout=(8, 20))
            if r.status_code != 200:
                continue
            ents = r.json().get('entities', {})
            for qid, ent in ents.items():
                lbl = (ent.get('labels') or {}).get(lang, {}).get('value')
                if lbl:
                    out[qid] = lbl
        except Exception:
            pass
        time.sleep(0.08)
    return out

def fetch_wikidata():
    for tag, q in WD_QUERIES:
        try:
            r = S.get('https://query.wikidata.org/sparql',
                      params={'query': q, 'format': 'json'},
                      headers={'Accept': 'application/sparql-results+json',
                               'User-Agent': 'SXPL4DResearchBot/1.0 (https://example.org/sxpl4d; academic prototype; contact: research@example.org)'},
                      timeout=(10, 35))
            if r.status_code != 200:
                note(f'Wikidata {tag} HTTP {r.status_code}')
                continue
            rows = r.json().get('results', {}).get('bindings', [])
            qids = set()
            for row in rows:
                for k in ('s', 'o'):
                    v = row.get(k, {}).get('value', '')
                    if '/entity/' in v:
                        qids.add(v.rsplit('/', 1)[-1])
            labs = resolve_labels(qids, 'en')
            zh_labs = resolve_labels(list(qids)[:1500], 'zh') if len(qids) < 6000 else {}
            outp = KG_WD / f'{tag}.jsonl'
            n = 0
            rel = WD_REL_NAMES[tag]
            with open(outp, 'w', encoding='utf-8') as f:
                for row in rows:
                    su = row.get('s', {}).get('value', '')
                    ou = row.get('o', {}).get('value', '')
                    sq = su.rsplit('/', 1)[-1] if '/entity/' in su else ''
                    oq = ou.rsplit('/', 1)[-1] if '/entity/' in ou else ''
                    sl, ol = labs.get(sq, ''), labs.get(oq, '')
                    if sl and ol:
                        f.write(json.dumps({'s': sl, 'r': rel, 'o': ol, 's_qid': sq, 'o_qid': oq,
                                            's_zh': zh_labs.get(sq, ''), 'o_zh': zh_labs.get(oq, ''),
                                            'source': 'Wikidata SPARQL'}, ensure_ascii=False) + '\n')
                        n += 1
            with lock:
                state['kg_wikidata_files'].append({'local': str(outp), 'triples': n, 'rel': rel})
            note(f'Wikidata {tag} ({rel}): n={n}, labels_resolved={len(labs)}')
        except Exception as e:
            note(f'Wikidata {tag} error: {str(e)[:120]}')

# ---------------- 2: More Gutenberg named books ----------------
GB_QUERIES = [
    # English fiction genres
    ('science fiction novel', '科幻小说 (Science fiction)'),
    ('fantasy novel', '奇幻小说 (Fantasy fiction)'),
    ('mystery detective', '侦探推理小说 (Detective & mystery fiction)'),
    ('historical novel', '历史小说 (Historical fiction)'),
    ('adventure novel', '冒险小说 (Adventure fiction)'),
    ('romance love stories', '爱情浪漫小说 (Romance fiction)'),
    ('ghost stories horror', '哥特恐怖/鬼怪小说 (Gothic & horror fiction)'),
    ('satire humorous stories', '讽刺幽默小说 (Satire & humorous fiction)'),
    ('utopia social novel', '乌托邦/社会理想小说 (Utopian fiction)'),
    ('fairy tales folklore', '童话与民间故事 (Fairy tales & folklore)'),
    ('sea stories nautical', '海洋航海冒险小说 (Sea & nautical fiction)'),
    ('spy espionage intrigue', '间谍悬疑小说 (Espionage & intrigue)'),
    ('westerns frontier', '西部拓荒小说 (Western & frontier fiction)'),
    ('family domestic fiction', '家庭伦理世情小说 (Domestic & family fiction)'),
    # Non-fiction long books for variety within books/knowledge
    ('popular science', '科普读物 (Popular science)'),
    ('natural history', '自然博物志 (Natural history)'),
    ('astronomy for beginners', '天文学入门读物 (Popular astronomy)'),
    ('history of philosophy', '哲学史著作 (History of philosophy)'),
    ('world history', '世界历史著作 (World history)'),
    ('biography memoir', '传记回忆录 (Biography & memoir)'),
    ('political economy', '政治经济学著作 (Political economy)'),
    # French, German, Spanish classics (other-language 5% bucket)
    ('Balzac', '法文现实主义小说 (Balzac, réalisme français)'),
    ('Zola', '法文自然主义小说 (Zola, naturalisme français)'),
    ('Maupassant', '法文短篇小说 (Maupassant, contes français)'),
    ('Stendhal', '法文心理历史小说 (Stendhal, roman français)'),
    ('Goethe', '德文经典文学 (Goethe, klassische deutsche Literatur)'),
    ('Schiller', '德文戏剧与叙事诗 (Schiller, deutsches Drama)'),
    ('Eichendorff', '德文浪漫主义小说 (Eichendorff, deutsche Romantik)'),
    ('Storm Theodor', '德文诗意现实主义小说 (Theodor Storm, deutscher Realismus)'),
    ('Cervantes', '西班牙文古典骑士讽刺小说 (Cervantes, novela española)'),
    ('Galdos', '西班牙文现实主义小说 (Galdós, novela realista española)'),
    ('Valera', '西班牙文文学小说 (Valera, literatura española)'),
    # Chinese public-domain / classic vernacular works (plus explicit famous titles)
    ('三國志演義', '中文历史演义小说（三国演义）'),
    ('水滸傳', '中文白话英雄传奇（水浒传）'),
    ('西遊記', '中文神魔小说（西游记）'),
    ('金瓶梅詞話', '中文明代世情小说（金瓶梅词话）'),
    ('儒林外史', '中文古典讽刺小说（儒林外史）'),
    ('紅樓夢', '中文古典章回体小说（红楼梦）'),
    ('醒世恆言', '中文白话短篇小说集（三言二拍之醒世恒言）'),
    ('警世通言', '中文白话短篇小说集（三言二拍之警世通言）'),
    ('喻世明言', '中文白话短篇小说集（三言二拍之喻世明言）'),
    ('初刻拍案驚奇', '中文白话拟话本小说（二拍之初刻拍案惊奇）'),
    ('二刻拍案驚奇', '中文白话拟话本小说（二拍之二刻拍案惊奇）'),
    ('全唐詩', '中文古典诗歌总集（全唐诗）'),
    ('唐詩三百首', '中文古典诗歌选集（唐诗三百首）'),
    ('禮記', '中文先秦礼制哲学典籍（礼记）'),
    ('孟子', '中文先秦儒家典籍（孟子）'),
    ('荀子', '中文先秦哲学典籍（荀子）'),
    ('韓非子', '中文先秦法家典籍（韩非子）'),
    ('呂氏春秋', '中文先秦杂家典籍（吕氏春秋）'),
    ('資治通鑑', '中文编年体史书（资治通鉴）'),
]

def existing_gutenberg_ids():
    ids = set()
    for p in GB_DIR.glob('pg*.txt'):
        m = re.match(r'pg(\d+)_', p.name)
        if m:
            ids.add(int(m.group(1)))
    # also scan manifests for downloaded IDs
    for mf in ('download_status.json', 'download_status_w2.json'):
        fp = MANI / mf
        if fp.exists():
            try:
                txt = fp.read_text(encoding='utf-8', errors='ignore')
                for m in re.finditer(r'/ebooks/(\d+)', txt):
                    ids.add(int(m.group(1)))
                for m in re.finditer(r'gut2::(\d+)', txt):
                    ids.add(int(m.group(1)))
            except Exception:
                pass
    return ids

def gut_search_ids(query, max_ids=8):
    out = []
    for page in (1, 2):
        try:
            r = S_HTML.get('https://www.gutenberg.org/ebooks/search/',
                           params={'query': query, 'page': page}, timeout=15)
            if r.status_code != 200:
                continue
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
        except Exception:
            pass
        if len(out) >= max_ids:
            break
    return out[:max_ids]

def fetch_gutenberg_more():
    have = existing_gutenberg_ids()
    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(gut_search_ids, q, 8) for q, _ in GB_QUERIES]
        for (q, genre), fut in zip(GB_QUERIES, futs):
            for gid, t, a in fut.result():
                if gid not in have and gid not in jobs:
                    jobs[gid] = (gid, t, a, genre)
    job_list = list(jobs.values())[:650]
    note(f'Gutenberg new candidate jobs: {len(job_list)} (already have {len(have)})')

    def dl(job):
        gid, ht, ha, genre = job
        url = f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt'
        try:
            r = S_HTML.get(url, timeout=(10, 60))
            if r.status_code != 200 or len(r.content) < 60000:
                return False
            raw = r.content.decode('utf-8-sig', errors='replace')
            head = raw[:6000]
            def field(name):
                m = re.search(rf'^{re.escape(name)}:\s*(.+)$', head, re.M)
                return m.group(1).strip() if m else ''
            title = field('Title') or ht
            author = field('Author') or ha
            lang_raw = field('Language').lower()
            lang_map = {'english': 'en', 'chinese': 'zh', 'french': 'fr', 'german': 'de', 'spanish': 'es'}
            lc = lang_map.get(lang_raw, lang_raw[:2])
            s = re.search(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
            e = re.search(r'\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
            body = raw[s.end():e.start()] if (s and e and e.start() > s.end()) else raw
            body = body.strip()
            if len(body) < 45000:
                return False
            safe = re.sub(r'[^A-Za-z0-9_\u4e00-\u9fff]+', '_', title)[:40]
            out = GB_DIR / f'pg{gid}_{safe}.txt'
            out.write_text(body, encoding='utf-8')
            rec = {'gid': gid, 'title': title, 'author': author, 'language': lc, 'lang_raw': lang_raw,
                   'genre': genre, 'path': str(out), 'bytes': len(body.encode('utf-8')),
                   'url': url, 'origin': 'Project Gutenberg'}
            with lock:
                state['books_new'] += 1
                state.setdefault('books_catalog', []).append(rec)
            return True
        except Exception:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        done = 0
        for ok in ex.map(dl, job_list):
            done += 1
            if ok:
                pass
            else:
                with lock:
                    state['books_failed'] += 1
            if done % 25 == 0:
                with open(MANI / 'gutenberg_catalog_wave3.json.tmp', 'w', encoding='utf-8') as f:
                    json.dump(state.get('books_catalog', []), f, ensure_ascii=False, indent=2)
                os.replace(MANI / 'gutenberg_catalog_wave3.json.tmp', MANI / 'gutenberg_catalog_wave3.json')
                save_state()
    with open(MANI / 'gutenberg_catalog_wave3.json', 'w', encoding='utf-8') as f:
        json.dump(state.get('books_catalog', []), f, ensure_ascii=False, indent=2)
    save_state()
    note(f"Gutenberg wave3 finished: new={state['books_new']} failed={state['books_failed']}")

if __name__ == '__main__':
    save_state()
    threads = [
        threading.Thread(target=fetch_ms_kg, name='ms_kg', daemon=True),
        threading.Thread(target=fetch_dbpedia, name='dbp', daemon=True),
        threading.Thread(target=fetch_wikidata, name='wd', daemon=True),
        threading.Thread(target=fetch_gutenberg_more, name='gb', daemon=True),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with lock:
        state['done'] = True
    save_state()
    note('ALL FETCH TASKS DONE')
