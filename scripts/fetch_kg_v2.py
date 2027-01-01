"""
Real structured knowledge data fetcher v2 (fast channels only):
A) DBpedia SPARQL with VALUES URI point-lookups (index-based, sub-second per 100-entity batch)
   for structured properties (capital, birthPlace, country, author, etc.) + rdfs:label (en & zh).
   Entity URIs derived from real Wikipedia article titles extracted from locally downloaded Wikipedia files.
B) Probe specific known ModelScope KG / relation-extraction / NER / multi-hop QA slugs (case variants)
   and download real data files from verified matching slugs (full slug + file path recorded).
Writes status to data/manifests/kg_v2_progress.json.
"""
import sys, os, json, time, re, threading, urllib.parse, concurrent.futures
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests
import pyarrow.parquet as pq

ROOT = Path(r'K:\SXPL4D\data\raw')
SR = ROOT / 'structured_real'
DB_OUT = SR / 'dbpedia_values'
MS_OUT = SR / 'modelscope_kg'
for p in (DB_OUT, MS_OUT):
    p.mkdir(parents=True, exist_ok=True)

MANI = Path(r'K:\SXPL4D\data\manifests')
CURL = r'C:\Windows\System32\curl.exe'

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'Mozilla/5.0 (compatible; SXPL4DResearchBot/1.0)'})

lock = threading.Lock()
prog = {'start': time.strftime('%H:%M:%S'), 'ms_ok_slugs': [], 'ms_files': [], 'db_batches_ok': 0,
        'db_batches_fail': 0, 'db_triples': 0, 'titles_found': 0, 'done_a': False, 'done_b': False, 'done': False}
def save_p():
    with lock:
        prog['updated'] = time.strftime('%H:%M:%S')
    tmp = MANI / 'kg_v2_progress.json.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(prog, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MANI / 'kg_v2_progress.json')

# ---------- A1: extract real Wikipedia titles + first sentences from local parquet ----------
def collect_wikipedia_titles(max_titles=12000):
    titles_en, titles_zh = set(), set()
    files = []
    for d in (ROOT / 'general').rglob('*'):
        if d.is_file() and d.suffix.lower() == '.parquet':
            s = str(d).lower()
            if 'wikipedia' in s:
                files.append(d)
    # Also txt wiki
    txt_files = []
    for d in (ROOT / 'general').rglob('*'):
        if d.is_file() and d.suffix.lower() in ('.txt', '.jsonl'):
            s = str(d).lower()
            if 'wiki' in s or 'skypile' in s:
                txt_files.append(d)
    print(f'Wiki parquet files: {len(files)}, wiki txt files: {len(txt_files)}', flush=True)

    for p in files:
        try:
            pf = pq.ParquetFile(str(p))
            cols = pf.schema_arrow.names
            tcol = next((c for c in cols if c.lower() in ('title', 'article_title')), None)
            xcol = next((c for c in cols if c.lower() in ('text', 'content', 'text_content')), None)
            sl = str(p).lower()
            is_zh = ('zh' in sl and 'wikipedia-cn' in sl) or ('zh' in os.path.basename(p).lower())
            rem = 40000
            for batch in pf.iter_batches(batch_size=4000):
                rows = batch.to_pylist()
                for r in rows:
                    t = str(r.get(tcol) or '').strip() if tcol else ''
                    if not t or len(t) > 80 or len(t) < 2:
                        continue
                    if any(ch in t for ch in ('(', '（', ':', '：', '/', '·', '#')):
                        pass  # allow parenthetical disambiguation for wiki URI (DBpedia uses underscores)
                    if re.search(r'[\u4e00-\u9fff]', t) or is_zh:
                        titles_zh.add(t)
                    else:
                        titles_en.add(t)
                    if len(titles_en) + len(titles_zh) >= max_titles * 2:
                        break
                    rem -= 1
                if rem <= 0 or len(titles_en) + len(titles_zh) >= max_titles * 2:
                    break
        except Exception as e:
            print('parquet read err', p.name, str(e)[:80], flush=True)
        if len(titles_en) + len(titles_zh) >= max_titles * 2:
            break

    # Also clean Wiki text from txt (skypile / wikipedia-cn jsonl) for Chinese titles (lines before first space/newline or '#')
    for p in txt_files[:6]:
        try:
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                for i, line in enumerate(f):
                    if i > 80000 or len(titles_zh) >= 15000:
                        break
                    if line.startswith('{'):
                        try:
                            obj = json.loads(line)
                            txt = str(obj.get('text') or obj.get('content') or '')
                            t = str(obj.get('title') or '').strip()
                            if t and len(t) < 60:
                                titles_zh.add(t)
                        except Exception:
                            txt = line
                    else:
                        txt = line
                    m = re.match(r'^([^\s\|]{2,25})(?:\s*[（(]|是|位于|为|（)', txt.strip())
                    if m and re.search(r'[\u4e00-\u9fff]', m.group(1)):
                        titles_zh.add(m.group(1))
        except Exception:
            pass

    en_list = sorted(titles_en)[:18000]
    zh_list = sorted(titles_zh)[:18000]
    with open(DB_OUT / 'wiki_titles_sample.json', 'w', encoding='utf-8') as f:
        json.dump({'en': en_list[:3000], 'zh': zh_list[:3000]}, f, ensure_ascii=False, indent=2)
    with lock:
        prog['titles_found'] = len(en_list) + len(zh_list)
    save_p()
    print(f'Collected titles: en={len(en_list)}, zh={len(zh_list)}', flush=True)
    return en_list, zh_list

# ---------- A2: DBpedia VALUES point lookups ----------
PRED_LIST = [
    ('dbo:birthPlace', 'birthPlace'),
    ('dbo:deathPlace', 'deathPlace'),
    ('dbo:nationality', 'nationality'),
    ('dbo:country', 'country'),
    ('dbo:capital', 'capital'),
    ('dbo:currency', 'currency'),
    ('dbo:officialLanguage', 'officialLanguage'),
    ('dbo:author', 'author'),
    ('dbo:publisher', 'publisher'),
    ('dbo:genre', 'genre'),
    ('dbo:language', 'language'),
    ('dbo:spouse', 'spouse'),
    ('dbo:founder', 'founder'),
    ('dbo:location', 'location'),
    ('dbo:parentCompany', 'parentCompany'),
    ('dbo:almaMater', 'almaMater'),
]
PREFIX = ('PREFIX dbo: <http://dbpedia.org/ontology/> '
          'PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n')

def title_to_dbp_uri(title):
    # MediaWiki titles -> DBpedia resource URI convention
    t = title.strip().replace(' ', '_')
    t = t.split('#')[0]
    return 'http://dbpedia.org/resource/' + urllib.parse.quote(t, safe="_()'-.,~!$&*+")

def run_values_batches(uris, tag, per_batch=80):
    batches = [uris[i:i+per_batch] for i in range(0, len(uris), per_batch)]
    preds_str = ' '.join(f'dbo:{p.split(":")[1]}' for p, _ in PRED_LIST)
    preds_in = ', '.join(f'<{full}>' if full.startswith('http') else '' for full, _ in [])
    # map full IRI for IN filter
    pred_iris = []
    for full, _ in PRED_LIST:
        if full.startswith('dbo:'):
            pred_iris.append('<http://dbpedia.org/ontology/' + full[4:] + '>')
        else:
            pred_iris.append(full)
    pred_filter = ', '.join(pred_iris)
    label_map = dict(PRED_LIST)

    def one_batch(bi, batch):
        vals = ' '.join(f'<{u}>' for u in batch)
        q = PREFIX + f'''SELECT DISTINCT ?s ?sl ?lang ?p ?o ?ol WHERE {{
  VALUES ?s {{ {vals} }}
  ?s ?p ?o .
  FILTER(?p IN ({pred_filter}))
  ?o rdfs:label ?ol . FILTER(lang(?ol) = 'en')
  OPTIONAL {{ ?s rdfs:label ?sl . FILTER(lang(?sl) = 'en') }}
  BIND('en' AS ?lang)
}} LIMIT 8000'''
        # Add Chinese labels in a parallel second query per batch? Do single combined UNION for en/zh labels:
        q = PREFIX + f'''SELECT DISTINCT ?s ?sl ?o ?ol ?p WHERE {{
  VALUES ?s {{ {vals} }}
  ?s ?p ?o .
  FILTER(?p IN ({pred_filter}))
  ?s rdfs:label ?sl . FILTER(lang(?sl) = 'en')
  ?o rdfs:label ?ol . FILTER(lang(?ol) = 'en')
}} LIMIT 12000'''
        for attempt in range(3):
            try:
                r = S.get('https://dbpedia.org/sparql',
                          params={'query': q, 'format': 'application/sparql-results+json'},
                          headers={'Accept': 'application/sparql-results+json',
                                   'User-Agent': 'Mozilla/5.0 (compatible; SXPL4DResearch/1.0)'},
                          timeout=(10, 30))
                if r.status_code != 200:
                    time.sleep(0.8)
                    continue
                rows = r.json().get('results', {}).get('bindings', [])
                return (bi, rows, None)
            except Exception as e:
                err = str(e)[:80]
                time.sleep(0.8 * (attempt + 1))
        return (bi, [], err)

    # Chinese labels via separate lighter query? Better: fetch labels of ?o in both en and zh using GROUP_CONCAT in one query:
    # Simpler: query ?o labels with lang in ('en','zh') via FILTER(lang(?ol) IN ('en','zh'))
    def one_batch_bi(bi, batch):
        vals = ' '.join(f'<{u}>' for u in batch)
        q = PREFIX + f'''SELECT DISTINCT ?s ?o ?p ?sl ?ol WHERE {{
  VALUES ?s {{ {vals} }}
  ?s ?p ?o .
  FILTER(?p IN ({pred_filter}))
  OPTIONAL {{ ?s rdfs:label ?sl . FILTER(lang(?sl) IN ('en', 'zh')) }}
  ?o rdfs:label ?ol . FILTER(lang(?ol) IN ('en', 'zh'))
}} LIMIT 16000'''
        err = ''
        for attempt in range(3):
            try:
                r = S.get('https://dbpedia.org/sparql',
                          params={'query': q, 'format': 'application/sparql-results+json'},
                          headers={'Accept': 'application/sparql-results+json',
                                   'User-Agent': 'Mozilla/5.0 (compatible; SXPL4DResearch/1.0)'},
                          timeout=(8, 25))
                if r.status_code != 200:
                    time.sleep(0.8)
                    continue
                rows = r.json().get('results', {}).get('bindings', [])
                return (bi, rows, None)
            except Exception as e:
                err = str(e)[:80]
                time.sleep(0.8 * (attempt + 1))
        return (bi, [], err)

    all_triples = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(one_batch_bi, i, b) for i, b in enumerate(batches)]
        for fut in concurrent.futures.as_completed(futs):
            bi, rows, err = fut.result()
            with lock:
                if err or not rows:
                    prog['db_batches_fail'] += 1
                else:
                    prog['db_batches_ok'] += 1
                # Group labels per (s_uri, o_uri, p)
                sl_en, sl_zh, ol_en, ol_zh = {}, {}, {}, {}
                for row in rows:
                    su = row['s']['value']
                    ou = row['o']['value']
                    if su not in sl_en and ou not in ol_en:
                        pass
                # simpler: build dict per (s_uri, p) label pairs via nested loop aggregated into dict keyed (s,o,p)
                agg = {}
                for row in rows:
                    su = row['s']['value']
                    ou = row['o']['value']
                    pu = row['p']['value']
                    sl = (row.get('sl') or {}).get('value', '')
                    ol = (row.get('ol') or {}).get('value', '')
                    key = (su, ou, pu)
                    e = agg.setdefault(key, {'se': '', 'sz': '', 'oe': '', 'oz': ''})
                    if sl:
                        if all(ord(c) < 0x2E80 for c in sl):
                            e['se'] = sl
                        else:
                            e['sz'] = sl
                    if ol:
                        if all(ord(c) < 0x2E80 for c in ol):
                            e['oe'] = ol
                        else:
                            e['oz'] = ol
                p_short = {full: name for full, name in PRED_LIST}
                for (su, ou, pu), d in agg.items():
                    full_p = pu
                    rname = label_map.get('dbo:' + pu.rsplit('/', 1)[-1], pu.rsplit('/', 1)[-1])
                    se = d['se'] or urllib.parse.unquote(su.rsplit('/', 1)[-1]).replace('_', ' ')
                    oe = d['oe'] or urllib.parse.unquote(ou.rsplit('/', 1)[-1]).replace('_', ' ')
                    if se and oe:
                        all_triples.append({'s': se, 's_zh': d['sz'], 'r': rname, 'p': rname,
                                            'o': oe, 'o_zh': d['oz'], 's_uri': su, 'o_uri': ou,
                                            'source': 'DBpedia SPARQL VALUES point-query'})
                if (prog['db_batches_ok'] + prog['db_batches_fail']) % 20 == 0:
                    prog['db_triples'] = len(all_triples)
                    save_p()
    outp = DB_OUT / f'dbpedia_values_{tag}.jsonl'
    with open(outp, 'w', encoding='utf-8') as f:
        for t in all_triples:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
    with lock:
        prog['db_triples'] += 0
        prog['done_' + tag] = True
    save_p()
    print(f'DBpedia VALUES {tag} done: {len(all_triples)} triples from {len(batches)} batches', flush=True)

def task_dbpedia():
    en_t, zh_t = collect_wikipedia_titles(12000)
    # DBpedia English endpoint maps best to English Wikipedia titles; also try Chinese titles on English DBpedia
    # (many Chinese wiki titles exist via interlanguage links on DBpedia - also try dbpedia zh endpoint? Stick to en DBpedia for en_t, plus known zh pinyin/romanized skipped)
    if en_t:
        run_values_batches([title_to_dbp_uri(t) for t in en_t[:14000]], 'en', per_batch=80)

# ---------- B: ModelScope specific KG / relation / multi-hop slugs ----------
def ms_tree(slug, root=''):
    try:
        r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree',
                  params={'Revision': 'master', 'Root': root}, timeout=12)
        j = r.json()
        if j.get('Code') == 200:
            return (j.get('Data') or {}).get('Files') or []
    except Exception:
        pass
    return []

def ms_walk(slug, root='', depth=0):
    if depth > 3:
        return []
    out = []
    for f in ms_tree(slug, root):
        if f.get('Type') == 'tree' or f.get('IsDir'):
            out.extend(ms_walk(slug, f.get('Path', ''), depth + 1))
        else:
            out.append(f)
    return out

CANDIDATE_MS_SLUGS = [
    # Multi-hop QA / KG QA / relation extraction / NER (well-known datasets mirrored on ModelScope)
    'modelscope/hotpot_qa', 'AI-ModelScope/hotpot_qa', 'modelscope/hotpotqa', 'AI-ModelScope/hotpotqa',
    'opencompass/hotpotqa', 'opencompass/HotpotQA', 'opencompass/musique', 'opencompass/2wikimultihopqa',
    'AI-ModelScope/2wikimultihopqa', 'AI-ModelScope/MuSiQue', 'AI-ModelScope/musique',
    'modelscope/babi', 'AI-ModelScope/babi', 'AI-ModelScope/bAbI', 'modelscope/bAbI',
    'opencompass/babi', 'AI-ModelScope/narrativeqa', 'opencompass/narrativeqa',
    'modelscope/clue', 'AI-ModelScope/CLUE', 'CLUE/CLUE', 'cluebenchmark/CLUE', 'cluebenchmark/clue',
    'modelscope/msra_ner', 'AI-ModelScope/msra_ner', 'modelscope/msra-ner', 'AI-ModelScope/MSRA-NER',
    'AI-ModelScope/msra', 'modelscope/msra', 'AI-ModelScope/conll2003', 'modelscope/conll2003',
    'AI-ModelScope/ontonotes5', 'modelscope/ontonotes5', 'AI-ModelScope/weibo_ner',
    'modelscope/duie', 'AI-ModelScope/duie', 'AI-ModelScope/DuIE', 'modelscope/DuIE2.0',
    'modelscope/cn-dbpedia', 'AI-ModelScope/cn-dbpedia', 'modelscope/kg', 'AI-ModelScope/kg',
    'modelscope/knowledge-graph', 'AI-ModelScope/knowledge-graph', 'modelscope/relation_extraction',
    'AI-ModelScope/relation_extraction', 'modelscope/relation-extraction',
    'AI-ModelScope/KILT', 'modelscope/kilt', 'AI-ModelScope/kilt',
    'AI-ModelScope/TriviaQA', 'modelscope/triviaqa', 'AI-ModelScope/trivia_qa', 'opencompass/triviaqa',
    'AI-ModelScope/NaturalQuestions', 'modelscope/natural_questions', 'AI-ModelScope/natural_questions',
    'opencompass/natural_question', 'opencompass/nq', 'AI-ModelScope/nq',
    'modelscope/squad', 'AI-ModelScope/SQuAD2.0', 'modelscope/squad2.0', 'AI-ModelScope/squad_v2',
    'AI-ModelScope/race', 'modelscope/race', 'opencompass/race',
    'AI-ModelScope/MuSR', 'AI-ModelScope/musr', 'modelscope/MuSR',
    'AI-ModelScope/big-bench-hard', 'modelscope/big-bench-hard', 'AI-ModelScope/BBH', 'opencompass/BBH',
    'modelscope/logiQA', 'AI-ModelScope/logiQA', 'modelscope/logiqa2.0', 'AI-ModelScope/LogiQA2',
    'AI-ModelScope/ReClor', 'modelscope/reclor', 'opencompass/ReCLOR',
    'AI-ModelScope/WinoGrande', 'modelscope/winogrande', 'opencompass/winogrande',
    'AI-ModelScope/CosmosQA', 'modelscope/cosmosqa', 'AI-ModelScope/copa',
    'AI-ModelScope/FB15k-237', 'modelscope/fb15k', 'modelscope/wn18',
    'modelscope/GraphQA', 'AI-ModelScope/graphqa', 'modelscope/graph_qa', 'AI-ModelScope/GraphWiz',
    'AI-ModelScope/graphwiz', 'modelscope/NLGraph', 'AI-ModelScope/nlgraph',
]

def task_ms_slugs():
    ok_slugs = []
    def probe(sl):
        try:
            r = S.get(f'https://www.modelscope.cn/api/v1/datasets/{sl}', timeout=8)
            j = r.json()
            if j.get('Code') == 200 and j.get('Data'):
                return sl, True
        except Exception:
            pass
        return sl, False
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for sl, ok in ex.map(probe, CANDIDATE_MS_SLUGS):
            if ok:
                ok_slugs.append(sl)
    with lock:
        prog['ms_ok_slugs'] = sorted(ok_slugs)
    save_p()
    print('Verified MS slugs:', ok_slugs, flush=True)

    def fetch_one(sl):
        files = ms_walk(sl)
        good = []
        for f in files:
            nm = f.get('Name', '').lower()
            sz = int(f.get('Size') or 0)
            if nm.endswith(('.json', '.jsonl', '.csv', '.tsv', '.txt')) and 5_000 < sz <= 150_000_000 and 'readme' not in nm:
                good.append((f.get('Path', ''), sz))
        if not good:
            return []
        # Prefer train files or first 2 files, max 150MB per slug
        good.sort(key=lambda x: (0 if 'train' in x[0].lower() else 1, x[1]))
        picked = []
        tot = 0
        for pth, sz in good:
            if tot + sz <= 150_000_000 and len(picked) < 3:
                picked.append((pth, sz))
                tot += sz
        res = []
        sdir = MS_OUT / sl.replace('/', '__')
        for pth, sz in picked:
            url = f'https://www.modelscope.cn/datasets/{sl}/resolve/master/{pth}'
            out = sdir / pth.replace('/', '__')
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(out) + '.part'
            import subprocess
            r = subprocess.run([CURL, '-sS', '-L', '--fail', '--connect-timeout', '15', '--max-time', '180', '-o', tmp, url],
                               capture_output=True)
            if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 5000:
                os.replace(tmp, out)
                res.append({'slug': sl, 'repo_file': pth, 'local': str(out), 'bytes': os.path.getsize(out), 'url': url})
            elif os.path.exists(tmp):
                try: os.remove(tmp)
                except Exception: pass
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_one, ok_slugs):
            if res:
                with lock:
                    prog['ms_files'].extend(res)
                save_p()
    with lock:
        prog['done_b'] = True
    save_p()
    print(f"MS fetch done: slugs_ok={len(ok_slugs)}, files={len(prog['ms_files'])}", flush=True)

if __name__ == '__main__':
    ta = threading.Thread(target=task_dbpedia, daemon=True)
    tb = threading.Thread(target=task_ms_slugs, daemon=True)
    ta.start(); tb.start()
    ta.join(); tb.join()
    with lock:
        prog['done'] = True
    save_p()
    print('KG_V2 ALL DONE', flush=True)
