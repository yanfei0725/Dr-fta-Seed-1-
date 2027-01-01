import json, time, urllib.parse, urllib.request, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT = Path(r'K:\SXPL4D\data\raw\structured_real')
LOG = open(r'K:\SXPL4D\runs\kg_fast3.log', 'w', encoding='utf-8')
def log(msg):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    LOG.write(s + '\n'); LOG.flush()
    print(s, flush=True)

def fetch_json(url, timeout=12, retries=3):
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'SXPL4D-research/1.0 (educational prototype; contact: local)'} )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:
            if k == retries - 1:
                return None
            time.sleep(0.6 * (k + 1))
    return None

# 1) Collect QIDs from claims_extracted.jsonl
claims_file = OUT / 'wikidata_api' / 'claims_extracted.jsonl'
qids = set()
items = []
with open(claims_file, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        items.append(d)
        if 'qid' in d: qids.add(d['qid'])
        for p, arr in (d.get('rels') or {}).items():
            for ent in arr:
                if 'obj_qid' in ent: qids.add(ent['obj_qid'])
qlist = sorted(qids)
log(f'Loaded {len(items)} wikidata items, unique QIDs to label: {len(qlist)}')

labels = {}
if qlist:
    batches = [qlist[i:i+40] for i in range(0, len(qlist), 40)]
    done = 0
    def get_labels(batch):
        ids = '|'.join(batch)
        url = f'https://www.wikidata.org/w/api.php?action=wbgetentities&ids={ids}&props=labels&languages=en|zh&format=json'
        return fetch_json(url, timeout=12, retries=2)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(get_labels, b) for b in batches]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res and 'entities' in res:
                for qid, ent in res['entities'].items():
                    lab = {}
                    lmap = ent.get('labels') or {}
                    if 'en' in lmap: lab['en'] = lmap['en']['value']
                    if 'zh' in lmap: lab['zh'] = lmap['zh']['value']
                    labels[qid] = lab
            if done % 20 == 0:
                log(f'label batches {done}/{len(batches)}, resolved={len(labels)}')

with open(OUT / 'wikidata_api' / 'qid_labels.json', 'w', encoding='utf-8') as f:
    json.dump(labels, f, ensure_ascii=False)
log(f'Resolved {len(labels)}/{len(qlist)} QID labels')

# Save labeled triples from wikidata claims (with qualifiers like start_time/end_time)
wd_triples = []
PROP_MAP = {
    'P27': ('country of citizenship', '国籍'),
    'P19': ('place of birth', '出生地'),
    'P20': ('place of death', '逝世地'),
    'P106': ('occupation', '职业'),
    'P69': ('educated at', '毕业院校'),
    'P108': ('employer', '雇主'),
    'P26': ('spouse', '配偶'),
    'P937': ('work location', '工作地点'),
    'P1412': ('languages spoken', '使用语言'),
    'P463': ('member of', '所属组织'),
    'P31': ('instance of', '实例类型'),
    'P40': ('child', '子女'),
}
def fmt_val(ent, lang='en'):
    if 'lit' in ent:
        v = ent['lit']
        return v[:4] if len(v) >= 4 and v[:4].isdigit() else v
    q = ent.get('obj_qid')
    lab = labels.get(q, {})
    return lab.get(lang) or lab.get('en') or q

for d in items:
    en_name = d.get('en') or d.get('qid')
    zh_name = d.get('zh') or en_name
    rels = d.get('rels') or {}
    for p, arr in rels.items():
        if p not in PROP_MAP: continue
        pen, pzh = PROP_MAP[p]
        for ent in arr:
            qid_obj = ent.get('obj_qid')
            if qid_obj and qid_obj not in labels: continue
            o_en = fmt_val(ent, 'en')
            o_zh = fmt_val(ent, 'zh')
            if o_en.startswith('Q') and o_en[1:].isdigit(): continue
            quals = ent.get('quals') or {}
            st = quals.get('start_time')
            et = quals.get('end_time')
            wd_triples.append({
                's': en_name, 's_zh': zh_name, 'p': pen, 'p_zh': pzh, 'p_id': p,
                'o': o_en, 'o_zh': o_zh, 'start_time': st, 'end_time': et,
                's_qid': d.get('qid'), 'o_qid': qid_obj, 'source': 'Wikidata API claims_extracted'
            })

with open(OUT / 'wikidata_api' / 'wd_triples_labeled.jsonl', 'w', encoding='utf-8') as f:
    for t in wd_triples:
        f.write(json.dumps(t, ensure_ascii=False) + '\n')
log(f'Saved {len(wd_triples)} labeled Wikidata triples with qualifiers')

# 2) DBpedia single-predicate fast queries with labels
DB_PROPS = [
    ('birthPlace', 'dbo'), ('deathPlace', 'dbo'), ('nationality', 'dbo'), ('country', 'dbo'),
    ('capital', 'dbo'), ('currency', 'dbo'), ('officialLanguage', 'dbo'), ('author', 'dbo'),
    ('publisher', 'dbo'), ('genre', 'dbo'), ('spouse', 'dbo'), ('founder', 'dbo'),
    ('location', 'dbo'), ('parentCompany', 'dbo'), ('almaMater', 'dbo'), ('director', 'dbo'),
    ('industry', 'dbo'), ('owner', 'dbo'), ('writer', 'dbo'), ('composer', 'dbo'),
]
db_out_dir = OUT / 'dbpedia_sparql'
db_out_dir.mkdir(exist_ok=True)

def run_db_pred(args):
    prop, prefix = args
    uri = f'http://dbpedia.org/ontology/{prop}' if prefix == 'dbo' else f'http://dbpedia.org/property/{prop}'
    q = f'''
PREFIX dbo: <http://dbpedia.org/ontology/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?s ?o ?sl ?ol WHERE {{
  ?s <{uri}> ?o .
  FILTER(isIRI(?s) && isIRI(?o))
  FILTER(regex(str(?s), "^http://dbpedia.org/resource/"))
  FILTER(regex(str(?o), "^http://dbpedia.org/resource/"))
  OPTIONAL {{ ?s rdfs:label ?sl . FILTER(lang(?sl) = "en") }}
  OPTIONAL {{ ?o rdfs:label ?ol . FILTER(lang(?ol) = "en") }}
}} LIMIT 1200'''
    url = 'https://dbpedia.org/sparql?query=' + urllib.parse.quote(q) + '&format=application%2Fsparql-results%2Bjson'
    res = fetch_json(url, timeout=20, retries=3)
    rows = []
    if res and 'results' in res:
        for b in res['results'].get('bindings', []):
            s_uri = b['s']['value']
            o_uri = b['o']['value']
            s_lab = b.get('sl', {}).get('value') or urllib.parse.unquote(s_uri.split('/')[-1]).replace('_', ' ')
            o_lab = b.get('ol', {}).get('value') or urllib.parse.unquote(o_uri.split('/')[-1]).replace('_', ' ')
            if s_lab and o_lab and len(s_lab) < 120 and len(o_lab) < 120:
                rows.append({'s': s_lab, 'r': prop, 'o': o_lab, 's_uri': s_uri, 'o_uri': o_uri, 'source': f'DBpedia SPARQL single-predicate {prefix}:{prop}'})
    with open(db_out_dir / f'{prop}_full.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return prop, len(rows)

tot_db = 0
with ThreadPoolExecutor(max_workers=3) as ex:
    futs = {ex.submit(run_db_pred, pr): pr for pr in DB_PROPS}
    for fut in as_completed(futs):
        prop, n = fut.result()
        tot_db += n
        log(f'DBpedia {prop}: {n} triples (total so far {tot_db})')

log(f'DONE KG fast3: wikidata labeled={len(wd_triples)}, dbpedia total={tot_db}')
