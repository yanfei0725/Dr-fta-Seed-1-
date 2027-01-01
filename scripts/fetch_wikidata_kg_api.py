"""
Real KG harvest via Wikidata official MediaWiki API (www.wikidata.org/w/api.php), CC0 license.
Uses wbgetentities in batches of 50 QIDs with props=claims|labels, languages=en|zh.
Extracts relation triples with qualifiers (start/end time P580/P582, point-in-time P585, series ordinal, etc.)
Saves raw entity records, relation triples, and provenance manifest under data/raw/structured_real/wikidata_api/.
"""
import sys, os, json, time, threading, concurrent.futures, random
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

OUT = Path(r'K:\SXPL4D\data\raw\structured_real\wikidata_api')
OUT.mkdir(parents=True, exist_ok=True)
MANI = Path(r'K:\SXPL4D\data\manifests')
API = 'https://www.wikidata.org/w/api.php'

UA = 'SXPL4D-ResearchBot/1.0 (https://example.org/sxpl4d; educational prototype; contact research@example.org)'

# Properties that are entity->entity relations (or literal values we care about)
REL_PROPS = [
    ('P27', 'country_of_citizenship'),
    ('P19', 'place_of_birth'),
    ('P20', 'place_of_death'),
    ('P106', 'occupation'),
    ('P69', 'educated_at'),
    ('P108', 'employer'),
    ('P26', 'spouse'),
    ('P22', 'father'),
    ('P25', 'mother'),
    ('P40', 'child'),
    ('P36', 'capital'),
    ('P38', 'currency'),
    ('P17', 'country'),
    ('P50', 'author'),
    ('P112', 'founded_by'),
    ('P749', 'parent_organization'),
    ('P452', 'industry'),
    ('P39', 'position_held'),
    ('P937', 'work_location'),
    ('P1412', 'language_spoken'),
    ('P463', 'member_of'),
    ('P463', 'member_of_org'),
    ('P31', 'instance_of'),
    ('P131', 'located_in_admin'),
    ('P276', 'location'),
    ('P159', 'headquarters_location'),
    ('P466', 'occupant'),
    ('P488', 'chairperson'),
    ('P6', 'head_of_government'),
    ('P35', 'head_of_state'),
    ('P1308', 'officeholder'),
    ('P547', 'commemorates'),
    ('P84', 'architect'),
    ('P176', 'manufacturer'),
    ('P178', 'developer'),
    ('P264', 'record_label'),
    ('P495', 'country_of_origin'),
    ('P495', 'country_of_origin'),
    ('P57', 'director'),
    ('P161', 'cast_member'),
    ('P571', 'inception_date'),
    ('P569', 'date_of_birth'),
    ('P570', 'date_of_death'),
    ('P577', 'publication_date'),
    ('P86', 'composer'),
    ('P175', 'performer'),
    ('P123', 'publisher'),
    ('P495', 'country_of_origin'),
]
PROP_NAME_MAP = {}
for pid, pname in REL_PROPS:
    PROP_NAME_MAP.setdefault(pid, pname)
# clean duplicates, keep canonical names
CANON = {
    'P27': 'country_of_citizenship', 'P19': 'place_of_birth', 'P20': 'place_of_death',
    'P106': 'occupation', 'P69': 'educated_at', 'P108': 'employer', 'P26': 'spouse',
    'P22': 'father', 'P25': 'mother', 'P40': 'child', 'P36': 'capital', 'P38': 'currency',
    'P17': 'country', 'P50': 'author', 'P112': 'founded_by', 'P749': 'parent_organization',
    'P452': 'industry', 'P39': 'position_held', 'P937': 'work_location', 'P1412': 'language_spoken',
    'P463': 'member_of', 'P31': 'instance_of', 'P131': 'located_in_admin', 'P276': 'location',
    'P159': 'headquarters_location', 'P6': 'head_of_government', 'P35': 'head_of_state',
    'P57': 'director', 'P161': 'cast_member', 'P571': 'inception_date', 'P569': 'date_of_birth',
    'P570': 'date_of_death', 'P577': 'publication_date', 'P86': 'composer', 'P175': 'performer',
    'P123': 'publisher', 'P495': 'country_of_origin', 'P159': 'headquarters_location',
}
DATE_PROPS = {'P571', 'P569', 'P570', 'P577'}
TIME_QUALS = {'P580': 'start_time', 'P582': 'end_time', 'P585': 'point_in_time'}

# Target entity classes for graph richness: humans, cities, countries, books, films, orgs, positions, occupations
ALLOWED_P31 = {
    'Q5', 'Q515', 'Q6256', 'Q571', 'Q11424', 'Q4830453', 'Q43229', 'Q1549591', 'Q6864', 'Q190051',
    'Q41852', 'Q15284', 'Q10841764', 'Q1762059', 'Q123705', 'Q532', 'Q3957', 'Q493522',
    'Q34627', 'Q193504', 'Q24229398', 'Q1151432', 'Q15275719',
}

lock = threading.Lock()
state = {
    'start_iso': time.strftime('%Y-%m-%d %H:%M:%S'),
    'batches_done': 0, 'batches_total_est': 0, 'batches_failed': 0,
    'raw_items_kept': 0, 'ref_qids_collected': 0, 'labels_resolved': 0,
    'triples_written': 0, 'done': False, 'notes': [],
}

def save_state():
    with lock:
        snap = dict(state)
        snap['updated_iso'] = time.strftime('%Y-%m-%d %H:%M:%S')
    tmp = MANI / 'wikidata_kg_progress.json.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MANI / 'wikidata_kg_progress.json')

def log(msg):
    with lock:
        state['notes'].append(f"{time.strftime('%H:%M:%S')} {msg}")
        state['notes'] = state['notes'][-50:]
    print(msg, flush=True)
    save_state()

tls = threading.local()
def sess():
    s = getattr(tls, 's', None)
    if s is None:
        s = requests.Session()
        s.trust_env = False
        s.headers.update({'User-Agent': UA, 'Accept': 'application/json'})
        tls.s = s
    return s

def api_get(params, tries=3):
    for t in range(tries):
        try:
            r = sess().get(API, params=params, timeout=(8, 25))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 503):
                time.sleep(2.0 * (t + 1))
            else:
                time.sleep(0.5)
        except Exception:
            time.sleep(0.6 * (t + 1))
    return None

def extract_time_str(qid_time):
    # Wikidata time format like "+1995-01-15T00:00:00Z" or "+1995-00-00T00:00:00Z"
    t = (qid_time or {}).get('time', '')
    if not t:
        return ''
    t = t.lstrip('+')
    date = t.split('T')[0]
    parts = date.split('-')
    if len(parts) == 3:
        if parts[1] == '00':
            return parts[0] + '年'
        if parts[2] == '00':
            return f"{parts[0]}年{int(parts[1])}月"
        return f"{parts[0]}年{int(parts[1])}月{int(parts[2])}日"
    return t[:10]

def extract_time_iso(qid_time):
    t = (qid_time or {}).get('time', '')
    if not t:
        return ''
    t = t.lstrip('+')
    date = t.split('T')[0]
    parts = date.split('-')
    if len(parts) == 3 and parts[1] != '00':
        return f"{parts[0]}-{parts[1]}-{parts[2]}" if parts[2] != '00' else f"{parts[0]}-{parts[1]}"
    return date if date else ''

with open(OUT / 'raw_items.jsonl', 'w', encoding='utf-8') as raw_f, \
     open(OUT / 'claims_extracted.jsonl', 'w', encoding='utf-8') as ex_f:

    # Phase 1: fetch broad QID ranges via wbgetentities batches of 50
    # Famous entities cluster in Q1..Q160000; sample all sequentially in 1800 batches
    ranges = [(1, 160000)]
    batches = []
    for lo, hi in ranges:
        for start in range(lo, hi + 1, 50):
            qids = [f'Q{i}' for i in range(start, min(start + 50, hi + 1))]
            batches.append(qids)
    state['batches_total_est'] = len(batches)
    save_state()
    log(f'Phase 1 start: {len(batches)} batches (Q1..Q160000)')

    ref_qids = set()
    kept_items = []

    def fetch_batch(qids):
        j = api_get({'action': 'wbgetentities', 'ids': '|'.join(qids), 'props': 'claims|labels',
                     'languages': 'en|zh', 'format': 'json', 'formatversion': '2'})
        if j is None or 'entities' not in j:
            return None, 0
        out_items = []
        kept = 0
        ents = j['entities']
        if isinstance(ents, list):
            it = [(e.get('id'), e) for e in ents]
        else:
            it = list(ents.items())
        for qid, e in it:
            if not qid or not isinstance(e, dict) or 'missing' in e:
                continue
            labels = e.get('labels') or {}
            en = labels.get('en', '') if isinstance(labels.get('en', ''), str) else (labels.get('en', {}) or {}).get('value', '')
            zh = labels.get('zh', '') if isinstance(labels.get('zh', ''), str) else (labels.get('zh', {}) or {}).get('value', '')
            claims = e.get('claims') or {}
            # P31 types
            p31_ids = set()
            for cl in claims.get('P31', [])[:8]:
                dv = (cl.get('mainsnak') or {}).get('datavalue') or {}
                val = dv.get('value') or {}
                if isinstance(val, dict) and 'id' in val:
                    p31_ids.add(val['id'])
            # count relation properties present
            prop_ids = [pid for pid in CANON.keys() if pid in claims and pid != 'P31']
            if not en:
                continue
            # Keep if it's an interesting typed entity OR has >= 4 distinct relations (rich hub node)
            if not (p31_ids & ALLOWED_P31) and len(set(prop_ids)) < 4:
                continue
            # Also skip pure position-type item spam? Keep positions themselves minimal; focus on instance items
            rec = {'qid': qid, 'en': en, 'zh': zh, 'p31': sorted(p31_ids), 'rels': {}}
            for pid in CANON.keys():
                clist = claims.get(pid, [])
                vals = []
                for cl in clist[:6]:
                    ms = cl.get('mainsnak') or {}
                    dv = ms.get('datavalue') or {}
                    dt = dv.get('type')
                    v = dv.get('value')
                    quals = {}
                    for qp, ql in (cl.get('qualifiers') or {}).items():
                        if qp in TIME_QUALS:
                            arr = []
                            for qv in ql[:2]:
                                qdv = qv.get('datavalue') or {}
                                tv = qdv.get('value') or {}
                                if isinstance(tv, dict) and 'time' in tv:
                                    s = extract_time_iso(tv)
                                    if s: arr.append(s)
                            if arr:
                                quals[TIME_QUALS[qp]] = arr[0]
                    if dt == 'wikibase-entityid' and isinstance(v, dict):
                        oid = v.get('id')
                        if oid:
                            vals.append({'obj_qid': oid, 'quals': quals})
                    elif dt == 'time' and isinstance(v, dict):
                        s = extract_time_iso(v)
                        if s:
                            vals.append({'lit': s, 'quals': quals})
                if vals:
                    rec['rels'][pid] = vals
            out_items.append(rec)
            kept += 1
        return out_items, kept

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_batch, b) for b in batches]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            if res is None:
                with lock:
                    state['batches_failed'] += 1
            else:
                items, kept = res
                with lock:
                    for rec in items:
                        ex_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        kept_items.append(rec)
                        for pid, vals in rec['rels'].items():
                            for v in vals:
                                if 'obj_qid' in v:
                                    ref_qids.add(v['obj_qid'])
                    state['batches_done'] += 1
                    state['raw_items_kept'] = len(kept_items)
                    state['ref_qids_collected'] = len(ref_qids)
                    if i % 40 == 0:
                        ex_f.flush()
            if i % 40 == 0:
                save_state()
    ex_f.flush()
    log(f"Phase 1 done: kept={len(kept_items)} items, unique referenced QIDs={len(ref_qids)}")

    # Phase 2: resolve labels for referenced QIDs (props=labels only, small & fast), plus fetch claims of missing hub entities
    ref_list = sorted(ref_qids)
    labels_map = {}
    def fetch_labels_batch(qids):
        j = api_get({'action': 'wbgetentities', 'ids': '|'.join(qids), 'props': 'labels',
                     'languages': 'en|zh', 'format': 'json', 'formatversion': '2'})
        out = {}
        if j and 'entities' in j:
            ents = j['entities']
            it = [(e.get('id'), e) for e in ents] if isinstance(ents, list) else list(ents.items())
            for qid, e in it:
                if not qid or not isinstance(e, dict):
                    continue
                labs = e.get('labels') or {}
                en = (labs.get('en') or {}).get('value', '')
                zh = (labs.get('zh') or {}).get('value', '')
                if en or zh:
                    out[qid] = (en or zh, zh)
        return out

    l_batches = [ref_list[i:i+50] for i in range(0, len(ref_list), 50)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for i, out in enumerate(ex.map(fetch_labels_batch, l_batches), 1):
            labels_map.update(out)
            if i % 100 == 0:
                with lock:
                    state['labels_resolved'] = len(labels_map)
                save_state()
    with lock:
        state['labels_resolved'] = len(labels_map)
    save_state()
    log(f"Phase 2 labels resolved: {len(labels_map)} / {len(ref_list)}")

    # Also build a local map of all kept items' own labels
    ent_map = {}
    for rec in kept_items:
        ent_map[rec['qid']] = (rec['en'], rec['zh'], rec['p31'])

    # Phase 3: emit flat triples with EN/ZH labels + qualifiers, and write entity summary JSONL
    with open(OUT / 'triples.jsonl', 'w', encoding='utf-8') as tf, \
         open(OUT / 'entities.jsonl', 'w', encoding='utf-8') as ef:
        for qid, (en, zh, p31) in ent_map.items():
            ef.write(json.dumps({'qid': qid, 'en': en, 'zh': zh, 'types': p31}, ensure_ascii=False) + '\n')
        n_tri = 0
        for rec in kept_items:
            sq = rec['qid']
            sen, szh = rec['en'], rec['zh']
            for pid, vals in rec['rels'].items():
                if pid == 'P31':
                    continue
                rel = CANON[pid]
                for v in vals:
                    quals = v.get('quals', {})
                    if 'lit' in v:
                        oval, ozh = v['lit'], ''
                        oq = ''
                        # only keep dates with year/month or 4-digit precision and reasonable year (<2030)
                        if not oval[:4].isdigit() or int(oval[:4]) > 2030 or int(oval[:4]) < 1:
                            continue
                    else:
                        oq = v['obj_qid']
                        ol = ent_map.get(oq)
                        if ol:
                            oval, ozh = ol[0], ol[1]
                        elif oq in labels_map:
                            oval, ozh = labels_map[oq][0], labels_map[oq][1]
                        else:
                            continue
                    if not oval or len(oval) > 80:
                        continue
                    tf.write(json.dumps({
                        's': sen, 's_zh': szh, 's_qid': sq, 'r': rel, 'p': pid,
                        'o': oval, 'o_zh': ozh, 'o_qid': oq, 'quals': quals,
                        'source': 'Wikidata API (CC0)',
                    }, ensure_ascii=False) + '\n')
                    n_tri += 1
        state['triples_written'] = n_tri
        state['done'] = True
        save_state()
    log(f"Phase 3 done: triples_written={n_tri}, entities={len(ent_map)}")
