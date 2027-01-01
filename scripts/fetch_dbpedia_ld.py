import sys, os, re, json, bz2, subprocess
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

S = requests.Session(); S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0 (academic prototype)'})
CURL = r'C:\Windows\System32\curl.exe'
OUT = r'K:\SXPL4D\data\raw\structured_real\dbpedia'
os.makedirs(OUT, exist_ok=True)

# Query databus API for official dbpedia namespace artifacts (publisher == dbpedia)
for art in ['mappingbased-literals', 'mappingbased-objects', 'labels']:
    group = 'mappings' if art.startswith('mappingbased') else 'generic'
    found = []
    # Databus API can filter by query string matching exact id pattern
    for q in [f'dbpedia {art}', art]:
        r = S.get('https://databus.dbpedia.org/api/search', params={'query': q, 'limit': 100}, timeout=15)
        docs = r.json().get('docs', [])
        for d in docs:
            idl = d.get('id', [''])[0]
            if f'/dbpedia/{group}/{art}/' in idl:
                found.append(idl)
        if found:
            break
    found = sorted(set(found), reverse=True)
    print(f'Artifact {art}: found {len(found)} official version ids, top={found[:3]}', flush=True)
    for vid in found[:4]:
        # Fetch DataID JSON-LD
        try:
            r = S.get(vid, headers={'Accept': 'application/ld+json'}, timeout=15)
            ld = r.json()
            graph = ld.get('@graph', [])
            downloads = []
            for node in graph:
                dl = node.get('https://w3id.org/databus#downloadURL') or node.get('databus:downloadURL') or node.get('downloadURL')
                if isinstance(dl, list):
                    for x in dl:
                        val = x.get('@id') if isinstance(x, dict) else str(x)
                        downloads.append(val)
                elif isinstance(dl, str):
                    downloads.append(dl)
                elif isinstance(dl, dict) and '@id' in dl:
                    downloads.append(dl['@id'])
            # Filter target language files (en / zh for literals, en for objects, en labels)
            want_langs = ['lang=en', 'lang=zh'] if art != 'mappingbased-objects' else ['lang=en']
            picked = []
            for u in downloads:
                if not u: continue
                fn = u.split('/')[-1]
                for wl in want_langs:
                    if wl in fn and fn.endswith('.ttl.bz2') and 'mappings' not in fn[-10:]:
                        # avoid picking en-gb for en
                        if wl == 'lang=en' and ('lang=en-gb' in fn or 'lang=en-us' in fn or 'enwiki' in fn and 'lang=en' not in fn):
                            if 'lang=en-gb' in fn or 'lang=en-us' in fn:
                                continue
                        picked.append((fn, u))
                        break
            # unique by fn
            seen = set(); uniq = []
            for fn, u in picked:
                if fn not in seen:
                    seen.add(fn); uniq.append((fn, u))
            print(f'  {vid} => {len(downloads)} total files, selected {len(uniq)}: {[x[0] for x in uniq]}', flush=True)
            for fn, u in uniq:
                dest = os.path.join(OUT, fn)
                if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
                    continue
                p = subprocess.run([CURL, '-sS', '-L', '--fail', '--connect-timeout', '10', '--max-time', '600', '-o', dest, u], capture_output=True)
                print(f'    download {fn} rc={p.returncode} size={os.path.getsize(dest) if os.path.exists(dest) else 0}', flush=True)
            if picked:
                break
        except Exception as e:
            print('  err', vid, str(e)[:100], flush=True)

# Write summary of what exists in structured_real
summary = {}
for root, _, files in os.walk(r'K:\SXPL4D\data\raw\structured_real'):
    for f in files:
        p = os.path.join(root, f)
        summary[p] = os.path.getsize(p)
with open(r'K:\SXPL4D\data\manifests\structured_real_files.json', 'w') as f:
    json.dump(summary, f, indent=2)
print('structured_real files:', {k.split('structured_real')[-1]: round(v/1e6, 2) for k, v in summary.items()}, flush=True)
