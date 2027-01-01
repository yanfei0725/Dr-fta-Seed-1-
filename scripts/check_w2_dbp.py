import sys, os, re, json
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests
S = requests.Session(); S.trust_env = False
r = S.get('https://databus.dbpedia.org/dbpedia/mappings/mappingbased-literals/', timeout=15)
hrefs = re.findall(r'href="([^"]+)"', r.text)
print('hrefs sample:', hrefs[:40])
# Databus API search for artifacts
r2 = S.get('https://databus.dbpedia.org/api/search', params={'query': 'mappingbased-literals', 'limit': 5}, timeout=15)
j = r2.json()
docs = j.get('docs', [])
print('docs count:', len(docs))
for d in docs[:3]:
    print('doc keys:', list(d.keys()))
    for k in ('id', 'artifact', 'group', 'version', 'title'):
        if k in d: print(' ', k, '=', str(d[k])[:120])
