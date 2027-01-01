import json

p1 = r'K:\SXPL4D\data\raw\structured_real\wikidata_api\wd_triples_labeled.jsonl'
rows = [json.loads(l) for l in open(p1, encoding='utf-8') if l.strip()]
with_time = [r for r in rows if r.get('start_time') or r.get('end_time')]
print('wd total:', len(rows), 'with start/end time:', len(with_time))
for r in with_time[:6]:
    print('  WT:', {k: r.get(k) for k in ('s','s_zh','p','p_zh','p_id','o','o_zh','start_time','end_time')})
props = {}
for r in rows:
    props[(r.get('p_id'), r.get('p_zh') or r.get('p'))] = props.get((r.get('p_id'), r.get('p_zh') or r.get('p')), 0) + 1
print('wd prop counts:', sorted(props.items(), key=lambda x: -x[1])[:25])

p2 = r'K:\SXPL4D\data\raw\structured_real\wikidata_api\claims_extracted.jsonl'
crows = [json.loads(l) for l in open(p2, encoding='utf-8') if l.strip()]
print('claims rows:', len(crows), 'keys sample:', list(crows[0].keys()))
print('claims[0]:', str(crows[0])[:700])

p3 = r'K:\SXPL4D\data\raw\structured_real\dbpedia_sparql\capital_full.jsonl'
db = [json.loads(l) for l in open(p3, encoding='utf-8') if l.strip()]
print('dbpedia sample:', db[:3])

p4 = r'K:\SXPL4D\data\raw\structured_real\dbpedia_values\wiki_titles_sample.json'
wt = json.load(open(p4, encoding='utf-8'))
print('wiki_titles type:', type(wt), 'keys/len:', list(wt.keys())[:5] if isinstance(wt, dict) else len(wt))
if isinstance(wt, dict):
    for k in list(wt.keys())[:3]:
        print('  ', k, str(wt[k])[:200])

# Check COIG exam math rows count estimate and firefly NLI counts on sample
fe = open(r'K:\SXPL4D\data\raw\dialogue\modelscope\AI-ModelScope__Firefly-train-1.1M\firefly-train-1.1M.jsonl', encoding='utf-8')
kinds = {}
for i, l in enumerate(fe):
    if i >= 60000: break
    try:
        d = json.loads(l)
        k = d.get('kind')
        kinds[k] = kinds.get(k, 0) + 1
        if k == 'NLI' and kinds[k] <= 3:
            print('NLI sample:', {kk: str(vv)[:140] for kk, vv in d.items()})
    except Exception:
        pass
print('firefly first 60k kinds:', sorted(kinds.items(), key=lambda x: -x[1])[:20])
