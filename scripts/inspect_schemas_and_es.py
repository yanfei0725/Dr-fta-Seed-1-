import sys, glob, os, json, csv, subprocess
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import pyarrow.parquet as pq

out = {}
files = [
    ('starcoder_python', r'K:\SXPL4D\data\raw\code\modelscope\AI-ModelScope__starcoderdata\python__train-00000-of-00059.parquet'),
    ('wiki_zh', r'K:\SXPL4D\data\raw\general\modelscope\AI-ModelScope__wikipedia\20231101.zh__train-00000-of-00006.parquet'),
]
for pat in [r'K:\SXPL4D\data\raw\knowledge_sci\opencsg__chinese-cosmopedia\*.parquet',
            r'K:\SXPL4D\data\raw\knowledge_sci\AI-ModelScope__fineweb-edu\*.parquet',
            r'K:\SXPL4D\data\raw\math_logic\AI-ModelScope__NuminaMath-CoT\*.parquet']:
    g = glob.glob(pat)
    if g:
        files.append((os.path.basename(os.path.dirname(g[0])), g[0]))

for name, p in files:
    pf = pq.ParquetFile(p)
    info = {'path': p, 'cols': pf.schema_arrow.names, 'num_rows': pf.metadata.num_rows, 'size_mb': round(os.path.getsize(p)/1e6, 1)}
    for batch in pf.iter_batches(batch_size=2):
        info['sample'] = [{kk: (str(vv)[:250] if vv is not None else None) for kk, vv in row.items()} for row in batch.to_pylist()]
        break
    out[name] = info

# jsonl samples
jsonls = [
    ('skypile', r'K:\SXPL4D\data\raw\general\modelscope\AI-ModelScope__SkyPile-150B\data__2021-43_zh_head_0000.jsonl'),
    ('matrix_en', r'K:\SXPL4D\data\raw\general\modelscope\M-A-P__Matrix\A_cc_en_sample_0MB_400MB.part.jsonl'),
    ('wiki_cn_filtered', r'K:\SXPL4D\data\raw\general\modelscope\AI-ModelScope__wikipedia-cn-20230720-filtered\wikipedia-cn-20230720-filtered.jsonl'),
    ('firefly', r'K:\SXPL4D\data\raw\dialogue\AI-ModelScope__Firefly-train-1.1M\firefly-train-1.1M.jsonl'),
    ('sharegpt_en', r'K:\SXPL4D\data\raw\dialogue\AI-ModelScope__sharegpt_gpt4\sharegpt_V3_format.jsonl'),
    ('mathinstruct', r'K:\SXPL4D\data\raw\math_logic\AI-ModelScope__MathInstruct\MathInstruct.jsonl'),
    ('metamath', r'K:\SXPL4D\data\raw\math_logic\AI-ModelScope__MetaMathQA\default_train.jsonl'),
    ('coig_leetcode', r'K:\SXPL4D\data\raw\code\AI-ModelScope__COIG\leetcode_instructions.jsonl'),
    ('coig_exam', r'K:\SXPL4D\data\raw\knowledge_sci\AI-ModelScope__COIG\exam_instructions.jsonl'),
]
import glob as g2
for name, p in jsonls:
    if not os.path.exists(p):
        out[name] = {'missing': p}
        continue
    rows = []
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        for _ in range(2):
            line = f.readline()
            if not line: break
            try:
                d = json.loads(line)
                rows.append({k: (str(v)[:200]) for k, v in d.items()})
            except Exception as e:
                rows.append({'parse_err': str(e), 'raw': line[:150]})
    out[name] = {'size_mb': round(os.path.getsize(p)/1e6, 1), 'sample': rows}

# csv samples (alpaca, ultrachat, musr)
csvs = [
    ('ultrachat', r'K:\SXPL4D\data\raw\dialogue\AI-ModelScope__ultrachat_200k'),
    ('alpaca_en', r'K:\SXPL4D\data\raw\dialogue\AI-ModelScope__alpaca-gpt4-data-en\train.csv'),
    ('alpaca_zh', r'K:\SXPL4D\data\raw\dialogue\AI-ModelScope__alpaca-gpt4-data-zh\train.csv'),
    ('musr_placements', r'K:\SXPL4D\data\raw\structured_real\modelscope_kg\AI-ModelScope__MuSR\object_placements.csv'),
]
for name, p in csvs:
    if os.path.isdir(p):
        g = sorted(g2.glob(os.path.join(p, '*.csv')))
        p = g[0] if g else p
    if not os.path.isfile(p):
        out[name] = {'missing_dir_or_file': p}
        continue
    with open(p, 'r', encoding='utf-8', errors='ignore', newline='') as f:
        r = csv.reader(f)
        hdr = next(r, None)
        rows = [next(r, None) for _ in range(2)]
    out[name] = {'path': p, 'size_mb': round(os.path.getsize(p)/1e6, 1), 'header': hdr, 'rows': [[str(c)[:150] for c in row] if row else None for row in rows]}

# DBpedia + wikidata samples
for name, p in [
    ('dbpedia_birthPlace', r'K:\SXPL4D\data\raw\structured_real\dbpedia_sparql\birthPlace_full.jsonl'),
    ('wikidata_labeled', r'K:\SXPL4D\data\raw\structured_real\wikidata_api\wd_triples_labeled.jsonl'),
]:
    rows = []
    if os.path.exists(p):
        with open(p, 'r', encoding='utf-8') as f:
            for _ in range(3):
                l = f.readline()
                if l: rows.append(json.loads(l))
    out[name] = rows

with open(r'K:\SXPL4D\runs\raw_schemas.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
for k, v in out.items():
    print('===', k, '===')
    print(json.dumps(v, ensure_ascii=False)[:600])

print('=== Everything scan: big txt/md/doc/epub/pdf on all drives (outside SXPL4D) ===')
ES = r'C:\Users\Administrator\.cargo\bin\es.exe'
for q in ['ext:txt size:>1mb', 'ext:epub', '小说 ext:txt', 'ext:md size:>500kb']:
    try:
        p = subprocess.run([ES, '-n', '25', q], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=15)
        lines = [l for l in p.stdout.splitlines() if 'SXPL4D' not in l][:25]
        print(f'[ES query {q}] ({len(lines)} shown):')
        for l in lines[:15]:
            print('   ', l)
    except Exception as e:
        print(f'[ES query {q}] err: {e}')
