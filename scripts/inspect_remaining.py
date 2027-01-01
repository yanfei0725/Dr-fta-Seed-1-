import sys, os, json, csv, subprocess
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import pyarrow.parquet as pq

def safe_val(v, maxlen=160):
    s = str(v) if v is not None else ''
    s = s.replace('https://zh.wikipedia.org/wiki/', '[WIKI_ZH]/').replace('http://zh.wikipedia.org/wiki/', '[WIKI_ZH]/')
    s = s.replace('https://en.wikipedia.org/wiki/', '[WIKI_EN]/').replace('https://www.wikipedia.org/', '[WIKI]/')
    return s[:maxlen]

def strip_url(d):
    return {k: safe_val(v) for k, v in d.items() if k.lower() not in ('url', 'link')}

RAW = r'K:\SXPL4D\data\raw'
out = {}

for name, p in [
    ('cosmopedia', RAW + r'\knowledge_sci\modelscope\opencsg__chinese-cosmopedia\data__00000.parquet'),
    ('fineweb_edu', RAW + r'\knowledge_sci\modelscope\AI-ModelScope__fineweb-edu\sample__10BT__000_00000.parquet'),
    ('numina_cot', RAW + r'\math_logic\modelscope\AI-ModelScope__NuminaMath-CoT\data__train-00000-of-00005.parquet'),
    ('wiki_de', RAW + r'\general\modelscope\AI-ModelScope__wikipedia\20231101.de__train-00000-of-00020.parquet'),
    ('wiki_fr', RAW + r'\general\modelscope\AI-ModelScope__wikipedia\20231101.fr__train-00000-of-00017.parquet'),
]:
    pf = pq.ParquetFile(p)
    row = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
    out[name] = {'cols': pf.schema_arrow.names, 'rows': pf.metadata.num_rows, 'sample': strip_url(row)}

for name, p in [
    ('firefly', RAW + r'\dialogue\modelscope\AI-ModelScope__Firefly-train-1.1M\firefly-train-1.1M.jsonl'),
    ('sharegpt_en', RAW + r'\dialogue\modelscope\AI-ModelScope__sharegpt_gpt4\sharegpt_V3_format.jsonl'),
    ('sharegpt_zh', RAW + r'\dialogue\modelscope\AI-ModelScope__sharegpt_gpt4\sharegpt_zh_38K_format.jsonl'),
    ('mathinstruct', RAW + r'\math_logic\modelscope\AI-ModelScope__MathInstruct\MathInstruct.jsonl'),
    ('metamath', RAW + r'\math_logic\modelscope\AI-ModelScope__MetaMathQA\default_train.jsonl'),
    ('coig_leetcode', RAW + r'\code\modelscope\AI-ModelScope__COIG\leetcode_instructions.jsonl'),
    ('coig_exam', RAW + r'\knowledge_sci\modelscope\AI-ModelScope__COIG\exam_instructions.jsonl'),
    ('coig_trans', RAW + r'\dialogue\modelscope\AI-ModelScope__COIG\translated_instructions.jsonl'),
    ('codealpaca', RAW + r'\code\modelscope\AI-ModelScope__CodeAlpaca-20k\CodeAlpaca-20k.jsonl'),
]:
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [f.readline() for _ in range(2)]
    rows = [strip_url(json.loads(l)) for l in lines if l.strip()]
    out[name] = {'sample': rows}

for name, p in [
    ('alpaca_en', RAW + r'\dialogue\modelscope\AI-ModelScope__alpaca-gpt4-data-en\train.csv'),
    ('alpaca_zh', RAW + r'\dialogue\modelscope\AI-ModelScope__alpaca-gpt4-data-zh\train.csv'),
    ('ultrachat_0', RAW + r'\dialogue\modelscope\AI-ModelScope__ultrachat_200k\data__train_sft-00000-of-00003-a3ecf92756993583.csv'),
    ('musr_placements', RAW + r'\structured_real\modelscope_kg\AI-ModelScope__MuSR\object_placements.csv'),
    ('musr_murder', RAW + r'\structured_real\modelscope_kg\AI-ModelScope__MuSR\murder_mystery.csv'),
    ('musr_team', RAW + r'\structured_real\modelscope_kg\AI-ModelScope__MuSR\team_allocation.csv'),
]:
    with open(p, 'r', encoding='utf-8', errors='ignore', newline='') as f:
        r = csv.reader(f)
        hdr = next(r, None)
        row = next(r, None)
    d = dict(zip(hdr, row)) if hdr and row else {}
    out[name] = {'header': hdr, 'sample': strip_url(d)}

with open(r'K:\SXPL4D\runs\raw_schemas_clean.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
for k, v in out.items():
    print('===', k, '===')
    print(json.dumps(v, ensure_ascii=False)[:500])

ES = r'C:\Users\Administrator\.cargo\bin\es.exe'
p = subprocess.run([ES, '-n', '5', r'K:\SXPL4D\data\raw\dialogue', 'csv'], capture_output=True, text=True, timeout=5)
print('ES two-arg test:', p.stdout.strip()[:400])
