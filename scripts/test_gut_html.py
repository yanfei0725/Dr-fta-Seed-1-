import subprocess, re, json
CURL = r'C:\Windows\System32\curl.exe'

# Test Gutenberg HTML search for Chinese books
for url in [
    'https://www.gutenberg.org/ebooks/search/?query=language%3Azh&start_index=1',
    'https://www.gutenberg.org/ebooks/search/?query=l.zh&start_index=1',
]:
    p = subprocess.run([CURL, '-sS', '-L', '--max-time', '15', url], capture_output=True, text=True, encoding='utf-8', errors='replace')
    ids = re.findall(r'href="/ebooks/(\d+)"', p.stdout)
    print(url, 'len=', len(p.stdout), 'unique ids=', len(set(ids)), 'first 15=', list(dict.fromkeys(ids))[:15])
    m = re.findall(r'<span class="title">(.*?)</span>', p.stdout)
    print('titles sample:', m[:8])

# Check Firefly TextMatching, Cot, MRC formats
ff = open(r'K:\SXPL4D\data\raw\dialogue\modelscope\AI-ModelScope__Firefly-train-1.1M\firefly-train-1.1M.jsonl', encoding='utf-8')
seen = {}
for i, l in enumerate(ff):
    if i > 200000: break
    d = json.loads(l)
    k = d.get('kind')
    if k in ('TextMatching', 'Cot', 'MRC') and k not in seen:
        seen[k] = d
    if len(seen) == 3: break
for k, d in seen.items():
    print('Firefly', k, {kk: str(vv)[:220] for kk, vv in d.items()})
