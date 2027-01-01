import sys, json, subprocess, re
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests
S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0'})

# 1) Raw root tree of opencsg/chinese-cosmopedia and AI-ModelScope/starcoderdata (all fields of each entry)
for slug in ['opencsg/chinese-cosmopedia', 'AI-ModelScope/starcoderdata', 'AI-ModelScope/NuminaMath-CoT', 'AI-ModelScope/ultrachat_200k', 'AI-ModelScope/fineweb-edu']:
    for rev in ['master', 'main']:
        j = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree', params={'Revision': rev, 'Path': '/'}, timeout=10).json()
        if j.get('Code') == 200:
            print(slug, 'rev', rev, 'raw entries:', [(x.get('Path'), x.get('Type'), x.get('Size')) for x in (j.get('Data') or {}).get('Files', [])])
            # try subfolders with and without leading slash
            for sub in ['data', '/data', 'data/train']:
                j2 = S.get(f'https://www.modelscope.cn/api/v1/datasets/{slug}/repo/tree', params={'Revision': rev, 'Path': sub}, timeout=8).json()
                fs2 = (j2.get('Data') or {}).get('Files') if j2.get('Code') == 200 else None
                if fs2:
                    print('   sub', sub, '->', len(fs2), 'entries, sample:', [(x.get('Path'), x.get('Type'), x.get('Size')) for x in fs2[:3]])
                    break

# 2) Matrix README + sample first 2 MB of book_novel and book_textbook
url_base = 'https://www.modelscope.cn/datasets/M-A-P/Matrix/resolve/master/'
readme = subprocess.run([r'C:\Windows\System32\curl.exe', '-sS', '-L', '--connect-timeout', '5', '--max-time', '15', url_base + 'README.md'], capture_output=True)
print('Matrix README:', readme.stdout.decode('utf-8', errors='replace')[:1500])

# Find exact file names starting with book_novel, book_textbook, book_science
j = S.get('https://www.modelscope.cn/api/v1/datasets/M-A-P/Matrix/repo/tree', params={'Revision': 'master', 'Path': '/'}, timeout=10).json()
names = [x['Path'] for x in j['Data']['Files'] if x['Path'].startswith('book_')]
print('Matrix book file names:', names)

import os
os.makedirs(r'K:\SXPL4D\scratch_probe', exist_ok=True)
for target in [n for n in names if n.startswith(('book_novel', 'book_textbook', 'book_science', 'book_math', 'book_history'))][:5]:
    out = rf'K:\SXPL4D\scratch_probe\sample_{target[:24]}'
    subprocess.run([r'C:\Windows\System32\curl.exe', '-sS', '-L', '--connect-timeout', '5', '--max-time', '20', '-r', '0-2097151', '-o', out, url_base + target], capture_output=True)
    with open(out, 'rb') as f:
        chunk = f.read(65536).decode('utf-8', errors='replace')
    first_line = chunk.split('\n')[0][:900]
    print(f'SAMPLE {target} first line:', first_line)

# 3) Gutenberg language bookshelves: parse real book IDs for zh, fr, de, es
for lang in ['zh', 'fr', 'de', 'es']:
    try:
        r = S.get(f'https://www.gutenberg.org/browse/languages/{lang}', timeout=20, headers={'User-Agent': 'Mozilla/5.0'})
        ids = []
        for m in re.finditer(r'/ebooks/(\d+)[^"]*"[^>]*class="link"', r.text):
            if int(m.group(1)) not in ids:
                ids.append(int(m.group(1)))
        if not ids:
            ids = list(dict.fromkeys(int(x) for x in re.findall(r'/ebooks/(\d+)\.txt\.utf-8', r.text)))
        if not ids:
            # general href pattern on bookshelves pages
            ids = list(dict.fromkeys(int(x) for x in re.findall(r'href="/ebooks/(\d+)"', r.text)))
        print(f'Gutenberg lang {lang}: status={r.status_code} html={len(r.text)} ids_found={len(ids)} first={ids[:25]}')
    except Exception as e:
        print(f'Gutenberg lang {lang} error:', e)
