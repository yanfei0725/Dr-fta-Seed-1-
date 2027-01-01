import subprocess, json, os, sys, time, re, concurrent.futures, threading

CURL = r'C:\Windows\System32\curl.exe'
DEST_DIR = r'K:\SXPL4D\data\raw\books\gutenberg_zh'
CACHE_DIR = r'K:\SXPL4D\data\manifests\gutendex_zh_pages'
MANIFEST = r'K:\SXPL4D\data\manifests\gutenberg_zh_catalog.json'
LOG = r'K:\SXPL4D\runs\gut_zh_fetch_v3.log'
os.makedirs(DEST_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
lock = threading.Lock()

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with lock:
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        print(line, flush=True)

books = []
url = 'https://gutendex.com/books/?languages=zh'
page = 1
while url and page <= 25:
    cache_p = os.path.join(CACHE_DIR, f'page_{page}.json')
    got = None
    if os.path.exists(cache_p) and os.path.getsize(cache_p) > 1000:
        try:
            with open(cache_p, 'r', encoding='utf-8') as f:
                j = json.load(f)
            if isinstance(j, dict) and 'results' in j:
                got = j
        except Exception:
            pass
    if got is None:
        for attempt in range(5):
            p = subprocess.run([CURL, '-sS', '-L', '--http1.1', '--max-time', '20', '-A', 'SXPL4D-Dataset-Builder/1.0', url],
                               capture_output=True, text=True, encoding='utf-8', errors='replace')
            try:
                j = json.loads(p.stdout)
                if isinstance(j, dict) and 'results' in j:
                    got = j
                    with open(cache_p, 'w', encoding='utf-8') as f:
                        json.dump(j, f, ensure_ascii=False)
                    log(f'Page {page} fetched OK, results={len(j["results"])}, next={bool(j.get("next"))}')
                    break
            except Exception as e:
                pass
            log(f'Page {page} attempt {attempt+1} failed (len={len(p.stdout)}, head={p.stdout[:60]!r}), sleeping 4s')
            time.sleep(4)
        time.sleep(2.0)
    if got is None:
        log(f'Page {page} failed permanently; stop paging at {len(books)} books')
        break
    for b in got.get('results', []):
        formats = b.get('formats', {}) or {}
        fmt_utf8 = formats.get('text/plain; charset=utf-8')
        books.append({
            'gid': b['id'], 'title': (b.get('title') or '').strip(),
            'authors': [a.get('name', '') for a in (b.get('authors') or [])],
            'subjects': b.get('subjects', []) or [], 'bookshelves': b.get('bookshelves', []) or [],
            'langs': b.get('languages', []) or [], 'media_type': b.get('media_type'),
            'url_primary': f"https://www.gutenberg.org/cache/epub/{b['id']}/pg{b['id']}.txt",
            'url_utf8': fmt_utf8 or f"https://www.gutenberg.org/ebooks/{b['id']}.txt.utf-8",
            'url_fallback': f"https://www.gutenberg.org/files/{b['id']}/{b['id']}-0.txt",
            'source': 'Project Gutenberg (gutendex languages=zh)',
            'source_page': f"https://www.gutenberg.org/ebooks/{b['id']}"
        })
    url = got.get('next')
    page += 1

seen = {}
for b in books:
    seen[b['gid']] = b
books = sorted(seen.values(), key=lambda x: x['gid'])
log(f'Catalog collected: {len(books)} unique gids across {page-1} pages')

# Import classification table from separate JSON to keep this file clean
import importlib.util
spec = importlib.util.spec_from_file_location('gut_zh_meta', r'K:\SXPL4D\scripts\gut_zh_meta.py')
meta_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meta_mod)
classify_zh = meta_mod.classify_zh
safe_name = meta_mod.safe_name

def fetch_one(b):
    gid = b['gid']
    au_cn, t_zh, genre, is_adult = classify_zh(b)
    b['author_cn'] = au_cn
    b['title_zh'] = t_zh
    b['genre_cn'] = genre
    if is_adult:
        b.update({'path': None, 'bytes': 0, 'status': 'filtered_adult_explicit', 'include_in_training': False})
        return b
    if b['media_type'] != 'Text':
        b.update({'path': None, 'bytes': 0, 'status': 'skipped_non_text_media', 'include_in_training': False})
        return b
    path = os.path.join(DEST_DIR, f'pg{gid}_{safe_name(t_zh or b["title"])}.txt')
    if os.path.exists(path) and os.path.getsize(path) > 15000:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            head = f.read(12000)
        cjk = sum(1 for c in head if '\u4e00' <= c <= '\u9fff')
        if cjk >= 800:
            b.update({'path': path, 'bytes': os.path.getsize(path), 'status': 'exists', 'include_in_training': True})
            return b
    urls = [u for u in (b['url_primary'], b['url_utf8'], b['url_fallback']) if u]
    for u in urls:
        tmp = path + f'.pid{os.getpid()}.tmp'
        subprocess.run([CURL, '-sS', '-L', '--max-time', '120', '-o', tmp, u], capture_output=True)
        if os.path.exists(tmp) and os.path.getsize(tmp) > 15000:
            with open(tmp, 'r', encoding='utf-8', errors='ignore') as f:
                txt = f.read(12000)
            cjk = sum(1 for c in txt if '\u4e00' <= c <= '\u9fff')
            if cjk >= 800:
                os.replace(tmp, path)
                b.update({'path': path, 'bytes': os.path.getsize(path), 'status': 'ok', 'include_in_training': True})
                return b
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
    b.update({'path': None, 'bytes': 0, 'status': 'failed_or_english_translation', 'include_in_training': False})
    return b

done = 0
results = []
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(fetch_one, b) for b in books]
    for fut in concurrent.futures.as_completed(futs):
        results.append(fut.result())
        done += 1
        if done % 20 == 0 or done == len(books):
            ok = sum(1 for x in results if x.get('include_in_training'))
            mb = sum(x['bytes'] for x in results if x.get('include_in_training')) / 1e6
            log(f'Progress {done}/{len(books)} train_ok={ok} size={mb:.1f}MB elapsed={time.time()-t0:.0f}s')
            with open(MANIFEST, 'w', encoding='utf-8') as f:
                json.dump(sorted(results, key=lambda x: x['gid']), f, ensure_ascii=False, indent=1)

ok_list = [x for x in results if x.get('include_in_training')]
log(f'ALL DONE zh books: train_ok={len(ok_list)}/{len(results)} total_MB={sum(x["bytes"] for x in ok_list)/1e6:.1f} elapsed={time.time()-t0:.0f}s')
with open(MANIFEST, 'w', encoding='utf-8') as f:
    json.dump(sorted(results, key=lambda x: x['gid']), f, ensure_ascii=False, indent=1)
