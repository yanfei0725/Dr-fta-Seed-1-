import subprocess, json, os, sys, time, re, html, glob, concurrent.futures, threading, importlib.util

CURL = r'C:\Windows\System32\curl.exe'
DEST_DIR = r'K:\SXPL4D\data\raw\books\gutenberg_zh'
MANIFEST = r'K:\SXPL4D\data\manifests\gutenberg_zh_catalog.json'
LOG = r'K:\SXPL4D\runs\gut_zh_html.log'
os.makedirs(DEST_DIR, exist_ok=True)
lock = threading.Lock()

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with lock:
        with open(LOG, 'w' if msg.startswith('START') else 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        print(line, flush=True)

log(f'START gut_zh_html pid={os.getpid()}')

# Merge subjects from cached gutendex pages (already fetched pages 1..5 = ~160 books)
subj_map = {}
authors_map = {}
for p in glob.glob(r'K:\SXPL4D\data\manifests\gutendex_zh_pages\page_*.json'):
    try:
        j = json.load(open(p, encoding='utf-8'))
        for b in j.get('results', []):
            subj_map[b['id']] = b.get('subjects', []) or []
            authors_map[b['id']] = [a.get('name', '') for a in (b.get('authors') or [])]
            # also bookshelves
    except Exception:
        pass

# Fetch Gutenberg HTML search pages sorted by popularity
items = {}
for start in range(1, 550, 25):
    url = f'https://www.gutenberg.org/ebooks/search/?query=l.zh&start_index={start}'
    txt = ''
    for attempt in range(3):
        p = subprocess.run([CURL, '-sS', '-L', '--max-time', '20', '-A', 'Mozilla/5.0', url], capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.stdout and '<li class="booklink">' in p.stdout:
            txt = p.stdout
            break
        time.sleep(2)
    if not txt:
        log(f'HTML page start={start} failed, skipping')
        continue
    blocks = re.findall(r'<li class="booklink">(.*?)</li>', txt, flags=re.S)
    new_cnt = 0
    for b in blocks:
        m_id = re.search(r'href="/ebooks/(\d+)"', b)
        m_t = re.search(r'<span class="title">(.*?)</span>', b, flags=re.S)
        if not m_id:
            continue
        gid = int(m_id.group(1))
        title = html.unescape(re.sub(r'<[^>]+>', '', m_t.group(1))).strip() if m_t else ''
        title = re.sub(r'\s*\(Chinese\)\s*$', '', title).strip()
        if gid not in items:
            new_cnt += 1
            items[gid] = {'gid': gid, 'title': title, 'subjects': subj_map.get(gid, []), 'authors': authors_map.get(gid, []),
                          'media_type': 'Text', 'langs': ['zh'], 'source': 'Project Gutenberg (query l.zh, language Chinese)',
                          'source_page': f'https://www.gutenberg.org/ebooks/{gid}'}
    log(f'HTML start={start}: parsed {len(blocks)} blocks, new={new_cnt}, total unique={len(items)}')
    time.sleep(0.8)
    if len(blocks) < 25 and start > 50:
        # could be last page, continue 2 more pages to be sure
        pass

# Also include all gids from cached gutendex pages not in HTML items
for gid, subs in subj_map.items():
    if gid not in items:
        items[gid] = {'gid': gid, 'title': f'ChineseWork_{gid}', 'subjects': subs, 'authors': authors_map.get(gid, []),
                      'media_type': 'Text', 'langs': ['zh'], 'source': 'Project Gutenberg (gutendex languages=zh)',
                      'source_page': f'https://www.gutenberg.org/ebooks/{gid}'}

books = sorted(items.values(), key=lambda x: x['gid'])
log(f'Total candidate Chinese books: {len(books)}')

spec = importlib.util.spec_from_file_location('gut_zh_meta', r'K:\SXPL4D\scripts\gut_zh_meta.py')
meta_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meta_mod)

# For titles we didn't know in CN_KNOWN, fetch title/author from Gutenberg header inside text (Title:/Author:) and also strip "Title: ... Author:" lines
def fetch_one(b):
    gid = b['gid']
    au_cn, t_zh, genre, is_adult = meta_mod.classify_zh(b)
    path = os.path.join(DEST_DIR, f'pg{gid}_{meta_mod.safe_name(b["title"])}.txt')
    # Check existing file from v3 attempts by gid prefix
    cand = list(glob.glob(os.path.join(DEST_DIR, f'pg{gid}_*.txt')))
    if cand:
        path = cand[0]
    if os.path.exists(path) and os.path.getsize(path) > 12000:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            head = f.read(15000)
        cjk = sum(1 for c in head if '\u4e00' <= c <= '\u9fff')
        if cjk >= 1200:
            if is_adult:
                try: os.remove(path)
                except Exception: pass
                b.update({'author_cn': au_cn, 'title_zh': t_zh, 'genre_cn': genre, 'path': None, 'bytes': 0,
                          'status': 'filtered_adult_explicit', 'include_in_training': False})
                return b
            if not b['authors'] or t_zh.startswith('ChineseWork_'):
                mt = re.search(r'Title:\s*(.+)', head)
                ma = re.search(r'Author:\s*(.+)', head)
                if mt and b['title'].startswith('ChineseWork_'):
                    b['title'] = mt.group(1).strip()
                    t_zh = b['title']
                    au_cn, t2, genre, _ = meta_mod.classify_zh({**b, 'title': t_zh})
                    t_zh = t2
                if ma and (not au_cn or au_cn == '佚名'):
                    au_cn = ma.group(1).strip()
            b.update({'author_cn': au_cn or (', '.join(b['authors']) if b['authors'] else '佚名/集体创作'),
                      'title_zh': t_zh, 'genre_cn': genre, 'path': path, 'bytes': os.path.getsize(path),
                      'status': 'exists', 'include_in_training': True})
            return b
    urls = [
        f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt',
        f'https://www.gutenberg.org/ebooks/{gid}.txt.utf-8',
        f'https://www.gutenberg.org/files/{gid}/{gid}-0.txt',
    ]
    for u in urls:
        tmp = path + '.html.tmp'
        subprocess.run([CURL, '-sS', '-L', '--max-time', '90', '-o', tmp, u], capture_output=True)
        if os.path.exists(tmp) and os.path.getsize(tmp) > 12000:
            with open(tmp, 'r', encoding='utf-8', errors='ignore') as f:
                head = f.read(15000)
            cjk = sum(1 for c in head if '\u4e00' <= c <= '\u9fff')
            if cjk >= 1200:
                os.replace(tmp, path)
                mt = re.search(r'Title:\s*(.+)', head)
                ma = re.search(r'Author:\s*(.+)', head)
                if mt and b['title'].startswith('ChineseWork_'):
                    b['title'] = mt.group(1).strip()
                    t_zh = b['title']
                if (not t_zh or t_zh == b['title']) and mt:
                    t_zh = re.sub(r'\s*\(Chinese\)$', '', mt.group(1).strip())
                    # re-run classify with clean title & subjects
                    au2, t2, genre2, _ = meta_mod.classify_zh({**b, 'title': t_zh})
                    t_zh, genre = t2, genre2
                    if au_cn == '' or t_zh == b['title']:
                        au_cn = au2 or au_cn
                if ma and (not au_cn or au_cn == '佚名'):
                    au_cn = ma.group(1).strip()
                if is_adult:
                    try: os.remove(path)
                    except Exception: pass
                    b.update({'author_cn': au_cn, 'title_zh': t_zh, 'genre_cn': genre, 'path': None, 'bytes': 0,
                              'status': 'filtered_adult_explicit', 'include_in_training': False})
                    return b
                b.update({'author_cn': au_cn or (', '.join(b['authors']) if b['authors'] else '佚名/集体创作'),
                          'title_zh': t_zh, 'genre_cn': genre, 'path': path, 'bytes': os.path.getsize(path),
                          'status': 'ok', 'include_in_training': True})
                return b
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except Exception:
            pass
    b.update({'author_cn': au_cn, 'title_zh': t_zh, 'genre_cn': genre, 'path': None, 'bytes': 0,
              'status': 'failed_or_english_only', 'include_in_training': False})
    return b

done, results, t0 = 0, [], time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(fetch_one, b) for b in books]
    for fut in concurrent.futures.as_completed(futs):
        results.append(fut.result())
        done += 1
        if done % 25 == 0 or done == len(books):
            ok = sum(1 for x in results if x.get('include_in_training'))
            mb = sum(x['bytes'] for x in results if x.get('include_in_training')) / 1e6
            log(f'DL {done}/{len(books)} train_ok={ok} size={mb:.1f}MB elapsed={time.time()-t0:.0f}s')
            with open(MANIFEST, 'w', encoding='utf-8') as f:
                json.dump(sorted(results, key=lambda x: x['gid']), f, ensure_ascii=False, indent=1)

ok_list = [x for x in results if x.get('include_in_training')]
log(f'ALL DONE zh HTML books: train_ok={len(ok_list)}/{len(results)} total_MB={sum(x["bytes"] for x in ok_list)/1e6:.1f} elapsed={time.time()-t0:.0f}s')
with open(MANIFEST, 'w', encoding='utf-8') as f:
    json.dump(sorted(results, key=lambda x: x['gid']), f, ensure_ascii=False, indent=1)
