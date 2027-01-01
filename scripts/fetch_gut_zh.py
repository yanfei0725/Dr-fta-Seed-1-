import subprocess, json, os, sys, time, re, concurrent.futures, threading

CURL = r'C:\Windows\System32\curl.exe'
DEST_DIR = r'K:\SXPL4D\data\raw\books\gutenberg_zh'
MANIFEST = r'K:\SXPL4D\data\manifests\gutenberg_zh_catalog.json'
LOG = r'K:\SXPL4D\runs\gut_zh_fetch.log'
os.makedirs(DEST_DIR, exist_ok=True)
lock = threading.Lock()

def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with lock:
        with open(LOG, 'w' if msg.startswith('START') else 'a', encoding='utf-8') as f:
            f.write(line + '\n')

log(f'START fetch_gut_zh pid={os.getpid()}')

# Paginate gutendex all zh books (trailing slash before ?)
books = []
url = 'https://gutendex.com/books/?languages=zh'
for page in range(1, 25):
    if not url:
        break
    got = None
    for attempt in range(4):
        p = subprocess.run([CURL, '-sS', '-L', '--max-time', '20', url], capture_output=True, text=True, encoding='utf-8', errors='replace')
        try:
            got = json.loads(p.stdout)
            if isinstance(got, dict) and 'results' in got:
                break
        except Exception:
            got = None
        time.sleep(1.5)
    if not got:
        log(f'page {page} failed after retries, stop paging')
        break
    for b in got.get('results', []):
        formats = b.get('formats', {}) or {}
        fmt_utf8 = formats.get('text/plain; charset=utf-8')
        best_url = f"https://www.gutenberg.org/cache/epub/{b['id']}/pg{b['id']}.txt"
        books.append({
            'gid': b['id'], 'title': (b.get('title') or '').strip(),
            'authors': [a.get('name', '') for a in (b.get('authors') or [])],
            'subjects': b.get('subjects', []) or [], 'bookshelves': b.get('bookshelves', []) or [],
            'langs': b.get('languages', []) or [], 'media_type': b.get('media_type'),
            'copyright': b.get('copyright'),
            'url_primary': best_url,
            'url_utf8': fmt_utf8 or f"https://www.gutenberg.org/ebooks/{b['id']}.txt.utf-8",
            'url_fallback': f"https://www.gutenberg.org/files/{b['id']}/{b['id']}-0.txt",
            'source': 'Project Gutenberg (gutendex languages=zh)',
            'source_page': f"https://www.gutenberg.org/ebooks/{b['id']}"
        })
    url = got.get('next')
    time.sleep(0.2)

seen = {}
for b in books:
    seen[b['gid']] = b
books = sorted(seen.values(), key=lambda x: x['gid'])
log(f'Gutendex zh catalog unique gids: {len(books)}')

CN_KNOWN = {
    23962: ('吴承恩', '西游记', '明代神魔长篇白话小说（古典四大名著之一）'),
    24264: ('曹雪芹（后四十回一般认为高鹗整理）', '红楼梦', '清代章回体长篇世情小说（古典四大名著之首）'),
    23950: ('罗贯中', '三国演义', '元末明初长篇章回历史演义小说（古典四大名著之一）'),
    23863: ('施耐庵', '水浒传', '元末明初英雄传奇长篇章回小说（古典四大名著之一）'),
    23910: ('陆西星', '封神演义', '明代神魔志怪长篇章回小说'),
    27166: ('鲁迅', '呐喊', '中国现代白话短篇小说集'),
    24032: ('吴敬梓', '儒林外史', '清代长篇章回讽刺小说'),
    25271: ('鲁迅', '朝花夕拾', '中国现代回忆性散文集'),
    25124: ('刘鹗', '老残游记', '晚清游历与官场谴责长篇小说'),
    23839: ('孔子弟子及再传弟子整理', '论语', '先秦儒家语录体哲学典籍'),
    7337: ('老子（李耳）', '道德经', '先秦道家哲学典籍'),
    24183: ('脱脱等', '宋史', '元代官修正史纪传体史书'),
    24226: ('司马迁', '史记', '西汉纪传体通史（二十四史之首）'),
    25328: ('艾衲居士', '豆棚闲话', '明末清初白话短篇拟话本小说集'),
    25288: ('先秦集体著述（佚名）', '山海经', '先秦神话地理与志怪古籍'),
    25501: ('上古至西周历代整理（传统题伏羲/文王）', '易经', '先秦卜筮与哲学经典'),
    25332: ('鲁迅', '阿Q正传', '中国现代中篇讽刺小说（国民性批判经典）'),
    23873: ('先秦佚名诗人集体创作', '诗经', '中国最早诗歌总集（西周至春秋）'),
    23864: ('孙武', '孙子兵法', '春秋军事战略理论典籍'),
    23818: ('李汝珍', '镜花缘', '清代幻想讽刺长篇白话小说'),
    24141: ('冯梦龙', '警世通言', '明代“三言”白话短篇话本小说集'),
    27582: ('冯梦龙', '喻世明言', '明代“三言”白话短篇话本小说集'),
    24239: ('冯梦龙', '醒世恒言', '明代“三言”白话短篇话本小说集'),
    24230: ('抱瓮老人（辑）', '今古奇观', '明代白话短篇拟话本选集'),
    25192: ('沈复', '浮生六记', '清代自传体散文（闺房记乐与生活艺术）'),
    52323: ('蘅塘退士（孙洙）编', '唐诗三百首', '清代唐诗经典选本'),
}

ADULT_IDS = {52200, 52205}  # 金瓶梅, 肉蒲团 — adult explicit sexual content excluded from training pool

def classify_zh(b):
    gid = b['gid']
    if gid in ADULT_IDS or 'erotic' in ' '.join(b['subjects']).lower():
        return '', '', '成人露骨情色小说（质量与安全筛选阶段剔除，不入训练池）', True
    if gid in CN_KNOWN:
        au, tzh, g = CN_KNOWN[gid]
        return au, tzh, g, False
    subs = ' '.join(b['subjects'] + b['bookshelves']).lower()
    t = b['title']
    if 'fiction' in subs or 'tales' in subs or 'romance' in subs or 'stories' in subs:
        if 'satir' in subs or '讽刺' in t:
            g = '中国讽刺小说'
        elif 'detective' in subs or 'mystery' in subs or 'crime' in subs or '公案' in t:
            g = '公案与推理侦探小说'
        elif 'fantasy' in subs or 'mythology' in subs or 'folklore' in subs or 'legend' in subs or '志怪' in t or '仙侠' in t:
            g = '神魔志怪与奇幻小说'
        elif 'history' in subs or 'historical' in subs or '演义' in t or '演義' in t:
            g = '历史演义与历史题材小说'
        elif 'chinese fiction -- 20th' in subs or 'lu, xun' in subs or '20th century' in subs:
            g = '中国近现代小说'
        elif 'chinese fiction' in subs or 'short stories, chinese' in subs:
            g = '古典白话与文言小说（明清话本/短篇/章回）'
        else:
            g = '叙事文学与小说故事'
    elif 'poetry' in subs or 'poems' in subs or any(k in t for k in ('诗', '詩', '词', '詞', '曲', '赋', '賦')):
        g = '中国古典诗歌与词赋集'
    elif 'history' in subs or '史' in t:
        g = '中国历史典籍'
    elif 'philosophy' in subs or 'confucian' in subs or 'taoism' in subs or 'ethics' in subs:
        g = '中国哲学与诸子百家典籍'
    elif 'buddh' in subs or '佛' in t or '禅' in t or '禪' in t or '经' in t or '經' in t:
        g = '佛道宗教与经典文献'
    elif 'essays' in subs or 'biography' in subs or '散文' in t or '随笔' in t:
        g = '散文随笔与传记'
    elif 'science' in subs or 'mathematics' in subs or 'astronomy' in subs or '算' in t or '医' in t or '醫' in t:
        g = '中国古代科技与医学典籍'
    else:
        g = '古籍文献与文化杂著'
    return (', '.join(b['authors']) if b['authors'] else '佚名'), t, g, False

def safe_name(s):
    s = re.sub(r'[\\/:*?"<>|\r\n]+', '_', s).strip()
    return s[:50]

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
        b.update({'path': path, 'bytes': os.path.getsize(path), 'status': 'exists', 'include_in_training': True})
        return b
    urls = [u for u in (b['url_primary'], b['url_utf8'], b['url_fallback']) if u]
    for u in urls:
        tmp = path + f'.pid{os.getpid()}.tmp'
        subprocess.run([CURL, '-sS', '-L', '--max-time', '120', '-o', tmp, u], capture_output=True)
        if os.path.exists(tmp) and os.path.getsize(tmp) > 15000:
            # Verify actual Chinese content ratio
            with open(tmp, 'r', encoding='utf-8', errors='ignore') as f:
                txt = f.read(12000)
            cjk = sum(1 for c in txt if '\u4e00' <= c <= '\u9fff')
            if cjk >= 1200:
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
        r = fut.result()
        results.append(r)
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
