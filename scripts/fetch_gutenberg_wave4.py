"""
Gutenberg Wave-4: proper start_index pagination (25 books/page) across many genres, authors, and languages.
Writes named-book catalog JSON with title, author, language, genre, source URL for final provenance report.
"""
import sys, os, json, time, re, threading, concurrent.futures
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

GB_DIR = Path(r'K:\SXPL4D\data\raw\books\gutenberg')
MANI = Path(r'K:\SXPL4D\data\manifests')
GB_DIR.mkdir(parents=True, exist_ok=True)

S = requests.Session()
S.trust_env = False
S.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})

# (query, genre_label, expected_lang_codes) - expected codes None = accept all, filter by actual header Language field
QUERIES = [
    # Chinese classics & vernacular fiction (zh)
    ('中國 小說', '中文古典白话/文言小说', {'zh', 'cmn'}),
    ('紅樓夢 石頭記', '古典章回体世情小说', {'zh', 'cmn'}),
    ('聊齋 志異', '文言志怪短篇小说', {'zh', 'cmn'}),
    ('唐詩 宋詞', '古典诗词总集', {'zh', 'cmn'}),
    ('諸子 百家', '先秦诸子哲学典籍', {'zh', 'cmn'}),
    ('史記 漢書', '纪传体史书', {'zh', 'cmn'}),
    # English fiction genres
    ('science fiction', '科幻小说 (Science Fiction)', {'en'}),
    ('fantasy fiction', '奇幻小说 (Fantasy)', {'en'}),
    ('detective stories', '侦探推理小说 (Detective Fiction)', {'en'}),
    ('mystery novel', '悬疑小说 (Mystery)', {'en'}),
    ('historical fiction', '历史小说 (Historical Fiction)', {'en'}),
    ('adventure stories', '冒险小说 (Adventure Fiction)', {'en'}),
    ('sea stories', '海洋航海小说 (Nautical Fiction)', {'en'}),
    ('love stories', '爱情小说 (Romance)', {'en'}),
    ('gothic fiction', '哥特小说 (Gothic Fiction)', {'en'}),
    ('ghost stories', '鬼怪故事 (Ghost Stories)', {'en'}),
    ('fairy tales', '童话 (Fairy Tales)', {'en'}),
    ('short stories', '短篇小说集 (Short Story Collection)', {'en'}),
    ('satire', '讽刺文学 (Satire)', {'en'}),
    ('humorous stories', '幽默小说 (Humorous Fiction)', {'en'}),
    ('children stories', '儿童文学 (Children Literature)', {'en'}),
    ('utopia', '乌托邦小说 (Utopian Fiction)', {'en'}),
    # Named canonical authors (to guarantee famous titles with author metadata)
    ('William Shakespeare', '英国文艺复兴戏剧与诗歌 (Shakespeare)', {'en'}),
    ('Jane Austen', '英国乡村世情小说 (Austen)', {'en'}),
    ('Charles Dickens', '英国维多利亚批判现实主义小说 (Dickens)', {'en'}),
    ('Mark Twain', '美国幽默现实主义小说 (Twain)', {'en'}),
    ('Nathaniel Hawthorne', '美国浪漫主义心理小说 (Hawthorne)', {'en'}),
    ('Herman Melville', '美国海洋小说 (Melville)', {'en'}),
    ('James Fenimore Cooper', '美国边疆冒险小说 (Cooper)', {'en'}),
    ('Washington Irving', '美国短篇传奇故事 (Irving)', {'en'}),
    ('Bram Stoker', '哥特恐怖小说 (Stoker)', {'en'}),
    ('Mary Wollstonecraft Shelley', '科幻哥特小说 (M. Shelley)', {'en'}),
    ('Robert Louis Stevenson', '冒险与心理小说 (Stevenson)', {'en'}),
    ('H. Rider Haggard', '非洲探险奇幻小说 (Haggard)', {'en'}),
    ('Jack London', '自然主义冒险小说 (London)', {'en'}),
    ('Upton Sinclair', '社会写实小说 (Sinclair)', {'en'}),
    ('Fyodor Dostoyevsky', '俄国心理现实主义小说 (Dostoyevsky 英译)', {'en'}),
    ('Friedrich Nietzsche', '德国哲学著作 (Nietzsche 英译)', {'en'}),
    # French classics
    ('Honoré de Balzac', '法国现实主义小说 (Balzac)', {'fr'}),
    ('Émile Zola', '法国自然主义小说 (Zola)', {'fr'}),
    ('Guy de Maupassant', '法国短篇小说 (Maupassant)', {'fr'}),
    ('Stendhal', '法国心理小说 (Stendhal)', {'fr'}),
    ('Gustave Flaubert', '法国文学小说 (Flaubert)', {'fr'}),
    ('Alexandre Dumas', '法国历史冒险小说 (Dumas)', {'fr'}),
    ('Victor Hugo', '法国浪漫主义小说 (Hugo)', {'fr'}),
    ('Jules Verne', '法国科幻冒险小说 (Verne)', {'fr'}),
    # German classics
    ('Johann Wolfgang von Goethe', '德国古典文学 (Goethe)', {'de'}),
    ('Friedrich Schiller', '德国戏剧与诗歌 (Schiller)', {'de'}),
    ('Theodor Fontane', '德国现实主义小说 (Fontane)', {'de'}),
    ('Heinrich Heine', '德国诗歌散文 (Heine)', {'de'}),
    ('E. T. A. Hoffmann', '德国浪漫主义奇幻小说 (Hoffmann)', {'de'}),
    ('Adalbert Stifter', '德国诗意现实主义小说 (Stifter)', {'de'}),
    # Spanish classics
    ('Miguel de Cervantes', '西班牙古典骑士讽刺小说 (Cervantes)', {'es'}),
    ('Benito Pérez Galdós', '西班牙现实主义小说 (Galdós)', {'es'}),
    ('Emilia Pardo Bazán', '西班牙自然主义小说 (Pardo Bazán)', {'es'}),
    ('Pedro Calderón de la Barca', '西班牙古典戏剧 (Calderón)', {'es'}),
    ('Lope de Vega', '西班牙黄金时代戏剧 (Lope de Vega)', {'es'}),
]

def existing_ids():
    ids = set()
    for p in GB_DIR.glob('pg*.txt'):
        m = re.match(r'pg(\d+)_', p.name)
        if m:
            ids.add(int(m.group(1)))
    return ids

def search_ids(query, pages=6):
    out = []
    for pg in range(pages):
        start_index = 1 + pg * 25
        try:
            r = S.get('https://www.gutenberg.org/ebooks/search/',
                      params={'query': query, 'start_index': start_index}, timeout=15)
            if r.status_code != 200:
                continue
            found_here = 0
            for block in re.findall(r'<li class="booklink">(.*?)</li>', r.text, re.S):
                mid = re.search(r'/ebooks/(\d+)', block)
                mt = re.search(r'class="title">(.*?)</span>', block, re.S)
                ma = re.search(r'class="subtitle">(.*?)</span>', block, re.S)
                if mid:
                    gid = int(mid.group(1))
                    title = re.sub(r'<.*?>', '', mt.group(1)).strip() if mt else ''
                    author = re.sub(r'<.*?>', '', ma.group(1)).strip() if ma else ''
                    if gid not in [x[0] for x in out]:
                        out.append((gid, title, author))
                    found_here += 1
            if found_here == 0:
                break
        except Exception:
            pass
    return out

lock = threading.Lock()
stats = {'done_dl': 0, 'saved': 0, 'skipped': 0, 'finished': False}

def dl(job):
    gid, ht, ha, genre, allowed_langs = job
    url = f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt'
    outp_final = None
    try:
        # skip if already on disk from parallel run
        for p in GB_DIR.glob(f'pg{gid}_*.txt'):
            if p.stat().st_size > 45000:
                return True
        r = S.get(url, timeout=(10, 45))
        if r.status_code != 200 or len(r.content) < 60000:
            return False
        raw = r.content.decode('utf-8-sig', errors='replace')
        head = raw[:6000]
        def field(name):
            m = re.search(rf'^{re.escape(name)}:\s*(.+)$', head, re.M)
            return m.group(1).strip() if m else ''
        title = field('Title') or ht
        author = field('Author') or ha
        lang_raw = field('Language').lower()
        lang_map = {'english': 'en', 'chinese': 'zh', 'french': 'fr', 'german': 'de', 'spanish': 'es',
                    'dutch': 'nl', 'italian': 'it', 'latin': 'la', 'portuguese': 'pt'}
        lc = lang_map.get(lang_raw, lang_raw[:2])
        if lc not in allowed_langs:
            return False
        s = re.search(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
        e = re.search(r'\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw, re.I | re.S)
        body = raw[s.end():e.start()] if (s and e and e.start() > s.end()) else raw
        body = body.strip()
        if len(body) < 45000:
            return False
        # check again to avoid duplicate file names
        for p in GB_DIR.glob(f'pg{gid}_*.txt'):
            if p.stat().st_size > 45000:
                return True
        safe = re.sub(r'[^A-Za-z0-9_\u4e00-\u9fff]+', '_', title)[:40]
        out = GB_DIR / f'pg{gid}_{safe}.txt'
        out.write_text(body, encoding='utf-8')
        with lock:
            stats['saved'] += 1
            catalog.append({'gid': gid, 'title': title, 'author': author, 'lang': lc, 'lang_raw': lang_raw,
                            'genre': genre, 'path': str(out), 'bytes': len(body.encode('utf-8')),
                            'source': 'Project Gutenberg', 'url': url})
        return True
    except Exception:
        return False

if __name__ == '__main__':
    have = existing_ids()
    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(search_ids, q, 6) for q, _, _ in QUERIES]
        for (q, genre, allowed), fut in zip(QUERIES, futs):
            for gid, t, a in fut.result():
                if gid not in have and gid not in jobs:
                    jobs[gid] = (gid, t, a, genre, allowed)
    job_list = sorted(jobs.values(), key=lambda x: x[0])
    print(f'Wave4 candidates new: {len(job_list)} (already on disk: {len(have)})', flush=True)
    catalog = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, ok in enumerate(ex.map(dl, job_list), 1):
            if i % 30 == 0:
                with lock:
                    print(f'Wave4 progress {i}/{len(job_list)} saved={stats["saved"]}', flush=True)
                    tmp = MANI / 'gutenberg_catalog_wave4.json.tmp'
                    with open(tmp, 'w', encoding='utf-8') as f:
                        json.dump(catalog, f, ensure_ascii=False, indent=2)
                    os.replace(tmp, MANI / 'gutenberg_catalog_wave4.json')
    with open(MANI / 'gutenberg_catalog_wave4.json', 'w', encoding='utf-8') as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    stats['finished'] = True
    print(f'WAVE4 DONE saved={stats["saved"]} total_on_disk={len(list(GB_DIR.glob("pg*.txt")))}', flush=True)
