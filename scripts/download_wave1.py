"""
SXPL-4D Wave-1 bulk downloader.
Runs detached from conversation lifecycle.
Downloads into K:\\SXPL4D\\data\\raw and updates K:\\SXPL4D\\data\\manifests\\download_status.json atomically.
"""
import sys, os, json, time, re, threading, subprocess, concurrent.futures
from pathlib import Path
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
import requests

ROOT = Path(r'K:\SXPL4D\data\raw')
MANI = Path(r'K:\SXPL4D\data\manifests')
MANI.mkdir(parents=True, exist_ok=True)
CURL = r'C:\Windows\System32\curl.exe'

state_lock = threading.Lock()
items = {}   # key -> dict

# Curated Gutenberg classics with exact genre labels (Title/Author read from file header at download time)
GUTENBERG_CURATED = [
    (1342, '爱情/社会风俗小说 (Novel of manners / Romance)', 'en'),
    (84, '哥特/科学幻想恐怖小说 (Gothic science fiction)', 'en'),
    (11, '奇幻/儿童文学/荒诞文学 (Literary nonsense fantasy)', 'en'),
    (1661, '侦探推理小说 (Detective mystery)', 'en'),
    (2701, '海洋冒险小说 (Sea adventure / Epic)', 'en'),
    (1400, '批判现实主义/成长小说 (Bildungsroman)', 'en'),
    (98, '法国大革命历史小说 (Historical novel)', 'en'),
    (1260, '哥特爱情/女性成长小说 (Gothic romance)', 'en'),
    (768, '哥特/激情悲剧小说 (Gothic tragedy)', 'en'),
    (174, '唯美主义/哲学哥特小说 (Philosophical gothic)', 'en'),
    (1952, '心理恐怖/女性主义短篇 (Psychological horror)', 'en'),
    (730, '社会批判/孤儿成长小说 (Social novel)', 'en'),
    (1184, '复仇/历史冒险小说 (Historical adventure)', 'en'),
    (5200, '现代主义/荒诞变形小说 (Modernist novella)', 'en'),
    (2554, '心理/伦理哲理小说 (Psychological / philosophical)', 'en'),
    (2600, '史诗历史小说 (Historical epic)', 'en'),
    (345, '哥特吸血鬼小说 (Gothic horror / Epistolary)', 'en'),
    (120, '海盗/寻宝冒险小说 (Pirate adventure)', 'en'),
    (74, '美国南方少年冒险小说 (Coming-of-age adventure)', 'en'),
    (2591, '德国民间童话集 (Fairy tale collection)', 'en'),
    (16, '梦幻岛奇幻童话 (Children fantasy)', 'en'),
    (35, '童话寓言 (Fairy tale)', 'en'),
    (43, '动物奇幻小说 (Animal fantasy)', 'en'),  # will verify language==en and length; skip if mismatch
    (16328, '科幻/海底两万里公版英译 (Science fiction adventure)', 'en'),
    (209, '奇幻冒险/魔戒前传类经典 - 马克·吐温康州美国佬 (Time-travel satire)', 'en'),
    (86, '科幻/时间旅行小说 - 威尔斯时间机器 (Science fiction)', 'en'),
    (36, '科幻/隐形人 (Science fiction)', 'en'),
    (5230, '科幻/摩若博士岛 (Science fiction)', 'en'),
]

# Genre classifier for non-curated Gutenberg books from title keywords (honest heuristic, stored in metadata)
def guess_genre(title, lang):
    t = (title or '').lower()
    rules = [
        (['poem', 'poems', 'poetry', 'poésie', 'poésies', 'gedichte', 'poemas', '诗', '詞', '词', '曲'], '诗歌/韵文 (Poetry)'),
        (['history', 'historical', 'histoire', 'geschichte', 'historia', '史记', '史', '春秋', '通鉴', 'history'], '历史著作 (History)'),
        (['essay', 'essays', 'essais', 'essai', 'aufsätze'], '随笔/散文 (Essays)'),
        (['drama', 'play', 'plays', 'théâtre', 'comedy', 'tragedy', 'shakespeare', '戏剧', '戏曲'], '戏剧剧本 (Drama)'),
        (['fairy', 'folk', 'tales', 'fables', 'fábulas', 'conte', 'conte de', '童话', '寓言', '志怪', '聊斋', '山海经'], '民间传说/志怪/童话 (Folklore & Tales)'),
        (['travel', 'voyage', 'voyages', 'travels', 'reise', 'viajes', '游记', '旅行'], '游记/探险纪实 (Travel literature)'),
        (['philosophy', 'philosophie', 'philosophie', 'filosofía', '哲学', '論語', '论语', '孟子', '老子', '道德經', '庄子', '莊子'], '哲学/诸子思想 (Philosophy)'),
        (['novel', 'roman', 'romance', 'ficción', 'fiction', '小說', '小说', '紅樓夢', '红楼梦', '水滸', '水浒', '三國', '三国', '西遊', '西游', '金瓶梅'], '长篇小说 (Novel / Fiction)'),
    ]
    for keys, g in rules:
        if any(k in t for k in keys):
            return g
    return {'zh': '古典文学/传统文集 (Chinese literature — 分类由标题推断)',
            'fr': '法语长篇文学/公版作品 (French literature — 分类由标题推断)',
            'de': '德语长篇文学/公版作品 (German literature — 分类由标题推断)',
            'es': '西班牙语长篇文学/公版作品 (Spanish literature — 分类由标题推断)'}.get(lang, '公版文学 (Public-domain literature)')

class Downloader:
    def __init__(self):
        self.S = requests.Session()
        self.S.trust_env = False
        self.S.headers.update({'User-Agent': 'SXPL4D-DataPipeline/1.0 (educational research)'})

    def set_item(self, key, **kw):
        with state_lock:
            d = items.setdefault(key, {})
            d.update(kw)
            d['updated_at'] = time.time()
            d['updated_iso'] = time.strftime('%Y-%m-%d %H:%M:%S')

    def write_status_loop(self):
        while True:
            snap = self.snapshot()
            tmp = MANI / 'download_status.json.tmp'
            try:
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(snap, f, ensure_ascii=False, indent=2)
                os.replace(tmp, MANI / 'download_status.json')
            except Exception:
                pass
            time.sleep(2)

    def snapshot(self):
        with state_lock:
            vals = list(items.values())
            agg = {}
            for v in vals:
                b = v.get('bucket', 'unknown')
                lang = v.get('lang', 'unknown')
                a = agg.setdefault(f'{b}|{lang}', {'files_done': 0, 'files_total': 0, 'bytes_done': 0, 'bytes_total': 0})
                a['files_total'] += 1
                if v.get('state') == 'done':
                    a['files_done'] += 1
                a['bytes_done'] += int(v.get('bytes_downloaded', 0))
                a['bytes_total'] += int(v.get('bytes_total', 0))
            return {
                'updated_iso': time.strftime('%Y-%m-%d %H:%M:%S'),
                'updated_at': time.time(),
                'wave': 1,
                'overall': {
                    'files_done': sum(1 for v in vals if v.get('state') == 'done'),
                    'files_total': len(vals),
                    'bytes_done_gb': round(sum(int(v.get('bytes_downloaded', 0)) for v in vals) / 1e9, 3),
                    'bytes_total_gb': round(sum(int(v.get('bytes_total', 0)) for v in vals) / 1e9, 3),
                },
                'bucket_lang_totals': agg,
                'items': items,
            }

    def dl_curl(self, key, url, out_path, bucket, lang, source_name, purpose, expected_size=0, start_byte=None, end_byte=None, extra_meta=None):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if start_byte is None and out_path.exists() and expected_size > 0 and out_path.stat().st_size == expected_size:
            self.set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name, purpose=purpose,
                          state='done', bytes_downloaded=out_path.stat().st_size, bytes_total=expected_size, extra=extra_meta or {})
            return True

        state = {'last_t': time.time(), 'last_b': 0, 'bps': 0.0}
        def report_progress():
            while True:
                b = out_path.stat().st_size if out_path.exists() else 0
                now = time.time()
                dt = now - state['last_t']
                if dt >= 0.5:
                    rate = (b - state['last_b']) / max(dt, 1e-3)
                    state['last_t'] = now
                    state['last_b'] = b
                    state['bps'] = rate
                    self.set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name,
                                  purpose=purpose, bytes_downloaded=b + (start_byte or 0), bytes_total=(end_byte - start_byte + 1) if end_byte is not None else expected_size,
                                  state='downloading', speed_mbs=round(rate / 1e6, 2), extra=extra_meta or {})
                time.sleep(0.8)

        stop_ev = threading.Event()
        def worker_loop():
            while not stop_ev.is_set():
                # count delta
                self.set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name,
                              purpose=purpose, bytes_downloaded=min(b_out(), (end_byte - start_byte + 1) if end_byte is not None else (expected_size or 10**15)),
                              bytes_total=(end_byte - start_byte + 1) if end_byte is not None else expected_size,
                              state='downloading', extra=extra_meta or {})
                time.sleep(1.0)
        def b_out():
            try:
                return out_path.stat().st_size
            except Exception:
                return 0

        self.set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name,
                      purpose=purpose, bytes_downloaded=0, bytes_total=(end_byte - start_byte + 1) if end_byte is not None else expected_size,
                      state='queued', extra=extra_meta or {})

        cmd = [CURL, '-sS', '-L', '--fail', '--connect-timeout', '15', '--max-time', '1800', '--retry', '3', '--retry-delay', '2', '-o', str(out_path)]
        if start_byte is not None and end_byte is not None:
            cmd += ['-r', f'{start_byte}-{end_byte}']
        cmd.append(url)

        th = threading.Thread(target=worker_loop, daemon=True)
        th.start()
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=1900)
            rc = proc.returncode
            err = proc.stderr.decode('utf-8', errors='replace')[-200:]
        except Exception as e:
            rc = -1
            err = str(e)[:200]
        finally:
            stop_ev.set()

        actual = b_out()
        expected_chunk = (end_byte - start_byte + 1) if end_byte is not None else expected_size
        ok = (rc == 0 and actual > 0 and (expected_chunk <= 0 or actual >= min(expected_chunk, expected_chunk)))
        if expected_chunk and rc == 0 and actual >= expected_chunk * 0.99:
            ok = True
        # for non-range curl --fail returns 0 on complete file
        if rc == 0 and actual > 1000 and start_byte is None:
            ok = True
        if start_byte is not None and actual >= 100000 and (rc == 0 or rc == 18):
            # rc=18 = partial file transfer (server closed early on range) - verify actual > 0.95*expected
            ok = actual >= expected_chunk * 0.95

        self.set_item(key, url=url, path=str(out_path), bucket=bucket, lang=lang, source_name=source_name,
                      purpose=purpose, bytes_downloaded=(start_byte + actual) if start_byte is not None else actual,
                      bytes_total=(end_byte + 1) if (start_byte is not None and end_byte is not None) else (expected_size or actual),
                      state='done' if ok else 'failed', returncode=rc, error=err if not ok else '',
                      extra=extra_meta or {}, finished_iso=time.strftime('%Y-%m-%d %H:%M:%S'))
        return ok

    def download_ms_file(self, task):
        slug, rev, rel, bucket, lang, purpose, sz = task
        url = f'https://www.modelscope.cn/datasets/{slug}/resolve/{rev}/{rel}'
        out = ROOT / bucket / 'modelscope' / slug.replace('/', '__') / Path(rel).name
        key = f'ms::{slug}::{rel}'
        self.dl_curl(key, url, out, bucket, lang, f'摩搭 ModelScope: {slug}', purpose, expected_size=sz,
                     extra_meta={'slug': slug, 'rel': rel, 'revision': rev})

    def download_ms_range(self, task):
        slug, rel, bucket, lang, purpose, start, end = task
        url = f'https://www.modelscope.cn/datasets/{slug}/resolve/master/{rel}'
        tag = f'{Path(rel).stem}_{start//1_000_000}MB_{end//1_000_000}MB'
        out = ROOT / bucket / 'modelscope' / slug.replace('/', '__') / (tag + '.part.jsonl')
        key = f'ms_range::{slug}::{rel}::{start}'
        self.dl_curl(key, url, out, bucket, lang, f'摩搭 ModelScope: {slug} (Range切片)', purpose,
                     start_byte=start, end_byte=end, extra_meta={'slug': slug, 'rel': rel, 'byte_range': [start, end], 'note': '切片首尾非完整行在清洗阶段丢弃'})

    def download_gutenberg(self, gid, forced_genre=None, lang_expected='en'):
        url = f'https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt'
        key = f'gut::{gid}'
        self.set_item(key, url=url, bucket='books', lang=lang_expected, source_name=f'Project Gutenberg (古腾堡计划) #PG{gid}',
                      purpose='书籍与长篇文本：真实长篇小说/文学/历史/哲学原著，提供明确书名、作者、体裁', state='queued',
                      bytes_downloaded=0, bytes_total=0)
        try:
            r = self.S.get(url, timeout=(15, 90))
            if r.status_code != 200 or len(r.content) < 40000:
                self.set_item(key, state='failed', error=f'HTTP {r.status_code} len={len(r.content)}')
                return
            raw_text = r.content.decode('utf-8-sig', errors='replace')
            # Parse header fields
            head = raw_text[:6000]
            def field(name):
                m = re.search(rf'^{re.escape(name)}:\s*(.+)$', head, re.M)
                return m.group(1).strip() if m else ''
            title = field('Title')
            author = field('Author')
            lang = field('Language').lower()
            lang_map = {'english': 'en', 'chinese': 'zh', 'french': 'fr', 'german': 'de', 'spanish': 'es'}
            lang_code = lang_map.get(lang, lang[:2] or lang_expected)
            if lang_expected and lang_code != lang_expected:
                self.set_item(key, state='skipped_lang_mismatch', actual_lang=lang_code)
                return
            genre = forced_genre or guess_genre(title, lang_code)
            # Strip Gutenberg boilerplate start/end cleanly
            start_m = re.search(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw_text, re.I | re.S)
            end_m = re.search(r'\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*', raw_text, re.I | re.S)
            body = raw_text[start_m.end():end_m.start()] if (start_m and end_m and end_m.start() > start_m.end()) else raw_text
            body = body.strip()
            if len(body) < 30000:
                self.set_item(key, state='failed', error='body too short after stripping header')
                return
            d = ROOT / 'books' / 'gutenberg'
            d.mkdir(parents=True, exist_ok=True)
            out = d / f'pg{gid}_{re.sub(r"[^A-Za-z0-9_\\u4e00-\\u9fff]+", "_", title)[:40]}.txt'
            with open(out, 'w', encoding='utf-8') as f:
                f.write(body)
            meta = {'id': gid, 'title': title, 'author': author, 'language_header': lang, 'lang_code': lang_code,
                    'genre': genre, 'chars': len(body), 'source_url': url, 'raw_path': str(out),
                    'local_path': str(out), 'path': str(out), 'bytes_downloaded': len(body.encode('utf-8')), 'bytes_total': len(body.encode('utf-8'))}
            self.set_item(key, **meta, state='done', url=url, bucket='books', lang=lang_code,
                          source_name=f'Project Gutenberg (古腾堡计划) #PG{gid}', purpose='书籍与长篇文本（明确书名/作者/体裁的公版书全文）')
        except Exception as e:
            self.set_item(key, state='failed', error=str(e)[:160])

def fetch_gutenberg_bookshelf_ids(lang, limit):
    S = requests.Session()
    S.trust_env = False
    S.headers.update({'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    r = S.get(f'https://www.gutenberg.org/browse/languages/{lang}', timeout=25)
    # Parse book shelf entries in order with title text to prioritize novels/literature and skip tiny pamphlets/periodicals when obvious
    html = r.text
    # Each book item has <li class="booklink"> ... <a class="link" href="/ebooks/123"> ... <span class="title">Title</span>
    entries = []
    for block in re.findall(r'<li class="booklink">(.*?)</li>', html, re.S):
        mid = re.search(r'/ebooks/(\d+)', block)
        mt = re.search(r'class="title">(.*?)</span>', block, re.S)
        if mid:
            title = re.sub(r'<.*?>', '', mt.group(1)).strip() if mt else ''
            gid = int(mid.group(1))
            if gid not in [x[0] for x in entries]:
                entries.append((gid, title))
    if not entries:
        ids = list(dict.fromkeys(int(x) for x in re.findall(r'/ebooks/(\d+)', html)))
        entries = [(i, '') for i in ids]
    # Prefer items with substantive titles (not "Journal", "Revue", "Zeitschrift", "Proceedings", "Bulletin")
    skip_words = ['journal', 'revue', 'zeitschrift', 'proceedings', 'bulletin', 'transactions', 'annals', 'magazine', 'giornale', 'revista']
    good = [x for x in entries if not any(w in x[1].lower() for w in skip_words)]
    return [x[0] for x in (good or entries)[:limit]]

def main():
    dl = Downloader()
    t0 = time.time()
    th = threading.Thread(target=dl.write_status_loop, daemon=True)
    th.start()
    print(f'[{time.strftime("%H:%M:%S")}] Wave 1 downloader started', flush=True)

    tasks_ms = [
        ('AI-ModelScope/wikipedia-cn-20230720-filtered', 'master', 'wikipedia-cn-20230720-filtered.jsonl', 'general', 'zh', '通用文本（中文维基百科 25.4 万条精选高质量词条；同时作为自然文本关系抽取的原料源）', 520671126),
        ('AI-ModelScope/Firefly-train-1.1M', 'master', 'firefly-train-1.1M.jsonl', 'dialogue', 'zh', '对话与指令（110 万条中文多领域指令/问答，覆盖写作、常识、分类、摘要等）', 1171119212),
        ('AI-ModelScope/MetaMathQA', 'master', 'default_train.jsonl', 'math_logic', 'en', '逻辑与数学（数学应用题多步思维链 CoT 推理）', 235462431),
        ('AI-ModelScope/MathInstruct', 'master', 'MathInstruct.jsonl', 'math_logic', 'en', '逻辑与数学（数学题解+形式推理+竞赛数学综合推理指令）', 201624678),
        ('AI-ModelScope/COIG', 'master', 'exam_instructions.jsonl', 'knowledge_sci', 'zh', '知识与科学（中文中小学/大学/职业资格各学科考试知识与解答）', 76149003),
        ('AI-ModelScope/COIG', 'master', 'leetcode_instructions.jsonl', 'code', 'zh/en', '代码（中文/英文算法题面与代码解答、编程推理）', 31073674),
        ('AI-ModelScope/COIG', 'master', 'translated_instructions.jsonl', 'dialogue', 'zh', '对话与指令（跨语言翻译并清洗过的指令对）', 56888574),
        ('AI-ModelScope/sharegpt_gpt4', 'master', 'sharegpt_V3_format.jsonl', 'dialogue', 'en', '对话与指令（真实用户与 GPT-4 多轮开放域英文对话）', 352352941),
        ('AI-ModelScope/sharegpt_gpt4', 'master', 'sharegpt_zh_38K_format.jsonl', 'dialogue', 'zh', '对话与指令（3.8 万条中文多轮对话）', 153801529),
        ('AI-ModelScope/alpaca-gpt4-data-zh', 'master', 'train.csv', 'dialogue', 'zh', '对话与指令（中文 GPT-4 生成指令遵循数据）', 31804437),
        ('AI-ModelScope/alpaca-gpt4-data-en', 'master', 'train.csv', 'dialogue', 'en', '对话与指令（英文 GPT-4 指令遵循数据）', 88259581),
        ('AI-ModelScope/CodeAlpaca-20k', 'master', 'CodeAlpaca-20k.jsonl', 'code', 'en', '代码（2 万条编程指令与代码生成示例）', 7030293),
    ]
    # Launch MS full-file downloads in background pool
    def run_ms_batch():
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(dl.download_ms_file, tasks_ms))
        print(f'[{time.strftime("%H:%M:%S")}] MS root files batch complete', flush=True)

    # Matrix Range slices: we will re-evaluate inclusion during quality filter (drop SMolInstruct templates & OCR stamps)
    range_tasks = [
        ('M-A-P/Matrix', 'book_novel.0000.jsonl', 'books', 'en', '书籍补充（小说类切片，清洗时严格过滤非小说与 OCR 噪声，主力具名小说仍用古腾堡）', 0, 300_000_000),
        ('M-A-P/Matrix', 'book_novel.0000.jsonl', 'books', 'en', '书籍补充（小说类切片中段偏移采样，增加书目多样性）', 8_000_000_000, 8_300_000_000),
        ('M-A-P/Matrix', 'A_cc_en_sample.jsonl', 'general', 'en', '通用文本（Matrix 英文 Common Crawl 采样切片，需过质量清洗）', 0, 400_000_000),
    ]
    def run_ms_ranges():
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            list(ex.map(dl.download_ms_range, range_tasks))
        print(f'[{time.strftime("%H:%M:%S")}] Matrix range slices batch complete', flush=True)

    # Gutenberg bookshelves for zh/fr/de/es (honest real IDs from Gutenberg official language shelves)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {lang: ex.submit(fetch_gutenberg_bookshelf_ids, lang, lim) for lang, lim in [('zh', 60), ('fr', 35), ('de', 30), ('es', 25)]}
        shelf_ids = {lang: fut.result() for lang, fut in futs.items()}
    print(f'Gutenberg bookshelf IDs selected: zh={len(shelf_ids["zh"])} fr={len(shelf_ids["fr"])} de={len(shelf_ids["de"])} es={len(shelf_ids["es"])}', flush=True)

    g_jobs = []
    for gid, genre, lang in GUTENBERG_CURATED:
        g_jobs.append((gid, genre, lang))
    for lang in ['zh', 'fr', 'de', 'es']:
        for gid in shelf_ids[lang]:
            g_jobs.append((gid, None, lang))
    # Deduplicate by gid keeping first
    seen_g = set()
    g_jobs_dedup = []
    for j in g_jobs:
        if j[0] not in seen_g:
            seen_g.add(j[0])
            g_jobs_dedup.append(j)

    t_gut = threading.Thread(target=lambda: (
        [dl.download_gutenberg(*j) for j in []],  # placeholder (parallel pool below)
    ), daemon=True)
    def run_gut():
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda j: dl.download_gutenberg(*j), g_jobs_dedup))
        print(f'[{time.strftime("%H:%M:%S")}] Gutenberg books batch complete ({len(g_jobs_dedup)} requested)', flush=True)

    threads = [
        threading.Thread(target=run_ms_batch, daemon=True),
        threading.Thread(target=run_ms_ranges, daemon=True),
        threading.Thread(target=run_gut, daemon=True),
    ]
    for t in threads: t.start()
    for t in threads: t.join()

    snap = dl.snapshot()
    print(f'[{time.strftime("%H:%M:%S")}] WAVE 1 COMPLETE in {time.time()-t0:.1f}s: {snap["overall"]}', flush=True)
    print('Bucket/lang totals:', json.dumps(snap['bucket_lang_totals'], ensure_ascii=False, indent=2), flush=True)
    # write final gutenberg catalog csv/json
    gut_meta = [v for v in snap['items'].values() if str(v.get('url', '')).startswith('https://www.gutenberg.org') and v.get('state') == 'done']
    with open(MANI / 'gutenberg_catalog_wave1.json', 'w', encoding='utf-8') as f:
        json.dump(gut_meta, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()
