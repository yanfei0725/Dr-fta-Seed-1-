# -*- coding: utf-8 -*-
"""
Planner + dual-writer (train/val isolated by source document ID) + merge + capacity-bounded IPFP + source catalog.
Usage:
  python -u prepare_sxpl_main.py --workers 10 --min-train-budget 300000000
"""
import os, sys, json, glob, time, math, hashlib, random, re, shutil, csv
import multiprocessing as mp
from collections import Counter, defaultdict
from array import array

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import prepare_sxpl_data as psd

RAW = psd.RAW
MAN_DIR = psd.MAN_DIR
OUT_ROOT = psd.OUT_ROOT
LANGS, CONTENTS = psd.LANGS, psd.CONTENTS
ROW_TARGET, COL_TARGET = psd.ROW_TARGET, psd.COL_TARGET
CONS_LEN = psd.CONS_LEN
PAD_ID = psd.PAD_ID
BOS_ID, EOS_ID = psd.BOS_ID, psd.EOS_ID
quality_ok = psd.quality_ok
detect_lang = psd.detect_lang
chunk_document = psd.chunk_document
fmt_qa = psd.fmt_qa
clean_text_basic = psd.clean_text_basic
is_math_zh = psd.is_math_zh
is_math_other = psd.is_math_other
ml_is_non_en_non_zh = psd.ml_is_non_en_non_zh
extract_quoted_dialogue = psd.extract_quoted_dialogue
WorkerBucketWriter = psd.WorkerBucketWriter
c_in_cons_ok = psd.c_in_cons_ok

def h_pct(s, mod=50):
    return int(hashlib.md5(str(s).encode('utf-8', errors='ignore')).hexdigest()[:8], 16) % mod

def run_task_split(task, w_tr, w_val, counters, tok):
    psd.G_TOK = tok
    kind = task['kind']
    r = w_tr.rng

    def emit(text, content, pair_text=None, cues=None, sigma_fixed=None, is_v=False, force_l=None):
        text = clean_text_basic(text)
        if not quality_ok(text, content):
            counters['reject_quality'] += 1
            return
        ml = force_l or detect_lang(text)
        if ml is None:
            counters['reject_lang'] += 1
            return
        l = LANGS.index(ml)
        c = CONTENTS.index(content)
        sg = sigma_fixed if sigma_fixed is not None else (0 if len(text) < 450 else (1 if len(text) < 1150 else 2))
        w = w_val if is_v else w_tr
        n_t = w.add_raw_doc(l, c, sg, text, pair_text, cues)
        if n_t:
            counters[f'emit_{ml}_{content}'] += 1

    if kind == 'jsonl_range':
        path, start, end, schema = task['path'], task['start'], task['end'], task['schema']
        f = open(path, 'rb')
        f.seek(start)
        if start > 0: f.readline()
        pos = f.tell()
        while pos < end:
            raw_line = f.readline()
            if not raw_line: break
            pos = f.tell()
            try:
                obj = json.loads(raw_line.decode('utf-8', errors='ignore'))
            except Exception:
                continue
            is_v = (int(hashlib.md5(raw_line[:220]).hexdigest()[:8], 16) % 50 == 0)
            if schema in ('skypile', 'matrix'):
                t = obj.get('text') or ''
                for seg, sg in chunk_document(t[:4500], 'general', r, 200):
                    emit(seg, 'general', sigma_fixed=sg, is_v=is_v)
            elif schema == 'wiki_cn_filt':
                t = obj.get('completion') or obj.get('text') or ''
                for seg, sg in chunk_document(t[:4500], 'knowledge_sci', r, 200):
                    emit(seg, 'knowledge_sci', sigma_fixed=sg, is_v=is_v)
            elif schema == 'exam':
                q = obj.get('textbox_question') or obj.get('instruction') or ''
                ctx = obj.get('textbox_q_context') or obj.get('input') or ''
                ans = obj.get('textbox_answer') or obj.get('output') or ''
                ana = obj.get('textbox_answer_analysis') or ''
                full = (ctx + '\n' + q).strip()
                if is_math_zh(full + ' ' + ana):
                    txt = f"{q}\n解析：{ana}\n答案：{ans}" if ana else f"{q}\n答案：{ans}"
                    emit(txt, 'math_logic', is_v=is_v)
                else:
                    txt = fmt_qa((ctx + ' ' + q).strip(), (ans + ('（解析：' + ana + '）' if ana else '')).strip())
                    if txt: emit(txt, 'dialogue', is_v=is_v)
            elif schema == 'leetcode':
                ins, inp, out = obj.get('instruction') or '', obj.get('input') or '', obj.get('output') or ''
                txt = f"{ins}\n{inp}\n{out}"
                emit(txt, 'code', is_v=(h_pct(ins, 50) == 0))
            elif schema == 'codealpaca':
                ins, inp, out = obj.get('instruction') or '', obj.get('input') or '', obj.get('output') or ''
                emit(f"{ins}\n{inp}\n{out}".strip(), 'code', is_v=is_v)
            elif schema == 'math_qa':
                q = obj.get('instruction') or obj.get('question') or ''
                a = obj.get('output') or obj.get('answer') or ''
                emit(f"{q}\n{a}", 'math_logic', is_v=is_v)
            elif schema == 'trans_coig':
                ins, inp, out = obj.get('instruction') or '', obj.get('input') or '', obj.get('output') or ''
                txt = fmt_qa((ins + '\n' + inp).strip(), out)
                if txt: emit(txt, 'dialogue', is_v=is_v)
            elif schema == 'firefly':
                k = obj.get('kind') or ''
                if k in ('NLI',): continue
                if k == 'TextMatching':
                    raw_in = obj.get('input') or ''
                    m = re.search(r'文本1\s*[：:]\s*(.*?)\s*文本2\s*[：:]\s*(.*)', raw_in, flags=re.S)
                    if m and str(obj.get('target') or '') == '相同':
                        t1, t2 = m.group(1).strip(), m.group(2).strip()
                        txt = fmt_qa('请复述下面这句话：' + t1, t2)
                        ptxt = fmt_qa('请换一种说法表达：' + t1, t2)
                        emit(txt, 'dialogue', pair_text=ptxt, is_v=is_v)
                    continue
                if k == 'Cot':
                    q = obj.get('input') or ''
                    a = obj.get('output') or ''
                    q_clean = re.sub(r'^请一步一步认真地思考下面的问题[：:]?\s*', '', q).strip()
                    emit(f"{q_clean}\n{a}", 'math_logic', is_v=is_v)
                    continue
                if k == 'AncientPoem':
                    emit(f"{obj.get('input') or ''}\n{obj.get('output') or ''}", 'books', is_v=is_v)
                    continue
                ins, out = obj.get('input') or '', obj.get('output') or ''
                if ins and out:
                    txt = fmt_qa(ins, out)
                    if txt: emit(txt, 'dialogue', is_v=is_v)
        f.close()
        return

    if kind == 'csv_dialogue':
        import csv as _csv, ast as _ast
        path, part_i, n_parts = task['path'], task['part_i'], task['n_parts']
        with open(path, 'r', encoding='utf-8', errors='ignore', newline='') as f:
            reader = _csv.DictReader(f)
            for idx, row in enumerate(reader):
                if idx % n_parts != part_i: continue
                is_v = (h_pct(row.get('prompt_id') or str(idx), 50) == 0)
                if 'messages' in row and row['messages']:
                    try:
                        ms = _ast.literal_eval(row['messages'])
                        turns = []
                        for m in ms[:8]:
                            c = (m.get('content') or '').strip()
                            if not c: continue
                            turns.append(('<u>' if m.get('role') == 'user' else '<a>') + c)
                        txt = ('<sep>'.join(turns) + '<end>') if len(turns) >= 2 else ''
                    except Exception:
                        txt = ''
                else:
                    ins, inp, out = row.get('instruction') or '', row.get('input') or '', row.get('output') or ''
                    u = (ins + ('\n' + inp if inp.strip() else '')).strip()
                    txt = fmt_qa(u, out) or ''
                if txt: emit(txt, 'dialogue', is_v=is_v)
        return

    if kind == 'sharegpt_jsonl':
        import ast as _ast
        path, start, end = task['path'], task['start'], task['end']
        with open(path, 'rb') as f:
            f.seek(start)
            if start > 0: f.readline()
            pos = f.tell()
            while pos < end:
                raw_line = f.readline()
                if not raw_line: break
                pos = f.tell()
                is_v = (int(hashlib.md5(raw_line[:200]).hexdigest()[:8], 16) % 50 == 0)
                try:
                    obj = json.loads(raw_line.decode('utf-8', errors='ignore'))
                    conv = obj.get('conversations')
                    if isinstance(conv, str): conv = _ast.literal_eval(conv)
                    turns = []
                    for m in (conv or [])[:10]:
                        val = (m.get('value') or '').strip()
                        if not val: continue
                        turns.append(('<u>' if m.get('from') == 'human' else '<a>') + val)
                    txt = ('<sep>'.join(turns) + '<end>') if len(turns) >= 2 else ''
                except Exception:
                    txt = ''
                if txt: emit(txt, 'dialogue', is_v=is_v)
        return

    if kind == 'parquet_range':
        path = task['path']
        rg_start, rg_end = task['rg_start'], task['rg_end']
        cols, schema = task['cols'], task['schema']
        pf = pq.ParquetFile(path)
        rgs = list(range(rg_start, rg_end))
        for batch in pf.iter_batches(batch_size=200, row_groups=rgs, columns=cols):
            for obj in batch.to_pylist():
                if schema == 'starcoder':
                    c_raw = obj.get('content') or ''
                    repo = obj.get('max_stars_repo_name') or ''
                    if c_raw.startswith('<reponame>'):
                        c_raw = '\n'.join(c_raw.split('\n')[1:])
                    doc_key = str(obj.get('max_stars_repo_path') or '') + '|' + str(obj.get('id') or '')
                    is_v = (h_pct(doc_key, 50) == 0)
                    if not quality_ok(c_raw, 'code'):
                        counters['reject_quality'] += 1
                        continue
                    lines = c_raw.split('\n')
                    cur, ln, bi = [], 0, 0
                    bands = [(260, 520, 0), (540, 1150, 1), (1200, 2500, 2)]
                    segs = []
                    for lline in lines:
                        cur.append(lline); ln += len(lline) + 1
                        lo, hi, _ = bands[bi % 3]
                        if ln >= hi or (ln >= lo and r.random() < 0.2) or ln > hi * 1.4:
                            st = '\n'.join(cur)
                            sg = 0 if len(st) < 450 else (1 if len(st) < 1150 else 2)
                            segs.append((st, sg))
                            cur, ln = [], 0; bi += 1
                    if cur and ln >= 180:
                        st = '\n'.join(cur)
                        segs.append((st, 0 if len(st) < 450 else (1 if len(st) < 1150 else 2)))
                    for st, sg in segs[:8]:
                        if quality_ok(st, 'code'):
                            # Language rule: Chinese-commented code (>=60 CJK chars in code comments/docstrings) -> zh;
                            # otherwise script/stopword classification (en mostly). Documented in manifest.
                            cjk = sum(1 for ch in st if '\u4e00' <= ch <= '\u9fff')
                            ml2 = 'zh' if cjk >= 60 else (detect_lang(st) or 'en')
                            l = LANGS.index(ml2)
                            w = w_val if is_v else w_tr
                            if w.add_raw_doc(l, CONTENTS.index('code'), sg, st):
                                counters[f'emit_{ml2}_code'] += 1
                                if repo and not is_v:
                                    counters[f'repo::{repo}'] += 1
                    continue
                if schema == 'cosmopedia':
                    if (obj.get('score') or 0.0) < 0.75:
                        counters['reject_score'] += 1
                        continue
                    is_v = (h_pct(str(obj.get('id') or obj.get('source') or '') + str(abs(hash(obj.get('text') or ''))[:8] if isinstance(obj.get('text'), str) else ''), 50) == 0)
                    is_v = (int(hashlib.md5((obj.get('text') or '')[:180].encode('utf-8', errors='ignore')).hexdigest()[:8], 16) % 50 == 0)
                    t = obj.get('text') or ''
                    for seg, sg in chunk_document(t[:6000], 'knowledge_sci', r, 200):
                        emit(seg, 'knowledge_sci', sigma_fixed=sg, is_v=is_v)
                    if (obj.get('score') or 0) >= 0.8:
                        for seg, sg in chunk_document(t[:6000], 'math_logic', r, 100):
                            if is_math_zh(seg):
                                emit(seg, 'math_logic', sigma_fixed=sg, is_v=is_v)
                    # Programming tutorials in high-quality Chinese knowledge corpus -> zh/code with code fences or Python keywords
                    if c_in_code_tutorial(t):
                        t_seg = t[:5000]
                        emit(t_seg, 'code', sigma_fixed=0 if len(t_seg) < 450 else (1 if len(t_seg) < 1150 else 2), is_v=is_v)
                elif schema == 'fineweb':
                    sc = obj.get('int_score')
                    if sc is None: sc = obj.get('score') or 0
                    if sc < 3:
                        counters['reject_score'] += 1
                        continue
                    is_v = (int(hashlib.md5((obj.get('text') or '')[:180].encode('utf-8', errors='ignore')).hexdigest()[:8], 16) % 50 == 0)
                    t = obj.get('text') or ''
                    for seg, sg in chunk_document(t[:6000], 'knowledge_sci', r, 200):
                        emit(seg, 'knowledge_sci', sigma_fixed=sg, is_v=is_v)
                elif schema == 'wiki':
                    title = obj.get('title') or ''
                    t = obj.get('text') or ''
                    doc_id = str(obj.get('id') or title)
                    is_v = (h_pct(doc_id, 50) == 0)
                    h = int(hashlib.md5(title.encode('utf-8')).hexdigest()[:8], 16) % 4
                    target_c = 'knowledge_sci' if h < 3 else 'general'
                    for seg, sg in chunk_document(t[:7000], target_c, r, 200):
                        if is_math_other(seg) and ml_is_non_en_non_zh(seg):
                            emit(seg, 'math_logic', sigma_fixed=sg, is_v=is_v)
                        else:
                            emit(seg, target_c, sigma_fixed=sg, is_v=is_v)
        return

    if kind == 'math_parquet':
        path, rg_start, rg_end = task['path'], task['rg_start'], task['rg_end']
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=200, row_groups=list(range(rg_start, rg_end)), columns=['problem', 'solution']):
            for obj in batch.to_pylist():
                q, s = obj.get('problem') or '', obj.get('solution') or ''
                emit(f"{q}\n{s}", 'math_logic', is_v=(h_pct(q[:120], 50) == 0))
        return

    if kind == 'gutenberg_group':
        for b in task['books']:
            path, gid = b['path'], b['gid']
            if b.get('include_in_training') is False: continue
            # Whole-book validation split by gid (4% of books held out exclusively for val)
            is_v = (gid % 25 == 0)
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    txt = f.read(1200000)
            except Exception:
                continue
            i_s = txt.find('*** START OF THE PROJECT GUTENBERG')
            if i_s >= 0:
                nl = txt.find('\n', i_s)
                txt = txt[nl + 1:] if nl > 0 else txt[i_s:]
            i_e = txt.find('*** END OF THE PROJECT GUTENBERG')
            if i_e > 5000: txt = txt[:i_e]
            lang_meta = b.get('lang')
            lang_guess = lang_meta if lang_meta in ('zh', 'en', 'fr', 'de', 'es') else (detect_lang(txt[:6000]) or 'other')
            if lang_guess in ('fr', 'de', 'es') and len(txt) > 20000:
                for dseg in extract_quoted_dialogue(txt[3000:200000], lang_guess)[:60]:
                    emit(dseg, 'dialogue', is_v=is_v)
            for seg, sg in chunk_document(txt, 'books', r, 220):
                emit(seg, 'books', sigma_fixed=sg, is_v=is_v)
        return

    if kind == 'structured_jsonl':
        path, start, end = task['path'], task['start'], task['end']
        line_i = task.get('line_offset', 0)
        with open(path, 'rb') as f:
            f.seek(start)
            if start > 0: f.readline()
            pos = f.tell()
            while pos < end:
                raw_line = f.readline()
                if not raw_line: break
                pos = f.tell()
                line_i += 1
                try:
                    rec = json.loads(raw_line.decode('utf-8'))
                except Exception:
                    continue
                text = rec.get('text') or ''
                if len(text) < 60 or text.startswith('缺少'): continue
                is_v = (h_pct(text, 200) == 0)  # 0.5% held out for bucket validation PPL; strict OOD evaluated separately
                l = LANGS.index(rec['lang']) if rec.get('lang') in LANGS else 2
                c = CONTENTS.index('structured')
                sg = int(rec.get('sigma', 0))
                pair_text = rec.get('pair_text') or None
                cues = rec.get('cues') or []
                w = w_val if is_v else w_tr
                if w.add_raw_doc(l, c, sg, text, pair_text, cues):
                    counters[f'emit_{rec["lang"]}_structured'] += 1
        return

def c_in_code_tutorial(t):
    if sum(1 for ch in t[:3000] if '\u4e00' <= ch <= '\u9fff') < 150:
        return False
    return ('```python' in t or 'def ' in t or 'import ' in t) and t.count('\n') >= 12

def _worker_main(wid, tasks, root_tr, root_val, counters_out):
    from tokenizers import Tokenizer as _Tok
    tok = _Tok.from_file(psd.TOK_PATH)
    w_tr = WorkerBucketWriter(root_tr, wid)
    w_val = WorkerBucketWriter(root_val, wid)
    counters = Counter()
    logf = open(rf'K:\SXPL4D\runs\etl_w{wid}.log', 'w', encoding='utf-8')
    t0 = time.time()
    for ti, task in enumerate(tasks):
        try:
            run_task_split(task, w_tr, w_val, counters, tok)
        except Exception as e:
            logf.write(f"TASK ERROR kind={task.get('kind')} err={repr(e)}\n"); logf.flush()
        if ti % 5 == 0:
            logf.write(f"[{time.strftime('%H:%M:%S')}] wid={wid} task {ti+1}/{len(tasks)} kind={task['kind']} elapsed={time.time()-t0:.0f}s\n")
            logf.flush()
    meta_tr = w_tr.close()
    meta_val = w_val.close()
    logf.write(f"[{time.strftime('%H:%M:%S')}] WORKER ETL DONE wid={wid} elapsed={time.time()-t0:.0f}s\n")
    logf.close()
    with open(counters_out, 'w', encoding='utf-8') as f:
        json.dump({'meta_tr': meta_tr, 'meta_val': meta_val, 'counters': dict(counters)}, f, ensure_ascii=False)

# ---------------- Planner ----------------
def make_byte_ranges(path, schema, n_parts):
    sz = os.path.getsize(path)
    out = []
    for i in range(n_parts):
        out.append({'kind': 'jsonl_range' if schema != 'sharegpt' else 'sharegpt_jsonl',
                    'path': path, 'start': i * sz // n_parts, 'end': (i + 1) * sz // n_parts, 'schema': schema})
    return out

def make_parquet_tasks(files, schema, cols, target_mb_per_task=220):
    tasks = []
    for p in files:
        pf = pq.ParquetFile(p)
        nr = pf.num_row_groups
        # Estimate file size per row group
        fmb = os.path.getsize(p) / 1e6
        n_tasks = max(1, int(math.ceil(fmb / target_mb_per_task)))
        n_tasks = min(n_tasks, max(1, nr))
        for i in range(n_tasks):
            a, b = (i * nr) // n_tasks, ((i + 1) * nr) // n_tasks
            if a >= b and i > 0: continue
            if schema == 'math_parquet':
                tasks.append({'kind': 'math_parquet', 'path': p, 'rg_start': a, 'rg_end': max(a + 1, b)})
            else:
                tasks.append({'kind': 'parquet_range', 'path': p, 'rg_start': a, 'rg_end': max(a + 1, b), 'cols': cols, 'schema': schema})
    return tasks

def build_plans(n_workers):
    tasks = []
    # 1. SkyPile 4 files (15.9GB) -> many small byte-range tasks (512MB each) for load balance & speed caps
    for p in sorted(glob.glob(os.path.join(RAW, 'general', 'modelscope', 'AI-ModelScope__SkyPile-150B', '*.jsonl'))):
        sz_mb = os.path.getsize(p) / 1e6
        tasks.extend(make_byte_ranges(p, 'skypile', max(2, int(sz_mb // 320))))
    # 2. Matrix (400MB)
    for p in sorted(glob.glob(os.path.join(RAW, 'general', 'modelscope', 'M-A-P__Matrix', '*.jsonl'))):
        tasks.extend(make_byte_ranges(p, 'matrix', 2))
    # 3. Chinese wiki filtered jsonl (520MB)
    for p in sorted(glob.glob(os.path.join(RAW, 'general', 'modelscope', 'AI-ModelScope__wikipedia-cn-20230720-filtered', '*.jsonl'))):
        tasks.extend(make_byte_ranges(p, 'wiki_cn_filt', 3))
    # 4. Wikipedia parquets zh (6), en (6), de (1), fr (1)
    wiki_dir = os.path.join(RAW, 'general', 'modelscope', 'AI-ModelScope__wikipedia')
    for p in sorted(glob.glob(os.path.join(wiki_dir, '*.parquet'))):
        tasks.extend(make_parquet_tasks([p], 'wiki', ['id', 'title', 'text'], target_mb_per_task=300))
    # 5. Cosmopedia (4 files, score>=0.75)
    cos_dir = os.path.join(RAW, 'knowledge_sci', 'modelscope', 'opencsg__chinese-cosmopedia')
    tasks.extend(make_parquet_tasks(sorted(glob.glob(os.path.join(cos_dir, '*.parquet'))), 'cosmopedia', ['text', 'score', 'source'], target_mb_per_task=280))
    # 6. Fineweb-edu (2 files, int_score>=3)
    fw_dir = os.path.join(RAW, 'knowledge_sci', 'modelscope', 'AI-ModelScope__fineweb-edu')
    tasks.extend(make_parquet_tasks(sorted(glob.glob(os.path.join(fw_dir, '*.parquet'))), 'fineweb', ['text', 'score', 'int_score'], target_mb_per_task=300))
    # 7. COIG exam + leetcode + translated (search all COIG dirs under RAW to avoid subfolder mismatch)
    all_coig_jsonl = glob.glob(os.path.join(RAW, '*', 'modelscope', 'AI-ModelScope__COIG', '*.jsonl'))
    for p in all_coig_jsonl:
        bn = os.path.basename(p).lower()
        if 'exam' in bn:
            tasks.extend(make_byte_ranges(p, 'exam', 2))
        elif 'leetcode' in bn:
            tasks.extend(make_byte_ranges(p, 'leetcode', 2))
        elif 'translated' in bn:
            tasks.extend(make_byte_ranges(p, 'trans_coig', 2))
    # 8. Starcoderdata (26 files, ~8.8GB)
    sc_dir = os.path.join(RAW, 'code', 'modelscope', 'AI-ModelScope__starcoderdata')
    tasks.extend(make_parquet_tasks(sorted(glob.glob(os.path.join(sc_dir, '*.parquet'))), 'starcoder',
                                    ['max_stars_repo_name', 'max_stars_repo_path', 'id', 'content'], target_mb_per_task=320))
    # CodeAlpaca
    for p in glob.glob(os.path.join(RAW, 'code', 'modelscope', 'AI-ModelScope__CodeAlpaca-20k', '*.jsonl')):
        tasks.extend(make_byte_ranges(p, 'codealpaca', 1))
    # 9. Math: MathInstruct, MetaMathQA, NuminaMath-CoT
    for p in glob.glob(os.path.join(RAW, 'math_logic', 'modelscope', 'AI-ModelScope__MathInstruct', '*.jsonl')):
        tasks.extend(make_byte_ranges(p, 'math_qa', 2))
    for p in glob.glob(os.path.join(RAW, 'math_logic', 'modelscope', 'AI-ModelScope__MetaMathQA', '*.jsonl')):
        tasks.extend(make_byte_ranges(p, 'math_qa', 2))
    nm_dir = os.path.join(RAW, 'math_logic', 'modelscope', 'AI-ModelScope__NuminaMath-CoT')
    tasks.extend(make_parquet_tasks(sorted(glob.glob(os.path.join(nm_dir, '*.parquet'))), 'math_parquet', [], target_mb_per_task=260))
    # 10. Dialogue: alpaca zh/en csv, sharegpt en/zh, ultrachat 3 csv, Firefly
    dlg_dir = os.path.join(RAW, 'dialogue', 'modelscope')
    for slug in ('AI-ModelScope__alpaca-gpt4-data-en', 'AI-ModelScope__alpaca-gpt4-data-zh'):
        for p in glob.glob(os.path.join(dlg_dir, slug, '*.csv')):
            for part_i in range(4):
                tasks.append({'kind': 'csv_dialogue', 'path': p, 'part_i': part_i, 'n_parts': 4})
    for p in glob.glob(os.path.join(dlg_dir, 'AI-ModelScope__sharegpt_gpt4', '*.jsonl')):
        tasks.extend(make_byte_ranges(p, 'sharegpt', 4))
    for p in glob.glob(os.path.join(dlg_dir, 'AI-ModelScope__ultrachat_200k', '*.csv')):
        for part_i in range(6):
            tasks.append({'kind': 'csv_dialogue', 'path': p, 'part_i': part_i, 'n_parts': 6})
    for p in glob.glob(os.path.join(dlg_dir, 'AI-ModelScope__Firefly-train-1.1M', '*.jsonl')):
        tasks.extend(make_byte_ranges(p, 'firefly', 8))
    # 11. Gutenberg books grouped (include zh catalog + foreign catalog)
    all_books = []
    for f in sorted(glob.glob(os.path.join(MAN_DIR, 'gutenberg_catalog_wave*.json'))):
        try:
            j = json.load(open(f, encoding='utf-8'))
            if isinstance(j, dict): j = j.get('books', []) or j.get('items', [])
            all_books.extend(j)
        except Exception: pass
    zh_man = os.path.join(MAN_DIR, 'gutenberg_zh_catalog.json')
    if os.path.exists(zh_man):
        all_books.extend(json.load(open(zh_man, encoding='utf-8')))
    # Deduplicate by gid and verify file exists
    seen_gid, clean_books = set(), []
    for b in all_books:
        gid = b.get('gid')
        p = b.get('path')
        if not gid or gid in seen_gid or not p or not os.path.exists(p): continue
        if b.get('include_in_training') is False: continue
        # For foreign books, lang None needs detection inside chunk (emit detects per segment anyway)
        seen_gid.add(gid)
        is_zh_cat = ('gutenberg_zh' in p) or (b.get('author_cn') is not None) or (b.get('genre_cn') is not None and b.get('lang') is None)
        raw_title = b.get('title_zh') or b.get('title') or ''
        clean_books.append({'gid': gid, 'path': p, 'lang': b.get('lang'), 'title': raw_title, 'title_zh': b.get('title_zh') or '',
                            'is_zh_catalog': bool(is_zh_cat),
                            'author': b.get('author_cn') or b.get('author') or '', 'genre': b.get('genre_cn') or b.get('genre') or '',
                            'bytes': b.get('bytes') or os.path.getsize(p), 'include_in_training': True})
    r_shuf = random.Random(20270101)
    r_shuf.shuffle(clean_books)
    grp = 24
    for i in range(0, len(clean_books), grp):
        tasks.append({'kind': 'gutenberg_group', 'books': clean_books[i:i + grp]})
    # 12. Structured generated training jsonl (explicit structured_jsonl kind)
    st_path = os.path.join(OUT_ROOT, 'structured_gen', 'structured_train.jsonl')
    if os.path.exists(st_path):
        sz = os.path.getsize(st_path)
        for i in range(8):
            tasks.append({'kind': 'structured_jsonl', 'path': st_path, 'start': i * sz // 8, 'end': (i + 1) * sz // 8})

    # Assign tasks to workers in balanced round-robin, interleaved by kind so every worker gets a mix
    by_kind = defaultdict(list)
    for t in tasks:
        by_kind[t['kind']].append(t)
    worker_tasks = [[] for _ in range(n_workers)]
    for kind, lst in by_kind.items():
        r_shuf.shuffle(lst)
        for i, t in enumerate(lst):
            worker_tasks[(i * 7 + len(kind)) % n_workers].append(t)
    summary = {k: len(v) for k, v in by_kind.items()}
    print('[plan] task counts by kind:', summary, 'total=', len(tasks), 'clean_books=', len(clean_books), flush=True)
    return worker_tasks, clean_books

# ---------------- Merge shard files into unified 63 buckets ----------------
def merge_split(root_shards, out_dir, n_workers, is_validation):
    os.makedirs(out_dir, exist_ok=True)
    import numpy as np
    merged_meta = {}
    for l in range(3):
        for c in range(7):
            for sg in range(3):
                key_name = f'L{l}_C{c}_S{sg}'
                shards_m = []
                for w in range(n_workers):
                    d = os.path.join(root_shards, f'shard_{w}', key_name)
                    mp_path = os.path.join(d, 'meta.json')
                    if os.path.exists(mp_path):
                        m = json.load(open(mp_path, encoding='utf-8'))
                        if m['n_tokens'] > 0:
                            shards_m.append((d, m))
                d_out = os.path.join(out_dir, key_name)
                os.makedirs(d_out, exist_ok=True)
                tot_tok, tot_docs, tot_pairs = 0, 0, 0
                ft = open(os.path.join(d_out, 'tokens.u16'), 'wb')
                fa = open(os.path.join(d_out, 'ast.u8'), 'wb')
                fc = open(os.path.join(d_out, 'cons.u16'), 'wb')
                f_off_path = os.path.join(d_out, 'offsets.u32')
                with open(f_off_path, 'wb') as fo:
                    for d, m in shards_m:
                        base = tot_tok
                        for fn, out_f in (('tokens.u16', ft), ('ast.u8', fa), ('cons.u16', fc)):
                            src_p = os.path.join(d, fn)
                            if os.path.exists(src_p) and os.path.getsize(src_p) > 0:
                                with open(src_p, 'rb') as fi:
                                    while True:
                                        blk = fi.read(8 << 20)
                                        if not blk: break
                                        out_f.write(blk)
                        off_p = os.path.join(d, 'offsets.u32')
                        if os.path.exists(off_p) and os.path.getsize(off_p) > 0:
                            arr = np.fromfile(off_p, dtype='<u4').reshape(-1, 2)
                            arr[:, 0] += base
                            arr[:, 1] += base
                            arr.tofile(fo)
                        tot_tok += m['n_tokens']
                        tot_docs += m['n_docs']
                        tot_pairs += m.get('n_pairs', 0)
                ft.close(); fa.close(); fc.close()
                meta = {'n_tokens': tot_tok, 'n_docs': tot_docs, 'n_pairs': tot_pairs,
                        'lang': LANGS[l], 'lang_idx': l, 'content': CONTENTS[c], 'content_idx': c,
                        'sigma': sg, 'is_validation': bool(is_validation), 'path': d_out}
                with open(os.path.join(d_out, 'meta.json'), 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=1)
                merged_meta[key_name] = meta
    return merged_meta

# ---------------- IPFP (Sinkhorn) exact & capacity-constrained ----------------
def ipfp_exact(row_target, col_target, iters=2000, tol=1e-13):
    R, C = len(row_target), len(col_target)
    M = [[1.0 / (R * C) for _ in range(C)] for _ in range(R)]
    for it in range(iters):
        for i in range(R):
            s = sum(M[i])
            if s > 0:
                f = row_target[i] / s
                for j in range(C): M[i][j] *= f
        for j in range(C):
            s = sum(M[i][j] for i in range(R))
            if s > 0:
                f = col_target[j] / s
                for i in range(R): M[i][j] *= f
        r_err = max(abs(sum(M[i]) - row_target[i]) for i in range(R))
        c_err = max(abs(sum(M[i][j] for i in range(R)) - col_target[j]) for j in range(C))
        if max(r_err, c_err) < tol:
            break
    r_err = max(abs(sum(M[i]) - row_target[i]) for i in range(R))
    c_err = max(abs(sum(M[i][j] for i in range(R)) - col_target[j]) for j in range(C))
    return M, {'iterations': it + 1, 'max_row_marginal_error': r_err, 'max_col_marginal_error': c_err}

def ipfp_capacity_bounded(row_target, col_target, U_norm, iters_outer=60, iters_inner=80):
    """Cell upper bounds U_norm[i][j] (sums need not exceed 1 -> requires sum(U)>=1 and feasible margins).
    Biproportional scaling on unfrozen cells with saturated cells fixed at U."""
    R, C = len(row_target), len(col_target)
    M = [[min(U_norm[i][j], row_target[i] * col_target[j]) for j in range(C)] for i in range(R)]
    frozen = [[False] * C for _ in range(R)]
    for it_o in range(iters_outer):
        changed = False
        # Freeze cells at or above cap (within tiny tolerance)
        for i in range(R):
            for j in range(C):
                if not frozen[i][j] and M[i][j] >= U_norm[i][j] * (1 - 1e-9):
                    M[i][j] = U_norm[i][j]
                    frozen[i][j] = True
                    changed = True
        for _ in range(iters_inner):
            # Scale unfrozen cells per row
            for i in range(R):
                f_sum = sum(M[i][j] for j in range(C) if frozen[i][j])
                need_r = max(0.0, row_target[i] - f_sum)
                u_sum = sum(M[i][j] for j in range(C) if not frozen[i][j])
                if u_sum > 1e-30:
                    s = need_r / u_sum
                    for j in range(C):
                        if not frozen[i][j]: M[i][j] *= s
            # Scale unfrozen cells per col
            for j in range(C):
                f_sum = sum(M[i][j] for i in range(R) if frozen[i][j])
                need_c = max(0.0, col_target[j] - f_sum)
                u_sum = sum(M[i][j] for i in range(R) if not frozen[i][j])
                if u_sum > 1e-30:
                    s = need_c / u_sum
                    for i in range(R):
                        if not frozen[i][j]: M[i][j] *= s
        if not changed and it_o >= 1:
            # run a few more polish iterations without change
            pass
    # Final polish
    for _ in range(200):
        for i in range(R):
            f_sum = sum(M[i][j] for j in range(C) if frozen[i][j])
            need_r = max(0.0, row_target[i] - f_sum)
            u_sum = sum(M[i][j] for j in range(C) if not frozen[i][j])
            if u_sum > 1e-30:
                for j in range(C):
                    if not frozen[i][j]: M[i][j] = min(U_norm[i][j], M[i][j] * (need_r / u_sum))
        for j in range(C):
            f_sum = sum(M[i][j] for i in range(R) if frozen[i][j])
            need_c = max(0.0, col_target[j] - f_sum)
            u_sum = sum(M[i][j] for i in range(R) if not frozen[i][j])
            if u_sum > 1e-30:
                for i in range(R):
                    if not frozen[i][j]: M[i][j] = min(U_norm[i][j], M[i][j] * (need_c / u_sum))
    return M, frozen

def write_schedules(meta_tr, out_root, realized_M):
    """Write schedule_train.tsv & schedule_val.tsv for native C++ single-bucket-per-batch DataLoader.
    P(l,c,sigma) = realized_M[l][c] * q_sigma(l,c) where q_sigma is proportional to base sigma weights [0.35,0.4,0.25]
    normalized over non-empty sigma buckets that have >= 32768 tokens (enough non-repeating windows).
    Every batch is drawn from ONE bucket only."""
    base_q = {0: 0.35, 1: 0.40, 2: 0.25}
    rows = []
    for l in range(3):
        for c in range(7):
            avail_s = {sg: meta_tr.get(f'L{l}_C{c}_S{sg}', {}).get('n_tokens', 0) for sg in (0, 1, 2)}
            ok_s = [sg for sg in (0, 1, 2) if avail_s[sg] >= 32768]
            if not ok_s:
                ok_s = [sg for sg in (0, 1, 2) if avail_s[sg] > 4096]
            if not ok_s or realized_M[l][c] <= 0:
                continue
            q_sum = sum(base_q[sg] for sg in ok_s)
            for sg in ok_s:
                m = meta_tr[f'L{l}_C{c}_S{sg}']
                p_mass = realized_M[l][c] * (base_q[sg] / q_sum)
                rows.append((l, c, sg, m['path'], p_mass, m['n_tokens'], m['n_docs'], m['n_pairs']))
    # normalize p to sum 1
    psum = sum(r[4] for r in rows)
    rows = [(l, c, sg, pth, pm / psum, nt, nd, np_) for (l, c, sg, pth, pm, nt, nd, np_) in rows]
    tsv_path = os.path.join(out_root, 'schedule_train.tsv')
    with open(tsv_path, 'w', encoding='utf-8') as f:
        f.write("# l c sigma dir p_mass n_tokens n_docs n_pairs\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.12f}\t{r[5]}\t{r[6]}\t{r[7]}\n")
    # Validation TSV: fixed val eval batches from validation buckets (proportional to 3x7 target where val exists)
    val_dir = os.path.join(OUT_ROOT, 'buckets_val')
    vrows = []
    for l in range(3):
        for c in range(7):
            # pick middle sigma=1 if exists else any available
            for sg in (1, 0, 2):
                d = os.path.join(val_dir, f'L{l}_C{c}_S{sg}')
                mp = os.path.join(d, 'meta.json')
                if os.path.exists(mp):
                    m = json.load(open(mp, encoding='utf-8'))
                    if m['n_tokens'] >= 16384:
                        vrows.append((l, c, sg, d, ROW_TARGET[l] * COL_TARGET[c], m['n_tokens'], m['n_docs'], m['n_pairs']))
                        break
    vsum = sum(r[4] for r in vrows) or 1.0
    with open(os.path.join(out_root, 'schedule_val.tsv'), 'w', encoding='utf-8') as f:
        f.write("# l c sigma dir p_mass n_tokens n_docs n_pairs\n")
        for r in vrows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]/vsum:.12f}\t{r[5]}\t{r[6]}\t{r[7]}\n")
    return tsv_path, rows

def write_source_report(clean_books, repo_counters, merged_meta_tr, summary_stats):
    os.makedirs(r'K:\SXPL4D\reports', exist_ok=True)
    # Books CSV appendix in manifests
    csv_path = os.path.join(MAN_DIR, 'all_books_catalog_clean.csv')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['gid', '书名_title', '中文书名', '作者_author', '体裁类型_genre', '目录标记语种', '字节数', '是否入训', '文件路径'])
        for b in clean_books:
            w.writerow([b['gid'], b['title'], b.get('title_zh', ''), b['author'], b['genre'], b.get('lang') or '自动判别', b['bytes'], '是', b['path']])
    # Top repos used in code
    repos = []
    for k, v in repo_counters.items():
        if k.startswith('repo::'):
            repos.append((k[6:], v))
    repos.sort(key=lambda x: -x[1])
    top_repos = repos[:160]
    distinct_repos = len(repos)
    with open(os.path.join(MAN_DIR, 'github_repos_used.json'), 'w', encoding='utf-8') as f:
        json.dump({'distinct_repos_in_sampled_code': distinct_repos, 'top_repos_by_segments': repos[:2000]}, f, ensure_ascii=False, indent=1)

    zh_books = [b for b in clean_books if b.get('is_zh_catalog') or (b['path'].find('gutenberg_zh') >= 0)]
    lines = []
    lines.append('# SXPL-4D 数据来源与用途总清单（自动实测生成）\n')
    lines.append(f'- 生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    lines.append('- **重要口径区分**：20 亿 Token 是用户设定的目标混合配比规模（对应配比权重），不是已经完成训练的 Token 数。本清单标注的是实际扫描/清洗并写入物理分桶的数据来源。\n')
    lines.append('\n## 一、社区 / 平台来源总表（精确 slug 与用途）\n')
    lines.append('| 来源平台 / 渠道 | 精确数据集 slug 或仓库来源 | 本地大小与文件 | 清洗与质量筛选规则 | 归入内容桶与用途 |')
    lines.append('|---|---|---|---|---|')
    rows_info = [
        ('魔搭 ModelScope', '`AI-ModelScope/SkyPile-150B`（上游：昆仑万维 Skywork 天工 SkyPile 中文网页语料）', '4 个 jsonl 共 15.9 GB', '去重 SimHash、去乱码/低字密比/重复行，取 220–2400 字变长段落并按段长分 σ', '`general` 中文通用网页（zh 主力）'),
        ('魔搭 ModelScope', '`M-A-P/Matrix`（CommonCrawl 英文网页子集 `A_cc_en`）', '400 MB jsonl（`text`）', '强制剥离 SMolInstruct 改写模板句（`Here is an extract...`、`Write an informative...`）再筛质量', '`general` 英文网页补充'),
        ('魔搭 ModelScope', '`AI-ModelScope/wikipedia`（上游：Wikimedia 维基百科 2023-11-01 快照）', 'zh 6 片 1.72GB、en 6 片 2.0GB、de 781MB、fr 769MB（parquet）', '不读取 url 字段；整篇维基按 `id` 哈希切 train/val 防泄漏；按标题哈希 3:1 拆分到百科知识与通用', '`knowledge_sci`（百科知识）+ `general`（部分条目）+ 德法数学条目入 `math_logic`（`other` 语种）'),
        ('魔搭 ModelScope', '`AI-ModelScope/wikipedia-cn-20230720-filtered`', '520 MB jsonl（`completion`）', '质量/语言/去重筛选', '`knowledge_sci` 中文百科知识'),
        ('魔搭 ModelScope', '`opencsg/chinese-cosmopedia`（OpenCSG 中文合成百科）', '4 片各 1.21GB parquet，含 `score/source/data_format`', '硬质量阈值 `score >= 0.75`；`score>=0.8` 且含数学关键词的片段拆入数学桶，含代码块/函数定义的中文教程拆入代码桶', '`knowledge_sci` 中文主力，部分入 `math_logic`（zh）与 `code`（zh）'),
        ('魔搭 ModelScope', '`AI-ModelScope/fineweb-edu`（上游：HuggingFaceFW FineWeb-Edu / CommonCrawl 教育域名过滤）', '2 片各 2.15GB parquet（含 `score/int_score/language`）', '硬阈值 `int_score >= 3`（或 `score >= 3`），去重去模板', '`knowledge_sci` 英文高质量科普/教育主力'),
        ('魔搭 ModelScope', '`AI-ModelScope/starcoderdata`（上游数据体系：BigCode The Stack，原始代码托管于 GitHub）', '9 种语言 26 片 parquet 共约 8.8GB（python/cpp/c/java/js/go/rust/ts/cuda）', '剥 `<reponame>` 头、去 minified 单行/超长 base64 串、行均长 <160、符号占比 0.40–0.93；按文件 id 哈希切 val；中文字符≥60 的带中文注释代码归 `zh`，其余按语言识别归 `en`', '`code`（代码语法、算法、跨语言标识符理解）'),
        ('魔搭 ModelScope', '`AI-ModelScope/COIG`（指令考试/代码/翻译子集）', '`leetcode_instructions.jsonl`(31MB)、`exam_instructions.jsonl`(76MB)、`translated_instructions.jsonl`', 'LeetCode 中文算法解析+代码入代码桶；考试题中数学关键词≥2 且含数字/运算符的入数学桶，其余入考试问答指令桶', '`code`（zh）、`math_logic`（zh）、`dialogue`（zh/en）'),
        ('魔搭 ModelScope', '`AI-ModelScope/CodeAlpaca-20k`', '7 MB jsonl（`instruction/input/output`）', '代码问答对拼接后筛质量与语言', '`code` 英文代码指令补充'),
        ('魔搭 ModelScope', '`AI-ModelScope/MathInstruct`、`AI-ModelScope/MetaMathQA`、`AI-ModelScope/NuminaMath-CoT`', '201MB + 235MB jsonl；5 片共约 1.2GB parquet', '去重与质量过滤，题面+解答拼接；按题面前缀哈希切验证集', '`math_logic` 英文数学与 CoT 推理主力'),
        ('魔搭 ModelScope', '`AI-ModelScope/Firefly-train-1.1M`（中文指令社区汇集）', '1.17GB jsonl（含 kind 字段）', 'NLI 类型不重复入本桶（专用于结构化 S2 抽取源）；`Cot` 剥掉中文外壳后归入英文 GSM8K 数学；`AncientPoem` 入中文古典书籍文学；`TextMatching` `target==相同` 真实改写对用于同桶一致性配对；其余 QA/摘要/阅读理解入指令对话', '`dialogue`（zh 主力）、`math_logic`（en 补充）、`books`（古诗补充）'),
        ('魔搭 ModelScope', '`AI-ModelScope/alpaca-gpt4-data-zh`、`AI-ModelScope/alpaca-gpt4-data-en`、`AI-ModelScope/sharegpt_gpt4`、`AI-ModelScope/ultrachat_200k`', 'Alpaca CSV 88MB+32MB、ShareGPT jsonl 352MB+154MB、UltraChat CSV 1.43GB', '统一用扁平特殊 token `<u>...<a>...<sep>...<end>`（不用不存在的闭合标签）拼接多轮对话，按实测语种入桶', '`dialogue`（中英文指令对话与多轮问答）'),
        ('魔搭 ModelScope', '`AI-ModelScope/MuSR`（多步叙事推理基准：时空位置追踪 / 谋杀排除 / 团队约束分配）', '3 个 CSV（murder_mystery、object_placements、team_allocation）', '按行号 `i%10==9` 隔离 OOD，其余入训练；**如实标注：属状态追踪/约束逻辑推理数据，不是知识图谱三元组**', '仅用于 `structured`（5% 结构化关系）的 S4 叙事推理子源'),
        ('DBpedia 官方 SPARQL 端点（直接查询抓取）', '20 个谓词各 1,200 条真实三元组 + 公司创始人关系（`dbpedia_sparql/`）', '24,000 条 + 784 条真实三元组（带 `s_uri/o_uri`）', '按 `o_uri` 去同义 label 重复；按 `md5(s_uri)%10==9` 把 10% 实体主体严格切给 OOD，其余 90% 训练专用', 'S4 真实知识数据（`real_kg`），生成关系组合、2跳图路径、冲突 P 与 ¬P、闭世界缺失判断样本'),
        ('Wikidata 官方 API（直接抓取）', '带时间限定词（start_time/end_time）的真实陈述（`wd_triples_labeled`、`claims_extracted`）', '581 条标注三元组 + 154 人物 claims（含起止时间区间）', '解析限定词起止年份，要求 `ye > ys`；按 `qid` 哈希切 train/OOD', 'S4 中“同一实体随时间属性变化”真实时间区间样本及法德西语原生改写'),
        ('Project Gutenberg 古腾堡计划官方主站', '`https://www.gutenberg.org`（`l.zh` 中文书目检索 + 波次 1–4 多语种公版书库）', f'外文合格目录书 + 中文合格入库书（见下方书目表），中文候选 444 本中 418 本合格入库（170 MB）', '剔除成人露骨情色作品（gid 52200、52205 等）、剔除仅英文译本无中文正文的条目（CJK<1200）、剔除音频占位；剥离 Gutenberg 头尾声明；**整本书按 `gid%25==0` 只进验证集或只进训练集**；从法/德/西小说中抽取连续 ≥4 段引号对白作为真实文学对话', '`books`（各语种书籍与长篇小说主力）、`other` `dialogue`（法/德/西文学真实对白）'),
        ('本地合成与人工种子（无外部社区版权来源）', 'S1 自研随机图拓扑程序生成器、S3 48 个手写领域故事种子（另 8 个故事种子仅 OOD 用，训练零调用）', '结构化关系生成语料', '6 能力×4 来源均衡 + 约 50% 矛盾负样本对照与 45% 可回答对照，防“只看触发词瞎猜”；4 种扁平格式混合', '`structured`（5%）中的 `program` 与 `manual` 源'),
    ]
    for r in rows_info:
        lines.append('| ' + ' | '.join(r) + ' |')
    lines.append(f'\n## 二、GitHub 原始代码仓库实例（上游为 BigCode The Stack → 魔搭 `AI-ModelScope/starcoderdata` 镜像）\n')
    lines.append(f'代码样本中实际识别到 **{distinct_repos} 个不同的 GitHub 仓库**（字段 `max_stars_repo_name` 精确记录 `owner/repo`）。以下按采样覆盖片段数列出前 160 个代表性仓库：\n')
    for i in range(0, len(top_repos), 8):
        chunk_r = top_repos[i:i+8]
        lines.append('- ' + '、'.join(f'`{name}`' for name, _ in chunk_r))
    lines.append('\n## 三、公版小说与书籍逐本清单（具体书名、作者、体裁）\n')
    lines.append(f'共纳入清洗目录的公版书籍 **{len(clean_books)} 本**（其中中文书籍 {len(zh_books)} 本；已剔除的成人露骨作品与纯英译本不计入训练）。完整逐本 CSV 表位于 `data/manifests/all_books_catalog_clean.csv`。\n')
    lines.append('### 3.1 中文公版书籍（按体裁归类并逐本列出书名与作者）\n')
    from collections import defaultdict as _dd
    by_g = _dd(list)
    for b in zh_books:
        by_g[b['genre']].append(b)
    for g in sorted(by_g.keys()):
        bl = by_g[g]
        titles = '、'.join(f"《{b['title'].split('(')[0].strip() if not b['title'].startswith('《') else b['title'].strip('《》')}》({b['author'].split(' ')[0][:12]})" if b['title'] else str(b['gid']) for b in bl[:45])
        if len(bl) > 45:
            titles += f' 等共 {len(bl)} 本'
        lines.append(f'- **{g}**（{len(bl)} 本）：{titles}')
    lines.append('\n### 3.2 外文公版书籍（英文 / 法文 / 德文 / 西班牙文，具体代表书目与体裁）\n')
    by_lang_g = _dd(list)
    for b in clean_books:
        if b in zh_books: continue
        lg = b.get('lang') or 'auto'
        by_lang_g[(lg, b['genre'])].append(b)
    for (lg, g), bl in sorted(by_lang_g.items(), key=lambda x: (-len(x[1]), x[0][0]))[:40]:
        sample_t = '、'.join(f"{b['title'][:48]} — {b['author'][:22]}" for b in bl[:8] if b['title'])
        lines.append(f'- 语种 `{lg}` / 体裁 `{g}`（共 {len(bl)} 本）：{sample_t} 等')
    lines.append('\n## 四、物理分桶结果（训练集 63 桶与验证集 63 桶）与 3×7 IPFP 配比表\n')
    lines.append('- 长期铁律落实：**所有数据先过质量门，再写入 `(语言 zh/en/other × 内容 7 类 × 场景尺度 σ∈{0,1,2})` 63 个物理目录**（`K:\\SXPL4D\\data\\buckets_train` 和独立验证目录 `buckets_val`）。')
    lines.append('- **绝不混池随机采样**：C++ DataLoader 每一步只从一个 `(l, c, σ)` 桶内连续抽取 `B` 条独立序列组成一批（该批的语言、内容类别、σ 组完全相同），桶的选择概率严格服从 IPFP 求出的 `3×7` 联合表展开到 σ 的概率 `P(l,c,σ)`，因此长期累计 token 占比精确逼近目标，而单批内部纯净。')
    lines.append('- `σ` 语义说明：由于本模型是自回归语言模型（非扩散模型），`σ` 在此定义为**上下文依赖尺度 / 恢复掩码强度分组**：`σ=0` 短程局部（<450 字符，恢复掩码率 0.08）、`σ=1` 中程跨句（450–1150 字符，掩码率 0.15）、`σ=2` 长程多跳/长上下文（≥1150 字符，掩码率 0.22）。每个批的 σ 相同，恢复掩码强度与上下文尺度匹配。')
    lines.append('\n```json\n' + json.dumps(summary_stats, ensure_ascii=False, indent=2)[:14000] + '\n```\n')
    with open(r'K:\SXPL4D\reports\DATA_SOURCES.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(os.path.join(MAN_DIR, 'data_mix_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2)
    return distinct_repos, len(zh_books)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-epochs-per-doc', type=float, default=4.0)
    ap.add_argument('--size-for-cap-mtokens', type=float, default=2000.0, help='Reference token budget (in millions) used to scale capacity bounds for schedule probabilities')
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(r'K:\SXPL4D\runs', exist_ok=True)
    root_tr_sh = os.path.join(OUT_ROOT, 'etl_train_shards')
    root_val_sh = os.path.join(OUT_ROOT, 'etl_val_shards')
    worker_tasks, clean_books = build_plans(args.workers)
    os.makedirs(r'K:\SXPL4D\data\manifests', exist_ok=True)

    ctx = mp.get_context('spawn')
    procs = []
    t0 = time.time()
    for wid in range(args.workers):
        cout = rf'K:\SXPL4D\runs\etl_counters_{wid}.json'
        if os.path.exists(cout):
            try: os.remove(cout)
            except Exception: pass
        p = ctx.Process(target=_worker_main, args=(wid, worker_tasks[wid], root_tr_sh, root_val_sh, cout))
        p.start()
        procs.append(p)
    while any(p.is_alive() for p in procs):
        time.sleep(20)
        done = sum(1 for w in range(args.workers) if os.path.exists(rf'K:\SXPL4D\runs\etl_counters_{w}.json'))
        # Sum shard tokens so far
        print(f'[{time.strftime("%H:%M:%S")}] ETL running: workers finished={done}/{args.workers} elapsed={time.time()-t0:.0f}s', flush=True)
    for p in procs:
        assert p.exitcode == 0, f'ETL worker failed exitcode={p.exitcode}'
    print(f'[etl] All {args.workers} workers finished in {time.time()-t0:.0f}s. Merging buckets...', flush=True)

    meta_tr = merge_split(root_tr_sh, os.path.join(OUT_ROOT, 'buckets_train'), args.workers, False)
    meta_val = merge_split(root_val_sh, os.path.join(OUT_ROOT, 'buckets_val'), args.workers, True)

    # Aggregate repo counters and emission counters
    tot_counters = Counter()
    for w in range(args.workers):
        p = rf'K:\SXPL4D\runs\etl_counters_{w}.json'
        if os.path.exists(p):
            j = json.load(open(p, encoding='utf-8'))
            tot_counters.update(j['counters'])

    # Supply matrix S_avail[l][c] on train buckets
    S = [[0 for _ in range(7)] for _ in range(3)]
    for l in range(3):
        for c in range(7):
            S[l][c] = sum(meta_tr.get(f'L{l}_C{c}_S{sg}', {}).get('n_tokens', 0) for sg in (0, 1, 2))

    M_exact, exact_info = ipfp_exact(ROW_TARGET, COL_TARGET)
    # Capacity upper bounds: allow up to max_epochs_per_doc per document over a reference total token budget.
    # U_norm[l][c] = min(1.0, (S[l][c] * max_epochs) / (size_ref_tokens)) so that target T_train = size_ref_tokens respects repeat cap.
    T_ref = args.size_for_cap_mtokens * 1e6
    U = [[min(1.0, (S[l][c] * args.max_epochs_per_doc) / T_ref) for _ in range(7)] for l in range(3)]
    M_cap, frozen = ipfp_capacity_bounded(ROW_TARGET, COL_TARGET, U)
    # Normalize to sum 1 (all margins still sum to 1 when feasible)
    msum = sum(sum(r) for r in M_cap)
    M_cap_norm = [[x / msum for x in r] for r in M_cap]
    r_m = [sum(M_cap_norm[i]) for i in range(3)]
    c_m = [sum(M_cap_norm[i][j] for i in range(3)) for j in range(7)]

    tsv_path, sched_rows = write_schedules(meta_tr, OUT_ROOT, M_cap_norm)

    summary_stats = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'etl_elapsed_sec': round(time.time() - t_start, 1),
        'language_target_margins': {'zh': 0.55, 'en': 0.40, 'other': 0.05},
        'content_target_margins': dict(zip(CONTENTS, COL_TARGET)),
        'ipfp_exact_3x7_unconstrained': M_exact,
        'ipfp_exact_marginal_errors': exact_info,
        'capacity_reference': {'ref_token_budget_for_repeat_cap': T_ref, 'max_epochs_per_doc_allowed': args.max_epochs_per_doc,
                               'note': 'Schedule probabilities are independent of final trained tokens; this reference budget sets how much a tiny bucket may be upsampled.'},
        'ipfp_capacity_bounded_schedule_table_3x7': M_cap_norm,
        'realized_lang_marginals': {'zh': r_m[0], 'en': r_m[1], 'other': r_m[2]},
        'realized_content_marginals': dict(zip(CONTENTS, c_m)),
        'train_available_tokens_supply_S_by_lang_content': {
            LANGS[l]: {CONTENTS[c]: S[l][c] for c in range(7)} for l in range(3)
        },
        'implied_max_repetitions_at_ref_budget_by_cell': {
            LANGS[l]: {CONTENTS[c]: round(T_ref * M_cap_norm[l][c] / max(S[l][c], 1), 3) for c in range(7)} for l in range(3)
        },
        'schedule_active_buckets_count': len(sched_rows),
        'validation_active_buckets_count': sum(1 for l in range(3) for c in range(7) if meta_val.get(f'L{l}_C{c}_S1', {}).get('n_tokens', 0) > 0 or meta_val.get(f'L{l}_C{c}_S0', {}).get('n_tokens', 0) > 0),
        'quality_rejection_counts': {k: v for k, v in tot_counters.items() if k.startswith('reject_')},
        'emitted_segment_counts_by_lang_content': {k: v for k, v in tot_counters.items() if k.startswith('emit_')},
        'structured_ood_file_for_strict_eval': r'K:\SXPL4D\data\structured_gen\structured_ood.jsonl',
        'bucket_layout': {'train_root': os.path.join(OUT_ROOT, 'buckets_train'), 'val_root': os.path.join(OUT_ROOT, 'buckets_val'),
                          'files_per_bucket': ['tokens.u16 (uint16 with <s>=2 </s>=3)', 'ast.u8 (0..6 labels, 255=background->-1 in C++)', 'offsets.u32 ([start,end) pairs per doc)', 'cons.u16 (optional 512-token halves per pair)'],
                          'batch_purity_rule': 'C++ DataLoader samples ALL B sequences of a batch from a SINGLE (l,c,sigma) bucket; bucket index chosen via deficit accumulator matching schedule_train.tsv P(l,c,sigma).'},
        'sigma_definition': {'0': '短程局部上下文 <450 字符 (recover mask p=0.08)', '1': '中程跨句上下文 450–1150 字符 (recover mask p=0.15)', '2': '长程多实体/长上下文 >=1150 字符 (recover mask p=0.22)'},
        'ast_classes': psd.AST_NAMES,
    }
    distinct_repos, n_zh_books = write_source_report(clean_books, tot_counters, meta_tr, summary_stats)
    # Mark zh catalog flag on clean_books AFTER writing (add before write_source_report next run: compute now and rewrite small patch)
    print(json.dumps({
        'elapsed_sec': summary_stats['etl_elapsed_sec'],
        'S_supply_tokens': summary_stats['train_available_tokens_supply_S_by_lang_content'],
        'realized_lang_marginals': summary_stats['realized_lang_marginals'],
        'realized_content_marginals': summary_stats['realized_content_marginals'],
        'schedule_active_buckets': len(sched_rows),
        'distinct_github_repos': distinct_repos,
    }, ensure_ascii=False, indent=2), flush=True)
    with open(r'K:\SXPL4D\runs\etl_main_done.json', 'w', encoding='utf-8') as f:
        json.dump({'ok': True, 'summary': summary_stats}, f, ensure_ascii=False)

if __name__ == '__main__':
    main()
