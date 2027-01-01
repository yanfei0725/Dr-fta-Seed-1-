# -*- coding: utf-8 -*-
"""Incremental ETL patch: fix starcoder bands IndexError + full-length Gutenberg book chunking.
Appends ONLY new shards into existing canonical buckets_train / buckets_val (never wipes existing tokens),
then regenerates schedule TSVs, data_mix_manifest.json, github_repos_used.json, all_books_catalog_clean.csv and DATA_SOURCES.md.
"""
import os, sys, time, json, math, hashlib, random, glob, csv, shutil
import multiprocessing as mp
from collections import Counter

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
import fast_etl as fe
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from array import array
from prepare_sxpl_main import ipfp_capacity_bounded

OUT_ROOT = r'K:\SXPL4D\data'
MAN_DIR = os.path.join(OUT_ROOT, 'manifests')
RAW = os.path.join(OUT_ROOT, 'raw')
N_WORKERS = 6

# Per-worker TRAIN token quotas for the cells we are topping up (all other cells quota=0)
CELL_QUOTA_PER_W = {
    (0, 3): int(10e6),   # zh/code -> 60M cap
    (1, 3): int(40e6),   # en/code -> 240M cap
    (2, 3): int(3e6),    # other/code -> 18M cap (only real non-zh/non-en code)
    (0, 1): int(12e6),   # zh/books -> 72M cap (418 books supply ~45M tokens -> effectively all)
    (1, 1): int(24e6),   # en/books -> 144M cap
    (2, 1): int(4e6),    # other/books -> 24M cap
}
TASK_CELLS_MAP = {
    'starcoder_patch': [(0, 3), (1, 3), (2, 3)],
    'books_full_patch': [(0, 1), (1, 1), (2, 1)],
}

def cells_saturated(w_tr, cells):
    for (l, c) in cells:
        cap = CELL_QUOTA_PER_W.get((l, c), 0)
        if w_tr.used_tokens[l][c] < cap * 0.985:
            return False
    return True

def chunk_book_full(text, r, max_chars=1400000, max_segs=900):
    text = text[:max_chars]
    sents = fe._RE_SENT_SPLIT.split(text)
    bands = [(210, 420), (470, 1080), (1150, 2300)]
    cur, clen, bi = [], 0, r.randrange(3)
    used = 0
    for s in sents:
        if not s:
            continue
        lo, hi = bands[bi % 3]
        cur.append(s); clen += len(s)
        if clen >= hi or (clen >= lo and r.random() < 0.30) or clen > hi * 1.35:
            seg = ''.join(cur).strip()
            if len(seg) >= 80:
                sg = 0 if len(seg) < 450 else (1 if len(seg) < 1150 else 2)
                yield seg, sg
            cur, clen = [], 0
            bi = (bi + 1) % 3
            used += 1
            if used >= max_segs:
                break
    if cur and clen >= 80 and used < max_segs:
        seg = ''.join(cur).strip()
        sg = 0 if len(seg) < 450 else (1 if len(seg) < 1150 else 2)
        yield seg, sg

def norm_repo_name(obj):
    repo = (obj.get('max_stars_repo_name') or '').strip()
    pth = (str(obj.get('max_stars_repo_path') or '')).replace('\\', '/')
    if '/' in repo and repo.count('/') == 1 and not repo.startswith('/'):
        return repo
    parts = [p for p in pth.split('/') if p and p != '.']
    if len(parts) >= 2 and not parts[0].endswith('.py'):
        # e.g. owner/repo/... or owner/repo
        return parts[0] + '/' + parts[1]
    return repo

def run_patch_task(task, w_tr, w_val, counters):
    r = w_tr.rng
    kind = task['kind']
    if kind == 'starcoder_patch':
        path, rg_start, rg_end = task['path'], task['rg_start'], task['rg_end']
        pf = pq.ParquetFile(path)
        cols = ['max_stars_repo_name', 'max_stars_repo_path', 'id', 'content']
        bands = [(260, 520, 0), (540, 1150, 1), (1200, 2400, 2)]
        cells = TASK_CELLS_MAP[kind]
        for batch in pf.iter_batches(batch_size=256, row_groups=list(range(rg_start, rg_end)), columns=cols):
            if cells_saturated(w_tr, cells):
                break
            for obj in batch.to_pylist():
                if cells_saturated(w_tr, cells):
                    break
                c_raw = obj.get('content') or ''
                if len(c_raw) < 160 or fe._RE_B64.search(c_raw):
                    counters['reject_code_len_b64'] += 1
                    continue
                lines = c_raw.split('\n')
                if lines and sum(len(x) for x in lines) / max(1, len(lines)) > 165:
                    counters['reject_code_minified'] += 1
                    continue
                repo = norm_repo_name(obj)
                doc_key = str(obj.get('max_stars_repo_path') or '') + '|' + str(obj.get('id') or '')
                is_v = (fe.h_pct(doc_key, 50) == 0)
                w = w_val if is_v else w_tr
                # Respect val max size sanity too: cap val code additions implicitly by source hash
                cur, ln = [], 0
                bi = r.randrange(3)
                segs = []
                for lline in lines:
                    cur.append(lline); ln += len(lline) + 1
                    lo, hi, sg_band = bands[bi % 3]
                    if ln >= hi or (ln >= lo and r.random() < 0.2) or ln > hi * 1.35:
                        segs.append(('\n'.join(cur), sg_band)); cur, ln = [], 0; bi = (bi + 1) % 3
                        if len(segs) >= 5:
                            break
                if cur and ln >= 180 and len(segs) < 6:
                    st = '\n'.join(cur)
                    sg_last = 0 if len(st) < 450 else (1 if len(st) < 1150 else 2)
                    segs.append((st, sg_last))
                for st, sg in segs:
                    st_c = fe.clean_text(st)
                    if len(st_c) < 160:
                        continue
                    cjk = len(fe._RE_CJK.findall(st_c[:2000]))
                    ml2 = 'zh' if cjk >= 50 else (fe.detect_lang_fast(st_c) or 'en')
                    if w.add_doc(st_c, 'code', sigma_fixed=sg, force_l=ml2):
                        counters[f'accept_code_{ml2}'] += 1
                        if repo:
                            w.repo_counts[repo] += 1
                        if not is_v and ml2 == 'other':
                            counters['accept_other_code_real'] += 1
        return

    if kind == 'books_full_patch':
        for b in task['books']:
            if cells_saturated(w_tr, TASK_CELLS_MAP[kind]):
                break
            path, gid = b['path'], b['gid']
            is_zh = b['is_zh_cat']
            is_v = (gid % 25 == 0)
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    txt = f.read(2000000)
            except Exception:
                continue
            i_s = txt.find('*** START OF THE PROJECT GUTENBERG')
            if i_s >= 0:
                nl = txt.find('\n', i_s)
                txt = txt[nl + 1:] if nl > 0 else txt[i_s:]
            i_e = txt.find('*** END OF THE PROJECT GUTENBERG')
            if i_e > 5000:
                txt = txt[:i_e]
            segs = list(chunk_book_full(txt, r, max_chars=1400000, max_segs=900))
            r.shuffle(segs)
            w = w_val if is_v else w_tr
            added_here = 0
            for seg, sg in segs:
                fl = 'zh' if is_zh else None
                # For non-zh books, skip emitting if its target cell quota is already full on this writer
                if not is_v:
                    probe_ml = fl or fe.detect_lang_fast(seg)
                    if probe_ml in fe.LANGS:
                        li = fe.LANGS.index(probe_ml)
                        cap = CELL_QUOTA_PER_W.get((li, 1), 0)
                        if w_tr.used_tokens[li][1] >= cap:
                            continue
                n = w.add_doc(seg, 'books', sigma_fixed=sg, force_l=fl)
                if n:
                    added_here += 1
            if added_here > 0:
                w.books_used_gids.add(gid)
        return

def patch_worker_entry(wid, tasks, root_tr, root_val, res_out):
    fe.G_TOK = Tokenizer.from_file(fe.TOK_JSON)
    q_w = [[CELL_QUOTA_PER_W.get((l, c), 0) for c in range(7)] for l in range(3)]
    w_tr = fe.FastWriter(root_tr, wid, q_w, False)
    w_val = fe.FastWriter(root_val, wid, q_w, True)
    counters = Counter()
    t0 = time.time()
    logf = open(rf'K:\SXPL4D\runs\patch_etl_w{wid}.log', 'w', encoding='utf-8')
    for ti, task in enumerate(tasks):
        try:
            run_patch_task(task, w_tr, w_val, counters)
        except Exception:
            import traceback
            logf.write(f"PATCH TASK ERROR {task.get('kind')}: {traceback.format_exc()}\n"); logf.flush()
        w_tr._flush_all_pend(); w_val._flush_all_pend()
        if ti % 4 == 0 or ti == len(tasks) - 1:
            ut = sum(w_tr.used_tokens[l][c] for (l, c) in CELL_QUOTA_PER_W)
            logf.write(f"[{time.strftime('%H:%M:%S')}] wid={wid} task {ti+1}/{len(tasks)} kind={task['kind']} added_train_tok_M={ut/1e6:.1f} elapsed={time.time()-t0:.0f}s\n")
            logf.flush()
    meta_tr = w_tr.close()
    meta_val = w_val.close()
    logf.write(f"[{time.strftime('%H:%M:%S')}] DONE wid={wid} elapsed={time.time()-t0:.0f}s repos={len(w_tr.repo_counts+w_val.repo_counts)} dup_skipped={w_tr.dedup.ndup}\n")
    logf.close()
    with open(res_out, 'w', encoding='utf-8') as f:
        json.dump({
            'meta_tr': meta_tr, 'meta_val': meta_val, 'counters': dict(counters),
            'used_tokens_tr': w_tr.used_tokens,
            'books_used_gids': sorted(w_tr.books_used_gids | w_val.books_used_gids),
            'repos': dict(w_tr.repo_counts + w_val.repo_counts),
        }, f, ensure_ascii=False)

def load_clean_books_catalog():
    all_books = []
    for f in sorted(glob.glob(os.path.join(MAN_DIR, 'gutenberg_catalog_wave*.json'))):
        try:
            j = json.load(open(f, encoding='utf-8'))
            if isinstance(j, dict): j = j.get('books', []) or j.get('items', [])
            all_books.extend(j)
        except Exception:
            pass
    zh_man = os.path.join(MAN_DIR, 'gutenberg_zh_catalog.json')
    if os.path.exists(zh_man):
        all_books.extend(json.load(open(zh_man, encoding='utf-8')))
    seen_gid, clean_books = set(), []
    for b in all_books:
        gid, p = b.get('gid'), b.get('path')
        if not gid or gid in seen_gid or not p or not os.path.exists(p):
            continue
        if b.get('include_in_training') is False:
            continue
        seen_gid.add(gid)
        is_zh_cat = ('gutenberg_zh' in p) or (b.get('author_cn') is not None)
        clean_books.append({'gid': gid, 'path': p, 'lang': b.get('lang'),
                            'title': b.get('title_zh') or b.get('title') or '', 'title_zh': b.get('title_zh') or '',
                            'is_zh_cat': bool(is_zh_cat),
                            'author': b.get('author_cn') or b.get('author') or '',
                            'genre': b.get('genre_cn') or b.get('genre') or '',
                            'bytes': b.get('bytes') or os.path.getsize(p), 'include_in_training': True})
    return clean_books

def append_shards_to_canonical(shard_root, canon_root, n_workers, is_val):
    meta_canon = {}
    for l in range(3):
        for c in range(7):
            for sg in (0, 1, 2):
                d = os.path.join(canon_root, f'L{l}_C{c}_S{sg}')
                mpth = os.path.join(d, 'meta.json')
                if os.path.exists(mpth):
                    m = json.load(open(mpth, encoding='utf-8'))
                else:
                    m = {'n_tokens': 0, 'n_docs': 0, 'n_pairs': 0, 'lang': fe.LANGS[l], 'lang_idx': l,
                         'content': fe.CONTENTS[c], 'content_idx': c, 'sigma': sg, 'is_validation': bool(is_val), 'path': d}
                    os.makedirs(d, exist_ok=True)
                m['path'] = d
                for w in range(n_workers):
                    sd = os.path.join(shard_root, f'shard_{w}', f'L{l}_C{c}_S{sg}')
                    smp = os.path.join(sd, 'meta.json')
                    if not os.path.exists(smp):
                        continue
                    sm = json.load(open(smp, encoding='utf-8'))
                    if sm.get('n_tokens', 0) <= 0:
                        continue
                    old_nt = m['n_tokens']
                    # append tokens and ast
                    with open(os.path.join(d, 'tokens.u16'), 'ab') as ft, open(os.path.join(sd, 'tokens.u16'), 'rb') as sft:
                        shutil.copyfileobj(sft, ft, length=1024*1024)
                    with open(os.path.join(d, 'ast.u8'), 'ab') as fa, open(os.path.join(sd, 'ast.u8'), 'rb') as sfa:
                        shutil.copyfileobj(sfa, fa, length=1024*1024)
                    # offsets (pairs of start,end shifted by old_nt)
                    off_p = os.path.join(sd, 'offsets.u32')
                    if os.path.exists(off_p):
                        off_arr = array('I')
                        with open(off_p, 'rb') as sfo:
                            raw_b = sfo.read()
                            off_arr.frombytes(raw_b)
                        if off_arr:
                            off_arr = array('I', [x + old_nt for x in off_arr])
                            with open(os.path.join(d, 'offsets.u32'), 'ab') as fo:
                                off_arr.tofile(fo)
                    # cons
                    cons_p = os.path.join(sd, 'cons.u16')
                    if os.path.exists(cons_p):
                        with open(os.path.join(d, 'cons.u16'), 'ab') as fc, open(cons_p, 'rb') as sfc:
                            shutil.copyfileobj(sfc, fc, length=1024*1024)
                    m['n_tokens'] += sm['n_tokens']
                    m['n_docs'] += sm.get('n_docs', 0)
                    m['n_pairs'] += sm.get('n_pairs', 0)
                with open(mpth, 'w', encoding='utf-8') as f:
                    json.dump(m, f, ensure_ascii=False, indent=1)
                meta_canon[f'L{l}_C{c}_S{sg}'] = m
    return meta_canon

def main():
    t0 = time.time()
    clean_books = load_clean_books_catalog()
    zh_books = [b for b in clean_books if b['is_zh_cat']]
    other_books = [b for b in clean_books if not b['is_zh_cat']]
    r_shuf = random.Random(20270101 + 77)
    r_shuf.shuffle(zh_books); r_shuf.shuffle(other_books)

    sc_dir = os.path.join(RAW, 'code', 'modelscope', 'AI-ModelScope__starcoderdata')
    sc_tasks = fe.make_parquet_tasks(sorted(glob.glob(os.path.join(sc_dir, '*.parquet'))), 'starcoder_patch', [], target_mb_per_task=110)
    zh_groups = [zh_books[i:i + 5] for i in range(0, len(zh_books), 5)]
    fo_groups = [other_books[i:i + 12] for i in range(0, min(len(other_books), 2400), 12)]
    b_tasks = ([{'kind': 'books_full_patch', 'books': g} for g in zh_groups] +
               [{'kind': 'books_full_patch', 'books': g} for g in fo_groups])
    r_shuf.shuffle(sc_tasks); r_shuf.shuffle(zh_groups); r_shuf.shuffle(fo_groups)

    # Interleave code and books so both progress in parallel on every worker
    zh_btasks = [{'kind': 'books_full_patch', 'books': g} for g in zh_groups]
    fo_btasks = [{'kind': 'books_full_patch', 'books': g} for g in fo_groups]
    worker_tasks = [[] for _ in range(N_WORKERS)]
    for i, t in enumerate(sc_tasks):
        worker_tasks[i % N_WORKERS].append(t)
    for i, t in enumerate(zh_btasks):
        worker_tasks[i % N_WORKERS].append(t)
        # insert zh book near front half: rebuild interleaved queue below
    # Build interleaved order per worker: alternate starcoder / zh_book / fo_book where available
    st_pool = sc_tasks[:]; z_pool = zh_btasks[:]; f_pool = fo_btasks[:]
    for lst in (st_pool, z_pool, f_pool):
        r_shuf.shuffle(lst)
    worker_tasks = [[] for _ in range(N_WORKERS)]
    pools = [st_pool, z_pool, f_pool]
    idx_turn = 0
    while any(pools):
        pool = pools[idx_turn % 3]
        if pool:
            t = pool.pop()
            # pick least-loaded worker
            wid = min(range(N_WORKERS), key=lambda w: len(worker_tasks[w]))
            worker_tasks[wid].append(t)
        idx_turn += 1
    print(f'[patch_plan] workers={N_WORKERS} st={len(sc_tasks)} zh_bg={len(zh_groups)} fo_bg={len(fo_groups)} per_w={[len(w) for w in worker_tasks]}', flush=True)

    root_tr_sh = os.path.join(OUT_ROOT, 'patch_train_shards')
    root_val_sh = os.path.join(OUT_ROOT, 'patch_val_shards')
    for d in (root_tr_sh, root_val_sh):
        if os.path.exists(d): shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    ctx = mp.get_context('spawn')
    procs = []
    for wid in range(N_WORKERS):
        cout = rf'K:\SXPL4D\runs\patch_etl_res_{wid}.json'
        if os.path.exists(cout):
            try: os.remove(cout)
            except Exception: pass
        p = ctx.Process(target=patch_worker_entry, args=(wid, worker_tasks[wid], root_tr_sh, root_val_sh, cout))
        p.start()
        procs.append(p)
    while any(p.is_alive() for p in procs):
        time.sleep(20)
        done = sum(1 for w in range(N_WORKERS) if os.path.exists(rf'K:\SXPL4D\runs\patch_etl_res_{w}.json'))
        print(f'[{time.strftime("%H:%M:%S")}] patch ETL running: workers done={done}/{N_WORKERS} elapsed={time.time()-t0:.0f}s', flush=True)
    for p in procs:
        assert p.exitcode == 0, f'patch worker failed exitcode={p.exitcode}'

    btr = os.path.join(OUT_ROOT, 'buckets_train')
    bva = os.path.join(OUT_ROOT, 'buckets_val')
    meta_tr = append_shards_to_canonical(root_tr_sh, btr, N_WORKERS, False)
    meta_val = append_shards_to_canonical(root_val_sh, bva, N_WORKERS, True)

    # Merge counters / repos / books from original ETL + patch ETL
    repos_counter = Counter()
    used_gids = set()
    patch_repos_new = 0
    old_repos = set()
    for w in range(8):
        p = rf'K:\SXPL4D\runs\fast_etl_res_{w}.json'
        if os.path.exists(p):
            j = json.load(open(p, encoding='utf-8'))
            repos_counter.update(j.get('repos', {}))
            used_gids.update(j.get('books_used_gids', []))
            old_repos.update(j.get('repos', {}).keys())
    for w in range(N_WORKERS):
        p = rf'K:\SXPL4D\runs\patch_etl_res_{w}.json'
        if os.path.exists(p):
            j = json.load(open(p, encoding='utf-8'))
            repos_counter.update(j.get('repos', {}))
            used_gids.update(j.get('books_used_gids', []))
    new_repos_set = set(repos_counter.keys()) - old_repos

    S = [[sum(meta_tr.get(f'L{l}_C{c}_S{sg}', {}).get('n_tokens', 0) for sg in (0, 1, 2)) for c in range(7)] for l in range(3)]
    ROW_T, COL_T = fe.ROW_TARGET, fe.COL_TARGET
    M_exact, exact_info = fe.ipfp_exact(ROW_T, COL_T)

    # Capacity bounds referenced to 20亿 (2B) target mix budget, max 6 epochs per unique token, starved cells (<3M tokens) disabled
    T_ref_2B = 2.0e9
    max_ep = 6.0
    U = [[min(1.0, (S[l][c] * max_ep) / T_ref_2B) for c in range(7)] for l in range(3)]
    for l in range(3):
        for c in range(7):
            if S[l][c] < 3_000_000:
                U[l][c] = 0.0
    M_cap, frozen = ipfp_capacity_bounded(ROW_T, COL_T, U)
    msum = sum(sum(r) for r in M_cap)
    M_cap_norm = [[x / msum for x in r] for r in M_cap]
    r_m = [sum(M_cap_norm[i]) for i in range(3)]
    c_m = [sum(M_cap_norm[i][j] for i in range(3)) for j in range(7)]

    tsv_path, sched_rows = fe.write_schedules(meta_tr, OUT_ROOT, M_cap_norm)
    with open(os.path.join(OUT_ROOT, 'schedule_train.json'), 'w', encoding='utf-8') as f:
        json.dump({'buckets': [{'l': r[0], 'c': r[1], 'sigma': r[2], 'dir': r[3], 'p': r[4], 'n_tokens': r[5], 'n_docs': r[6], 'n_pairs': r[7]} for r in sched_rows]}, f, ensure_ascii=False, indent=1)

    # Load authoritative val meta from disk and write schedule_val.tsv using fe helper (fe.write_schedules already wrote schedule_val.tsv from canonical buckets_val)
    distinct_repos = len(repos_counter)
    repos_sorted = sorted(repos_counter.items(), key=lambda x: -x[1])
    with open(os.path.join(MAN_DIR, 'github_repos_used.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'distinct_repos_in_sampled_code': distinct_repos,
            'note_on_repo_field': 'starcoderdata 字段 max_stars_repo_name / max_stars_repo_path 解析得到的 GitHub 仓库（上游 BigCode The Stack / starcoderdata，魔搭镜像 AI-ModelScope/starcoderdata）',
            'top_repos_by_segments': repos_sorted[:5000],
        }, f, ensure_ascii=False, indent=1)

    csv_path = os.path.join(MAN_DIR, 'all_books_catalog_clean.csv')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['gid', '书名_title', '作者_author', '体裁类型_genre', '目录语种', '字节数', '是否入训练分桶', '文件路径'])
        for b in clean_books:
            w.writerow([b['gid'], b['title'], b['author'], b['genre'], b.get('lang') or ('zh' if b['is_zh_cat'] else '自动识别'), b['bytes'],
                        '是' if b['gid'] in used_gids else '配额已满未采入(候选书目)', b['path']])

    old_manifest_p = os.path.join(MAN_DIR, 'data_mix_manifest.json')
    old_m = json.load(open(old_manifest_p, encoding='utf-8')) if os.path.exists(old_manifest_p) else {}
    summary_stats = dict(old_m)
    summary_stats.update({
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'patch_etl_elapsed_sec': round(time.time() - t0, 1),
        'measured_train_tokens_by_cell': {fe.LANGS[l]: {fe.CONTENTS[c]: S[l][c] for c in range(7)} for l in range(3)},
        'train_total_tokens_packed': sum(S[l][c] for l in range(3) for c in range(7)),
        'val_total_tokens_packed': sum(m['n_tokens'] for m in meta_val.values()),
        'ipfp_exact_3x7': M_exact,
        'ipfp_exact_errors': exact_info,
        'capacity_schedule_3x7': M_cap_norm,
        'realized_lang_marginals': dict(zip(fe.LANGS, r_m)),
        'realized_content_marginals': dict(zip(fe.CONTENTS, c_m)),
        'implied_epochs_at_target_2B': {
            fe.LANGS[l]: {fe.CONTENTS[c]: round(T_ref_2B * M_cap_norm[l][c] / max(S[l][c], 1), 3) for c in range(7)} for l in range(3)
        },
        'implied_epochs_at_p2_100M': {
            fe.LANGS[l]: {fe.CONTENTS[c]: round(1e8 * M_cap_norm[l][c] / max(S[l][c], 1), 4) for c in range(7)} for l in range(3)
        },
        'cap_reference': {'target_mix_reference_tokens_2B': T_ref_2B, 'max_epochs_per_doc_at_2B': max_ep,
                          'disabled_cells_under_unique_tokens': 3_000_000,
                          'p2_actual_training_budget_note': 'P2 实际先训 50M-100M token 验证，隐含 epoch 见 implied_epochs_at_p2_100M（极低）；2B 是目标混合配比规模而非已训 token 数。'},
        'schedule_active_buckets': len(sched_rows),
        'validation_non_empty_buckets': sum(1 for v in meta_val.values() if v['n_tokens'] > 0),
        'github_distinct_repos_sampled': distinct_repos,
        'github_new_repos_added_by_patch': len(new_repos_set),
        'books_marked_used_in_etl': len(used_gids),
    })
    with open(old_manifest_p, 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2)
    fe.write_sources_md(clean_books, used_gids, repos_sorted, summary_stats)
    # Append a short patch section to DATA_SOURCES.md
    with open(r'K:\SXPL4D\reports\DATA_SOURCES.md', 'a', encoding='utf-8') as f:
        f.write(f"\n\n## 补丁增量 ETL 说明（自动追加）\n")
        f.write(f"- 修复 `fast_etl.py` 第 613 行 `bands` 二元组误取下标 `[2]` 导致的 51 个代码 parquet 任务全部越界中止（每文件最多切 5 段即触发），恢复 `starcoderdata` 全部 26 个 Parquet（8.59GB）正常读取；本轮新增 GitHub 仓库数 {len(new_repos_set):,}，累计出现仓库数 {distinct_repos:,}。\n")
        f.write(f"- 修复 `chunk_doc` 内写死 `used>20`（每本书只切前 20 段、约前 1.3 万字就丢弃后 90%）的限制：补丁对全部 418 本中文书及外文古腾堡书做全本多尺度切分并洗牌后按 σ 入桶。\n")
        f.write(f"- 追加后训练打包总 token = **{summary_stats['train_total_tokens_packed']:,}**（原 916,403,496），验证 token = **{summary_stats['val_total_tokens_packed']:,}**；增量补丁耗时 {summary_stats['patch_etl_elapsed_sec']}s。\n")
        f.write(f"- 排程采用容量受限 IPFP（2B 参考预算、单格 ≤6 epoch、独 token <3M 的格权重直接置 0 禁用，绝不让小桶重复几千遍），实际语言边际 = `{r_m}`（目标 0.55/0.40/0.05），实际内容边际 = `{[round(x,4) for x in c_m]}`（目标 0.30/0.20/0.15/0.10/0.10/0.10/0.05）。\n")
    with open(r'K:\SXPL4D\runs\patch_etl_done.json', 'w', encoding='utf-8') as f:
        json.dump({'ok': True, 'summary': summary_stats}, f, ensure_ascii=False)
    print('[PATCH_ETL_DONE]', json.dumps({
        'train_total_tokens_packed': summary_stats['train_total_tokens_packed'],
        'val_total_tokens_packed': summary_stats['val_total_tokens_packed'],
        'realized_lang_marginals': r_m, 'realized_content_marginals': [round(x,4) for x in c_m],
        'github_distinct_repos_sampled': distinct_repos, 'new_repos_added': len(new_repos_set),
        'measured_train_tokens_by_cell': summary_stats['measured_train_tokens_by_cell'],
        'implied_epochs_at_target_2B': summary_stats['implied_epochs_at_target_2B'],
    }, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
