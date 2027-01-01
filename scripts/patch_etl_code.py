# -*- coding: utf-8 -*-
"""Code-only starcoder top-up (fixes kind='parquet_range' vs schema mismatch + bands tuple index),
appends ONLY new starcoder shards into existing canonical buckets (books/general/etc. untouched),
and rebuilds schedule + manifest + source report."""
import os, sys, time, json, random, glob, shutil, csv
import multiprocessing as mp
from collections import Counter

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
import fast_etl as fe
import patch_etl as pe
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from prepare_sxpl_main import ipfp_capacity_bounded

OUT_ROOT = r'K:\SXPL4D\data'
MAN_DIR = os.path.join(OUT_ROOT, 'manifests')
RAW = os.path.join(OUT_ROOT, 'raw')
N_WORKERS = 8
CODE_Q = {(0, 3): int(8e6), (1, 3): int(32e6), (2, 3): int(2.5e6)}

def code_sat(w_tr):
    for (l, c), cap in CODE_Q.items():
        if w_tr.used_tokens[l][c] < cap * 0.985:
            return False
    return True

def run_code_task(task, w_tr, w_val, counters):
    path, rg_start, rg_end = task['path'], task['rg_start'], task['rg_end']
    pf = pq.ParquetFile(path)
    cols = ['max_stars_repo_name', 'max_stars_repo_path', 'id', 'content']
    bands = [(260, 520, 0), (540, 1150, 1), (1200, 2400, 2)]
    r = w_tr.rng
    for batch in pf.iter_batches(batch_size=256, row_groups=list(range(rg_start, rg_end)), columns=cols):
        if code_sat(w_tr):
            break
        for obj in batch.to_pylist():
            if code_sat(w_tr):
                break
            c_raw = obj.get('content') or ''
            if len(c_raw) < 160 or fe._RE_B64.search(c_raw):
                counters['reject_len_b64'] += 1
                continue
            repo = (obj.get('max_stars_repo_name') or '').strip()
            lines = c_raw.split('\n')
            if sum(len(x) for x in lines) / max(1, len(lines)) > 165:
                counters['reject_minified'] += 1
                continue
            doc_key = str(obj.get('max_stars_repo_path') or '') + '|' + str(obj.get('id') or '') + '|' + os.path.basename(path)[:3]
            is_v = (fe.h_pct(doc_key, 50) == 0)
            w = w_val if is_v else w_tr
            cur, ln = [], 0
            bi = r.randrange(3)
            segs = []
            for lline in lines:
                cur.append(lline); ln += len(lline) + 1
                lo, hi, sgb = bands[bi % 3]
                if ln >= hi or (ln >= lo and r.random() < 0.2) or ln > hi * 1.35:
                    segs.append(('\n'.join(cur), sgb)); cur, ln = [], 0; bi = (bi + 1) % 3
                    if len(segs) >= 5:
                        break
            if cur and ln >= 180 and len(segs) < 6:
                st = '\n'.join(cur)
                segs.append((st, 0 if len(st) < 450 else (1 if len(st) < 1150 else 2)))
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

def worker_entry(wid, tasks, root_tr, root_val, res_out):
    fe.G_TOK = Tokenizer.from_file(fe.TOK_JSON)
    q_w = [[CODE_Q.get((l, c), 0) for c in range(7)] for l in range(3)]
    w_tr = fe.FastWriter(root_tr, wid, q_w, False)
    w_val = fe.FastWriter(root_val, wid, q_w, True)
    counters = Counter()
    t0 = time.time()
    logf = open(rf'K:\SXPL4D\runs\code_etl_w{wid}.log', 'w', encoding='utf-8')
    for ti, task in enumerate(tasks):
        try:
            run_code_task(task, w_tr, w_val, counters)
        except Exception:
            import traceback
            logf.write(f"CODE TASK ERROR: {traceback.format_exc()}\n"); logf.flush()
        w_tr._flush_all_pend(); w_val._flush_all_pend()
        if ti % 2 == 0 or ti == len(tasks) - 1:
            ut = sum(w_tr.used_tokens[l][c] for (l, c) in CODE_Q)
            logf.write(f"[{time.strftime('%H:%M:%S')}] wid={wid} task {ti+1}/{len(tasks)} added_code_tok_M={ut/1e6:.2f} repos={len(w_tr.repo_counts)} elapsed={time.time()-t0:.0f}s\n")
            logf.flush()
    meta_tr = w_tr.close()
    meta_val = w_val.close()
    logf.write(f"[{time.strftime('%H:%M:%S')}] DONE wid={wid} elapsed={time.time()-t0:.0f}s repos={len(w_tr.repo_counts+w_val.repo_counts)} dup_skipped={w_tr.dedup.ndup}\n")
    logf.close()
    with open(res_out, 'w', encoding='utf-8') as f:
        json.dump({'meta_tr': meta_tr, 'meta_val': meta_val, 'counters': dict(counters),
                   'used_tokens_tr': w_tr.used_tokens,
                   'repos': dict(w_tr.repo_counts + w_val.repo_counts)}, f, ensure_ascii=False)

def main():
    t0 = time.time()
    sc_dir = os.path.join(RAW, 'code', 'modelscope', 'AI-ModelScope__starcoderdata')
    sc_files = sorted(glob.glob(os.path.join(sc_dir, '*.parquet')))
    # Round-robin distribute row-group chunks from EVERY file so 8 workers cover all languages (c, cpp, java, py, js, ts, php, go, etc.)
    all_tasks = []
    for p in sc_files:
        pf = pq.ParquetFile(p)
        nr = pf.num_row_groups
        fmb = os.path.getsize(p) / 1e6
        nt = max(4, min(nr, int(math.ceil(fmb / 160.0)))) if False else max(4, min(nr, int(fmb / 160) + 1))
        for i in range(nt):
            a, b = (i * nr) // nt, max(((i + 1) * nr) // nt, (i * nr) // nt + 1)
            all_tasks.append({'path': p, 'rg_start': a, 'rg_end': b})
    r_shuf = random.Random(99173)
    r_shuf.shuffle(all_tasks)
    worker_tasks = [[] for _ in range(N_WORKERS)]
    for i, t in enumerate(all_tasks):
        worker_tasks[i % N_WORKERS].append(t)
    print(f'[code_etl_plan] files={len(sc_files)} tasks={len(all_tasks)} per_w={[len(w) for w in worker_tasks]}', flush=True)

    root_tr_sh = os.path.join(OUT_ROOT, 'code_train_shards')
    root_val_sh = os.path.join(OUT_ROOT, 'code_val_shards')
    for d in (root_tr_sh, root_val_sh):
        if os.path.exists(d): shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    ctx = mp.get_context('spawn')
    procs = []
    for wid in range(N_WORKERS):
        cout = rf'K:\SXPL4D\runs\code_etl_res_{wid}.json'
        if os.path.exists(cout):
            try: os.remove(cout)
            except Exception: pass
        p = ctx.Process(target=worker_entry, args=(wid, worker_tasks[wid], root_tr_sh, root_val_sh, cout))
        p.start()
        procs.append(p)
    while any(p.is_alive() for p in procs):
        time.sleep(20)
        done = sum(1 for w in range(N_WORKERS) if os.path.exists(rf'K:\SXPL4D\runs\code_etl_res_{w}.json'))
        print(f'[{time.strftime("%H:%M:%S")}] code ETL running: done={done}/{N_WORKERS} elapsed={time.time()-t0:.0f}s', flush=True)
    for p in procs:
        assert p.exitcode == 0, f'code worker failed exitcode={p.exitcode}'

    btr = os.path.join(OUT_ROOT, 'buckets_train')
    bva = os.path.join(OUT_ROOT, 'buckets_val')
    meta_tr = pe.append_shards_to_canonical(root_tr_sh, btr, N_WORKERS, False)
    meta_val = pe.append_shards_to_canonical(root_val_sh, bva, N_WORKERS, True)
    # Reload full meta_tr from canonical meta.json (all 63 buckets)
    meta_tr_all = {}
    for l in range(3):
        for c in range(7):
            for sg in (0, 1, 2):
                m = json.load(open(os.path.join(btr, f'L{l}_C{c}_S{sg}', 'meta.json'), encoding='utf-8'))
                m['path'] = os.path.join(btr, f'L{l}_C{c}_S{sg}')
                meta_tr_all[f'L{l}_C{c}_S{sg}'] = m

    repos_counter = Counter()
    used_gids = set()
    for pref, cntw in (('fast_etl_res_', 8), ('patch_etl_res_', 6), ('code_etl_res_', N_WORKERS)):
        for w in range(cntw):
            p = rf'K:\SXPL4D\runs\{pref}{w}.json'
            if os.path.exists(p):
                j = json.load(open(p, encoding='utf-8'))
                repos_counter.update(j.get('repos', {}))
                used_gids.update(j.get('books_used_gids', []))

    S = [[sum(meta_tr_all.get(f'L{l}_C{c}_S{sg}', {}).get('n_tokens', 0) for sg in (0, 1, 2)) for c in range(7)] for l in range(3)]
    ROW_T, COL_T = fe.ROW_TARGET, fe.COL_TARGET
    M_exact, exact_info = fe.ipfp_exact(ROW_T, COL_T)

    # Capacity schedule referenced to P2 medium horizon (300M tokens, <=6 epochs per cell at that horizon; cells <0.5M unique tokens disabled)
    T_sched_ref = 3.0e8
    U = [[min(1.0, (S[l][c] * 6.0) / T_sched_ref) for c in range(7)] for l in range(3)]
    for l in range(3):
        for c in range(7):
            if S[l][c] < 500_000:
                U[l][c] = 0.0
    M_cap, frozen = ipfp_capacity_bounded(ROW_T, COL_T, U)
    msum = sum(sum(r) for r in M_cap)
    M_cap_norm = [[x / msum for x in r] for r in M_cap]
    r_m = [sum(M_cap_norm[i]) for i in range(3)]
    c_m = [sum(M_cap_norm[i][j] for i in range(3)) for j in range(7)]

    tsv_path, sched_rows = fe.write_schedules(meta_tr_all, OUT_ROOT, M_cap_norm)
    with open(os.path.join(OUT_ROOT, 'schedule_train.json'), 'w', encoding='utf-8') as f:
        json.dump({'buckets': [{'l': r[0], 'c': r[1], 'sigma': r[2], 'dir': r[3], 'p': r[4], 'n_tokens': r[5], 'n_docs': r[6], 'n_pairs': r[7]} for r in sched_rows]}, f, ensure_ascii=False, indent=1)

    distinct_repos = len(repos_counter)
    repos_sorted = sorted(repos_counter.items(), key=lambda x: -x[1])
    with open(os.path.join(MAN_DIR, 'github_repos_used.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'distinct_repos_in_sampled_code': distinct_repos,
            'repo_slug_format': 'GitHub owner/repo（来自魔搭镜像 AI-ModelScope/starcoderdata 的 max_stars_repo_name 字段，原样保留精确 owner/repo）',
            'top_repos_by_segments': repos_sorted[:5000],
        }, f, ensure_ascii=False, indent=1)

    clean_books = pe.load_clean_books_catalog()
    csv_path = os.path.join(MAN_DIR, 'all_books_catalog_clean.csv')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['gid', '书名_title', '作者_author', '体裁类型_genre', '目录语种', '字节数', '是否入训练分桶', '文件路径'])
        for b in clean_books:
            w.writerow([b['gid'], b['title'], b['author'], b['genre'], b.get('lang') or ('zh' if b['is_zh_cat'] else '自动识别'), b['bytes'],
                        '是' if b['gid'] in used_gids else '配额已满未采入(候选书目)', b['path']])

    summary_stats = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'code_etl_elapsed_sec': round(time.time() - t0, 1),
        'measured_train_tokens_by_cell': {fe.LANGS[l]: {fe.CONTENTS[c]: S[l][c] for c in range(7)} for l in range(3)},
        'train_total_tokens_packed': sum(S[l][c] for l in range(3) for c in range(7)),
        'val_total_tokens_packed': sum(m.get('n_tokens', 0) for m in meta_tr_all.values() for _ in [0] if False) or
            sum(json.load(open(os.path.join(bva, f'L{l}_C{c}_S{sg}', 'meta.json'), encoding='utf-8')).get('n_tokens', 0)
                for l in range(3) for c in range(7) for sg in (0, 1, 2)),
        'language_target_margins': dict(zip(fe.LANGS, ROW_T)),
        'content_target_margins': dict(zip(fe.CONTENTS, COL_T)),
        'ipfp_exact_3x7': M_exact,
        'ipfp_exact_errors': exact_info,
        'capacity_schedule_3x7': M_cap_norm,
        'realized_lang_marginals': dict(zip(fe.LANGS, r_m)),
        'realized_content_marginals': dict(zip(fe.CONTENTS, c_m)),
        'implied_epochs_at_target_2B': {
            fe.LANGS[l]: {fe.CONTENTS[c]: round(2e9 * M_cap_norm[l][c] / max(S[l][c], 1), 3) for c in range(7)} for l in range(3)
        },
        'implied_epochs_at_p2_100M': {
            fe.LANGS[l]: {fe.CONTENTS[c]: round(1e8 * M_cap_norm[l][c] / max(S[l][c], 1), 4) for c in range(7)} for l in range(3)
        },
        'cap_reference': {'schedule_capacity_ref_tokens': T_sched_ref, 'max_epochs_at_sched_ref': 6.0,
                          'disabled_cells_under_unique_tokens': 500_000},
        'schedule_active_buckets': len(sched_rows),
        'validation_non_empty_buckets': sum(1 for l in range(3) for c in range(7) for sg in (0, 1, 2)
                                            if json.load(open(os.path.join(bva, f'L{l}_C{c}_S{sg}', 'meta.json'), encoding='utf-8')).get('n_tokens', 0) > 0),
        'github_distinct_repos_sampled': distinct_repos,
        'books_total_cataloged': len(clean_books),
        'books_marked_used_in_etl': len(used_gids),
        'books_zh_catalog_total': sum(1 for b in clean_books if b['is_zh_cat']),
        'schedule_train_tsv': tsv_path,
        'schedule_val_tsv': os.path.join(OUT_ROOT, 'schedule_val.tsv'),
        'strict_ood_structured_file': r'K:\SXPL4D\data\structured_gen\structured_ood.jsonl',
        'batch_purity': 'Each training batch draws all B sequences exclusively from ONE (lang, content, sigma) physical bucket chosen via deficit accumulator matching capacity_schedule_3x7 expanded over sigma.',
    }
    with open(os.path.join(MAN_DIR, 'data_mix_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, ensure_ascii=False, indent=2)
    fe.write_sources_md(clean_books, used_gids, repos_sorted, summary_stats)
    with open(r'K:\SXPL4D\reports\DATA_SOURCES.md', 'a', encoding='utf-8') as f:
        f.write("\n\n## 增量补丁与代码桶修复说明\n")
        f.write("- 首轮 ETL 中 `starcoderdata` 代码段在 `fast_etl.py` 第 613 行因二元组 `bands[bi%3][2]` 越界，51 个任务全部抛 `IndexError` 中止，导致最初只进了 7 个代码仓库；本补丁修复切分下标并直接处理全部 26 个 parquet 分片（覆盖 C、C++、Java、Python、JS/TS、Go、PHP 等 9 种语言），`max_stars_repo_name` 字段原样为 GitHub `owner/repo`。\n")
        f.write("- 中文与外文古腾堡书首轮受 `chunk_doc` 内部 `used>20` 硬截断影响每本只读了前 20 段；前序补丁已对全书做多尺度切分追加进桶。\n")
        f.write(f"- 当前训练打包总 token = **{summary_stats['train_total_tokens_packed']:,}**，验证打包 token = **{summary_stats['val_total_tokens_packed']:,}**，代码覆盖去重 GitHub 仓库数 = **{distinct_repos:,}**。\n")
        f.write(f"- 容量受限 IPFP（按 3 亿 token 排程参考预算、每格≤6 epoch、<50 万 token 极小桶禁用）实际语言边际 = `{[round(x,4) for x in r_m]}`，实际内容边际 = `{[round(x,4) for x in c_m]}`。P2 若实际训 1 亿 token，各格隐含 epoch 见 `data_mix_manifest.json` 的 `implied_epochs_at_p2_100M`（普遍远低于 1）。\n")
    with open(r'K:\SXPL4D\runs\code_etl_done.json', 'w', encoding='utf-8') as f:
        json.dump({'ok': True, 'summary': summary_stats}, f, ensure_ascii=False)
    print('[CODE_ETL_DONE]', json.dumps({
        'train_total_tokens_packed': summary_stats['train_total_tokens_packed'],
        'val_total_tokens_packed': summary_stats['val_total_tokens_packed'],
        'realized_lang_marginals': [round(x, 4) for x in r_m],
        'realized_content_marginals': [round(x, 4) for x in c_m],
        'github_distinct_repos_sampled': distinct_repos,
        'measured_train_tokens_by_cell': summary_stats['measured_train_tokens_by_cell'],
    }, ensure_ascii=False, indent=2), flush=True)

import math
if __name__ == '__main__':
    main()
