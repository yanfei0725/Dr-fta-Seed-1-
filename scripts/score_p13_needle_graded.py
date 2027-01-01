#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Score P1-3 graded needle-in-context eval: hit rate by length bucket (64..2048) and depth."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
META = ROOT / 'data' / 'structured_gen' / 'p13_needle_graded_prompts.meta.jsonl'


def read_jsonl(p):
    out = []
    for raw in Path(p).read_bytes().splitlines():
        if raw.strip():
            out.append(json.loads(raw.decode('utf-8', errors='replace')))
    return out


def main(pred_path, out_json=None):
    meta = {r['id']: r for r in read_jsonl(META)}
    preds = {r['id']: r for r in read_jsonl(pred_path)}
    by_len = defaultdict(lambda: {'n': 0, 'strict': 0, 'digit': 0})
    by_len_depth = defaultdict(lambda: {'n': 0, 'strict': 0, 'digit': 0})
    rows = []
    for pid, m in meta.items():
        if pid not in preds:
            continue
        pr = preds[pid]
        txt = str(pr.get('pred_clean', '')) + ' ' + str(pr.get('pred_raw', ''))
        compact = re.sub(r'\s+', '', txt)
        pw_compact = re.sub(r'\s+', '', m['password'])
        digits = m['password'].split('-')[-1]
        hs = int(pw_compact in compact)
        hd = int(digits in compact)
        b = m['length_bucket']; df = m.get('depth_frac', 0)
        by_len[b]['n'] += 1; by_len[b]['strict'] += hs; by_len[b]['digit'] += hd
        k = (b, df)
        by_len_depth[k]['n'] += 1; by_len_depth[k]['strict'] += hs; by_len_depth[k]['digit'] += hd
        rows.append({'id': pid, 'length': b, 'depth_frac': df, 'strict': hs, 'digit': hd,
                     'pred': str(pr.get('pred_clean', ''))[:60]})
    res = {'pred_path': str(pred_path), 'by_length': {}, 'by_length_depth': {}}
    print('length | n | strict(password) | digit-only')
    for b in sorted(by_len):
        d = by_len[b]
        res['by_length'][str(b)] = {'n': d['n'], 'strict': round(d['strict'] / d['n'], 4), 'digit': round(d['digit'] / d['n'], 4)}
        print(f"{b:5d} | {d['n']} | {d['strict']}/{d['n']} ({d['strict']/d['n']:.2f}) | {d['digit']}/{d['n']} ({d['digit']/d['n']:.2f})")
    for (b, df) in sorted(by_len_depth):
        d = by_len_depth[(b, df)]
        res['by_length_depth'][f'{b}@{df}'] = {'n': d['n'], 'strict': round(d['strict'] / d['n'], 4), 'digit': round(d['digit'] / d['n'], 4)}
    res['rows'] = rows
    if out_json:
        Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
        print('WROTE', out_json)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
