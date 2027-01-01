# -*- coding: utf-8 -*-
"""Pure-CPU verification of simulated use_cons steps vs train_log.jsonl actual values."""
import json
from pathlib import Path

root = Path(r'K:\SXPL4D')
rows = [l.split() for l in (root / 'data/schedule_train.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
ps0 = [float(r[4]) for r in rows]
cs_arr = [int(r[1]) for r in rows]
npr_arr = [int(r[7]) for r in rows]


def sim_map(smult, maxst, start_step=1, log_every=15):
    ps = [p * (smult if c == 6 else 1.0) for p, c in zip(ps0, cs_arr)]
    sp = sum(ps)
    ps = [p / sp for p in ps]
    d = [0.0] * len(ps)
    sim_best = {}
    for st in range(1, maxst + 1):
        for i, p in enumerate(ps):
            d[i] += p
        best = max(range(len(ps)), key=lambda i: d[i])
        d[best] -= 1.0
        uc = (npr_arr[best] >= 8)
        sim_best[st] = (best, cs_arr[best], npr_arr[best], uc)
    return sim_best


for label, sm, ms, rk in [
    ('RegMix 2%', 0.387755, 450, 'RegMix_struct2pct'),
    ('RegMix 5%', 1.0, 450, 'RegMix_struct5pct'),
    ('RegMix 10%', 2.111111, 450, 'RegMix_struct10pct'),
    ('P3', 1.0, 915, 'P3_sxpl_struct_30M'),
]:
    print('=' * 20, label)
    sb = sim_map(sm, ms)
    trows = [json.loads(l) for l in (root / 'runs' / rk / 'train_log.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    mism_a, mism_b = 0, 0
    for r in trows:
        st = r['step']
        b, c, n, uc = sb.get(st, (-1, -1, -1, False))
        t1 = (r.get('top1_lm') or 0) * 100
        lc = r.get('loss_cons') or 0
        la = r.get('loss_ast') or 0
        lm = r.get('loss_lm_win') or 0
        # A bucket triggers use_cons iff n_pairs>=8 (verified cons.u16 > 0 for all 10 such buckets)
        # If use_cons=True, AST is always nulled (loss_ast=0) and LM is on pair halves (typically high top1)
        mark = ''
        if uc and t1 < 45:
            mark = ' <== sim uc=1 but real top1 LOW'
            mism_a += 1
        elif (not uc) and lc > 0:
            mark = ' <== sim uc=0 but real cons>0'
            mism_b += 1
        elif uc:
            mark = ' [uc-hit]'
        print(f" st={st:3d} sim_b={b:2d}(c={c},npr={n:6d},uc={int(uc)}) | top1={t1:5.2f}% cons={lc:.6f} ast={la:.4f} lm_win={lm:.4f}{mark}")
    print(f'summary: mism_A(sim_uc_real_not)={mism_a}, mism_B(sim_not_real_uc)={mism_b}')
