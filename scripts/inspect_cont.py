# -*- coding: utf-8 -*-
import json
from pathlib import Path

c = json.loads(Path(r'K:\SXPL4D\runs\continuation_final\continuation_metrics.json').read_text(encoding='utf-8', errors='replace'))
for mk, mv in c.items():
    if isinstance(mv, dict):
        for sk, sv in mv.items():
            if isinstance(sv, dict) and 'loop_rate' in sv:
                keys = ('rc', 'n_generated', 'n_with_repeat_loop', 'loop_rate', 'mean_unique_token_ratio', 'mean_gen_tokens', 'avg_decode_ms_per_tok')
                print(mk, sk, {k: sv.get(k) for k in keys})

print('---- ALL 16 PROMPTS AND 2 SAMPLES PER (model, sampling) ----')
for mk in ('P5_base_100M', 'P2_sxpl_100M', 'P3_sxpl_struct_30M'):
    for sk in ('greedy', 't08_k40'):
        blk = c[mk][sk]
        print('=====', mk, sk)
        for idx, s in enumerate(blk['samples'][:4]):
            pr = (s.get('prompt') or '')[:70].replace('\n', ' ')
            pc = (s.get('pred_clean') or s.get('pred_raw') or '')[:280].replace('\n', ' ')
            rm = s.get('repetition_metrics') or {}
            print('  [%d] P: %r' % (idx, pr))
            print('      O: %r' % pc)
            print('      RM: n=%s uniq=%.3f top_share=%.3f loop=%s period=%s' % (
                rm.get('n_tokens'), rm.get('unique_ratio') or 0, rm.get('top_tok_share') or 0,
                rm.get('has_repeat_loop'), rm.get('loop_period_tokens')))
