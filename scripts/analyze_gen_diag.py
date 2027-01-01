#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze P0-3 generation diagnostics produced by `sxpl_infer.exe mode=diag`.
Summarizes per-16-token output distribution, chunk state drift vs reference real-text state,
teacher-forcing vs autoregressive consistency, and language/symbol composition of generated text.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path


def text_comp(s):
    n = len(s)
    if n == 0:
        return {'chars': 0, 'cjk': 0, 'ascii_alpha': 0, 'digit': 0, 'punct_symbol': 0, 'space': 0, 'repl_char': 0,
                'cjk_ratio': 0.0, 'symbol_ratio': 0.0}
    cjk = alpha = digit = punct = space = repl = 0
    for ch in s:
        o = ord(ch)
        if ch == '\ufffd':
            repl += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            cjk += 1
        elif ch.isascii() and ch.isalpha():
            alpha += 1
        elif ch.isdigit():
            digit += 1
        elif ch.isspace():
            space += 1
        else:
            punct += 1
    return {'chars': n, 'cjk': cjk, 'ascii_alpha': alpha, 'digit': digit, 'punct_symbol': punct, 'space': space,
            'repl_char': repl, 'cjk_ratio': round(cjk / n, 4), 'symbol_ratio': round(punct / n, 4)}


def analyze_prompt(pr):
    steps = pr.get('per_step', [])
    bins = []
    for i in range(0, len(steps), 16):
        seg = steps[i:i + 16]
        if not seg:
            continue
        k = len(seg)
        bins.append({
            't_start': seg[0]['t'], 't_end': seg[-1]['t'],
            'top1_p_mean': round(sum(x['top1_p'] for x in seg) / k, 4),
            'top5_mass_mean': round(sum(x['top5_mass'] for x in seg) / k, 4),
            'entropy_mean': round(sum(x['entropy'] for x in seg) / k, 4),
            'p_eos_mean': round(sum(x['p_eos'] for x in seg) / k, 5),
            'p_repeat_mean': round(sum(x['p_repeat'] for x in seg) / k, 4),
            'logit_max_first_last': [round(seg[0]['lmax'], 3), round(seg[-1]['lmax'], 3)],
            'logit_min_first_last': [round(seg[0]['lmin'], 3), round(seg[-1]['lmin'], 3)],
        })
    return {
        'id': pr.get('id'), 'n_prompt_tokens': pr.get('n_prompt_tokens'),
        'gen_tokens': len(pr.get('gen_token_ids', [])),
        'decode_ms_per_tok': pr.get('decode_ms_per_tok'),
        'tf_consistency': pr.get('tf_consistency'),
        'chunk_state_stats': pr.get('chunk_state_stats'),
        'bins_16': bins,
        'text_composition': text_comp(pr.get('gen_text', '')),
        'gen_text_head': (pr.get('gen_text') or '')[:300],
    }


def main(diag_json, out_json):
    d = json.loads(Path(diag_json).read_text(encoding='utf-8', errors='replace'))
    ref = (d.get('ref_state') or {}).get('chunks', [])
    ref_norms = [c['norm'] for c in ref] if ref else []
    prompts = [analyze_prompt(p) for p in d.get('prompts', [])]
    # aggregate summary
    tf_log = [p['tf_consistency'] for p in prompts if p.get('tf_consistency')]
    out = {
        'source': str(diag_json), 'ckpt': d.get('ckpt'), 'max_new': d.get('max_new'),
        'temp': d.get('temp'), 'top_k': d.get('top_k'),
        'ref_state_norms': {'n': len(ref_norms), 'mean': round(sum(ref_norms) / len(ref_norms), 4) if ref_norms else None,
                            'min': round(min(ref_norms), 4) if ref_norms else None, 'max': round(max(ref_norms), 4) if ref_norms else None},
        'summary': {
            'n_prompts': len(prompts),
            'mean_entropy_first16': round(sum(p['bins_16'][0]['entropy_mean'] for p in prompts if p['bins_16']) / max(1, len(prompts)), 4),
            'mean_entropy_last16': round(sum(p['bins_16'][-1]['entropy_mean'] for p in prompts if p['bins_16']) / max(1, len(prompts)), 4),
            'mean_top1p_first16': round(sum(p['bins_16'][0]['top1_p_mean'] for p in prompts if p['bins_16']) / max(1, len(prompts)), 4),
            'mean_top1p_last16': round(sum(p['bins_16'][-1]['top1_p_mean'] for p in prompts if p['bins_16']) / max(1, len(prompts)), 4),
            'mean_p_repeat_last16': round(sum(p['bins_16'][-1]['p_repeat_mean'] for p in prompts if p['bins_16']) / max(1, len(prompts)), 4),
            'tf_logits_max_abs_diff': max([t.get('logits_max_abs_diff', 0) for t in tf_log], default=None),
            'tf_logits_min_cos': min([t.get('logits_min_cos', 1) for t in tf_log], default=None),
            'tf_state_max_abs_diff': max([t.get('state_max_abs_diff', 0) for t in tf_log], default=None),
            'tf_state_min_cos': min([t.get('state_min_cos', 1) for t in tf_log], default=None),
            'tf_n_logit_steps': sum(t.get('n_logit_steps', 0) for t in tf_log),
            'tf_n_state_checks': sum(t.get('n_state_checks', 0) for t in tf_log),
            'mean_cjk_ratio': round(sum(p['text_composition']['cjk_ratio'] for p in prompts) / max(1, len(prompts)), 4),
            'mean_symbol_ratio': round(sum(p['text_composition']['symbol_ratio'] for p in prompts) / max(1, len(prompts)), 4),
        },
        'prompts': prompts,
    }
    Path(out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out['summary'], ensure_ascii=False))
    print('WROTE', out_json)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
