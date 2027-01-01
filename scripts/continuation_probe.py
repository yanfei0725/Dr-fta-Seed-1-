"""Run AFTER master suite finishes (clean GPU) to evaluate natural-text continuation for Gate C and 11.5.
Produces verbatim samples + objective non-loop / distinct-token metrics for P5, P2, P3.
"""
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r'K:\SXPL4D')
sys.path.insert(0, str(ROOT / 'third_party' / 'pydeps'))
try:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / 'tokenizer' / 'tokenizer.json'))
except Exception:
    tok = None

env = os.environ.copy()
env['PATH'] = r'C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;' + env.get('PATH', '')

prompts_in = ROOT / 'data' / 'continuation_prompts.jsonl'
out_root = ROOT / 'runs' / 'continuation_final'
out_root.mkdir(parents=True, exist_ok=True)

models = [
    ('P5_base_100M', 'baseline', ROOT / 'runs/P5_base_100M/ckpt/final.sxw'),
    ('P2_sxpl_100M', 'sxpl', ROOT / 'runs/P2_sxpl_100M/ckpt/final.sxw'),
    ('P3_sxpl_struct_30M', 'sxpl', ROOT / 'runs/P3_sxpl_struct_30M/ckpt/final.sxw'),
]
settings = [
    ('greedy', 0.0, 1),
    ('t08_k40', 0.8, 40),
]


def repetition_metrics(text):
    if tok is not None:
        ids = tok.encode(text).ids
        tok_mode = 'model_tokenizer'
    else:
        ids = list(text)
        tok_mode = 'char_fallback'
    n = len(ids)
    if n == 0:
        return {'n_tokens': 0, 'unique_ratio': 0.0, 'top_tok_share': 0.0, 'has_repeat_loop': True, 'loop_period_tokens': None, 'tok_mode': tok_mode}
    cnt = Counter(ids)
    top_share = max(cnt.values()) / n
    # detect short period (1,2,3,4,8 tokens) cycle repeating consecutively to span >= 16 tokens anywhere
    has_loop = False
    loop_period = None
    for p in (1, 2, 3, 4, 8):
        need_rep = max(4, (16 + p - 1) // p)
        span = p * need_rep
        if n < span:
            continue
        for start in range(0, n - span + 1):
            unit = tuple(ids[start:start + p])
            pos = start
            rep = 0
            while pos + p <= n and tuple(ids[pos:pos + p]) == unit:
                rep += 1
                pos += p
            if rep >= need_rep:
                has_loop = True
                loop_period = p
                break
        if has_loop:
            break
    return {'n_tokens': n, 'unique_ratio': round(len(cnt) / n, 4), 'top_tok_share': round(top_share, 4),
            'has_repeat_loop': has_loop, 'loop_period_tokens': loop_period, 'tok_mode': tok_mode}


all_res = {}
for mname, mkind, ck in models:
    if not ck.exists():
        print(f'SKIP missing ckpt {ck}')
        continue
    all_res[mname] = {}
    for sname, tp, tk in settings:
        pred = out_root / f'pred_{mname}_{sname}.jsonl'
        cmd = [
            str(ROOT / 'build/sxpl_infer.exe'),
            f'model_kind={mkind}', 'mode=batch_jsonl', f'ckpt={ck}',
            f'input_jsonl={prompts_in}', f'out_jsonl={pred}',
            'max_new=256', f'temp={tp}', f'top_k={tk}', 'stop_tok=14',
        ]
        slog = out_root / f'run_{mname}_{sname}.stdout.log'
        with slog.open('w', encoding='utf-8') as sf:
            sf.write('CMD: ' + ' '.join(cmd) + '\n')
            sf.flush()
            try:
                p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=sf, stderr=subprocess.STDOUT, timeout=1800)
                rc_run = p.returncode
            except subprocess.TimeoutExpired:
                rc_run = -998
        rows = []
        if pred.exists():
            for l in pred.read_text(encoding='utf-8', errors='replace').splitlines():
                if l.strip():
                    rows.append(json.loads(l))
        meta = {r['id']: r for r in (json.loads(x) for x in prompts_in.read_text(encoding='utf-8').splitlines() if x.strip())}
        enriched = []
        for r in rows:
            m = repetition_metrics(r.get('pred_clean') or r.get('pred_raw') or '')
            r['repetition_metrics'] = m
            r['prompt'] = meta.get(r.get('id'), {}).get('prompt', r.get('prompt'))
            enriched.append(r)
        n_gen = len(enriched)
        n_loop = sum(1 for r in enriched if r['repetition_metrics']['has_repeat_loop'])
        mean_ur = round(sum(r['repetition_metrics']['unique_ratio'] for r in enriched) / n_gen, 4) if n_gen else 0.0
        mean_len = round(sum(r['repetition_metrics']['n_tokens'] for r in enriched) / n_gen, 2) if n_gen else 0.0
        all_res[mname][sname] = {
            'rc': rc_run, 'n_generated': n_gen, 'n_with_repeat_loop': n_loop,
            'loop_rate': round(n_loop / n_gen, 4) if n_gen else None,
            'mean_unique_token_ratio': mean_ur, 'mean_gen_tokens': mean_len,
            'avg_decode_ms_per_tok': round(sum(float(r.get('decode_ms_per_tok', 0)) for r in enriched) / n_gen, 3) if n_gen else None,
            'samples': enriched,
        }
        (out_root / 'continuation_metrics.json').write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"{mname} [{sname}]: n={n_gen} loop_rate={all_res[mname][sname]['loop_rate']} mean_unique_ratio={mean_ur} mean_tokens={mean_len} rc={rc_run}", flush=True)

(out_root / 'continuation_metrics.json').write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding='utf-8')
print('DONE ->', out_root / 'continuation_metrics.json')
