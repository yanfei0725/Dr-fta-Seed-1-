import json, os
from pathlib import Path

base = Path(r'K:\SXPL4D\runs\lr_v2')
stf = Path(r'K:\SXPL4D\runs\lr_v2_status.txt')
if stf.exists():
    print(stf.read_text(encoding='utf-8').strip())
print('=' * 70)
if base.exists():
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        vlp = d / 'val_log.jsonl'
        tlp = d / 'train_log.jsonl'
        vl, tl = [], []
        if vlp.exists():
            vl = [json.loads(l) for l in vlp.read_text(encoding='utf-8').splitlines() if l.strip()]
        if tlp.exists():
            seen = {}
            for l in tlp.read_text(encoding='utf-8').splitlines():
                if l.strip():
                    x = json.loads(l)
                    seen[x['step']] = x
            tl = [seen[k] for k in sorted(seen)]
        if not tl:
            print(f'{d.name}: starting/no train log yet')
            continue
        last = tl[-1]
        vs = ' | '.join(f"s{x['step']}:{x['val_lm_ce']:.4f}(top1 {x['val_top1']:.3f})" for x in vl)
        print(f"{d.name:20s} steps={last['step']:3d} lm={last['loss_lm_win']:.3f} top1={last['top1_lm']:.3f} lr={last['lr0']:.5f} "
              f"wall={last['wall_tokens_per_s']:.0f} bms={last['blapo_ms']:.2f} nan={last['nan_skips']} :: {vs}")
