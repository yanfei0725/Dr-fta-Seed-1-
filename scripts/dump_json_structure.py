import json
from pathlib import Path

files = [
    r'K:\SXPL4D\runs\smoke_eval_infer\gates_smoke_sxpl.json',
    r'K:\SXPL4D\runs\smoke_eval_infer\gates_smoke_base_nospeed.json',
    r'K:\SXPL4D\runs\smoke_eval_infer\speed_sxpl.json',
    r'K:\SXPL4D\runs\smoke_eval_infer\speed_baseline.json',
]


def dump(obj, indent=0, maxdepth=4):
    pad = '  ' * indent
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and indent < maxdepth:
                print(f"{pad}{k}:")
                dump(v, indent + 1, maxdepth)
            else:
                s = repr(v)
                print(f"{pad}{k}: {s[:110]}{'...' if len(s) > 110 else ''}")
    elif isinstance(obj, list):
        print(f"{pad}[list len={len(obj)}]")
        if obj and indent < maxdepth:
            print(f"{pad}[0]:")
            dump(obj[0], indent + 1, maxdepth)


for f in files:
    p = Path(f)
    if not p.exists():
        print(f'MISSING {f}')
        continue
    print('=' * 20, p.name, '=' * 20)
    dump(json.loads(p.read_text(encoding='utf-8')), 0, 3)
