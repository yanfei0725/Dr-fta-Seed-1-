import importlib.util
import sys

spec = importlib.util.spec_from_file_location('ms', r'K:\SXPL4D\scripts\run_master_stage_suite.py')
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

stages = ms.build_stages(1)
names = {s['name'] for s in stages}
assert len(stages) == 11, f'Expected 11 stages, got {len(stages)}'
print(f'Stages ({len(stages)}):', [s['name'] for s in stages])
for s in stages:
    dep = s.get('depends_on')
    if dep:
        deps = dep if isinstance(dep, list) else [dep]
        for d in deps:
            assert d in names, f"Stage {s['name']} unknown dep {d}"
    if s['type'] == 'train':
        assert s['lr'] > 0, f"{s['name']} bad lr"
        assert 'min_lr_ratio' in s, f"{s['name']} missing explicit min_lr_ratio"
        assert 'decay' in s, f"{s['name']} missing explicit decay"
        print(f"TRAIN {s['name']}: lr={s['lr']} min_lr_ratio={s['min_lr_ratio']} decay={s['decay']} warmup={s['warmup_steps']} steps={s['max_steps']} max_tokens={s['max_steps']*s['B']*512*s['a']:,} B={s['B']} a={s['a']} bp={s['bucket_persist']} lw={s['stage_lw']} smult={s.get('struct_mult',1.0)}")
    else:
        for sub in s['subprocs']:
            kv = ms.to_kv(sub['args'])
            for item in kv:
                assert '=' in item, f"Bad kv in {s['name']}: {item}"
        print(f"GROUP {s['name']}: {len(s['subprocs'])} subprocs OK (exexes: {[x['exe'] for x in s['subprocs']][:5]})")
print('STATIC_MASTER_CONFIG_VALIDATION_PASS')
