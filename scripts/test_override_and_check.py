import json
import os
import sys

sys.path.insert(0, r'K:\SXPL4D\scripts')
import run_master_stage_suite as m

ov = r'K:\SXPL4D\runs\chosen_master_hparams.json'
if os.path.exists(ov):
    os.remove(ov)
with open(ov, 'w', encoding='utf-8') as f:
    json.dump({'P5_base_100M': {'lr': 0.004, 'min_lr_ratio': 0.03, 'decay': 'cosine', 'warmup_steps': 20}}, f)
s = {x['name']: x for x in m.build_stages(1)}
print('override check:', s['P5_base_100M']['lr'], s['P5_base_100M']['min_lr_ratio'], s['P2_sxpl_100M']['bucket_persist'], s['P5_base_100M']['max_steps'])
assert s['P5_base_100M']['lr'] == 0.004 and s['P5_base_100M']['min_lr_ratio'] == 0.03
assert s['P2_sxpl_100M']['lr'] == 0.01  # untouched by override
os.remove(ov)
print('dummy removed, exists =', os.path.exists(ov))
