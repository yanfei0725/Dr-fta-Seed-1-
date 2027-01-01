import json
from pathlib import Path

j = json.loads(Path(r'K:\SXPL4D\runs\smoke_eval_infer\gates_smoke_sxpl.json').read_text(encoding='utf-8'))
tf = j.get('ood_teacher_forced') or {}
print('tf keys:', list(tf.keys()))
print('overall:', tf.get('overall'))
ba = tf.get('by_ability')
print('by_ability type:', type(ba).__name__, str(ba)[:600])
bs = tf.get('by_source')
print('by_source type:', type(bs).__name__, str(bs)[:400])
ol = j.get('ood_open_loop_greedy') or {}
print('ol per_ability_em:', ol.get('per_ability_em'))
print('ol examples[0]:', str((ol.get('examples') or [None])[0])[:500])
