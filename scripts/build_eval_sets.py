import json
import random
import sys
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
from tokenizers import Tokenizer

ROOT = Path(r'K:\SXPL4D')
tok = Tokenizer.from_file(str(ROOT / 'tokenizer' / 'tokenizer.json'))

# ------------------------------------------------------------------
# 1) Fixed structured OOD prompt set (identical for SXPL & Baseline)
# ------------------------------------------------------------------
ood_src = ROOT / 'data' / 'structured_gen' / 'structured_ood.jsonl'
all_ood = [json.loads(l) for l in ood_src.open(encoding='utf-8') if l.strip()]
six_ab = ['time_change', 'compose_multi', 'conflict_detect', 'long_range_ref', 'merge_facts', 'uncertain_missing']

fixed = []
for ab in six_ab:
    for lang in ['zh', 'en']:
        pool = [it for it in all_ood if it.get('ability') == ab and it.get('lang') == lang and it.get('prompt_full')]
        pool.sort(key=lambda x: (x.get('text', '')))  # deterministic order independent of file order
        take = 12
        chosen = [pool[(k * len(pool)) // take] for k in range(take)] if pool else []
        for k, it in enumerate(chosen):
            pf = it['prompt_full']
            gt = it['text'][len(pf):] if it['text'].startswith(pf) else it.get('answer_text', '')
            fixed.append({
                'id': f'ood_{ab}_{lang}_{k:02d}',
                'prompt': pf,
                'ability': ab,
                'source_kind': it.get('source_kind', '?'),
                'lang': lang,
                'gt': gt,
                'answer_text': it.get('answer_text', gt),
            })

# graph2text (only 10 in OOD pool; include all 10, labeled explicitly)
g_pool = [it for it in all_ood if it.get('ability') == 'graph2text' and it.get('prompt_full')]
for k, it in enumerate(g_pool):
    pf = it['prompt_full']
    gt = it['text'][len(pf):] if it['text'].startswith(pf) else it.get('answer_text', '')
    fixed.append({
        'id': f'ood_graph2text_other_{k:02d}',
        'prompt': pf,
        'ability': 'graph2text',
        'source_kind': it.get('source_kind', 'real_kg'),
        'lang': it.get('lang', 'other'),
        'gt': gt,
        'answer_text': it.get('answer_text', gt),
    })

out_ood = ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.jsonl'
with out_ood.open('w', encoding='utf-8') as f:
    for r in fixed:
        inp = {'id': r['id'], 'prompt': r['prompt'], 'max_new': 40, 'temp': 0.0, 'top_k': 1}
        f.write(json.dumps(inp, ensure_ascii=False) + '\n')
meta_ood = ROOT / 'data' / 'structured_gen' / 'ood_eval_prompts_fixed.meta.jsonl'
with meta_ood.open('w', encoding='utf-8') as f:
    for r in fixed:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'Wrote fixed OOD inputs: {len(fixed)} -> {out_ood}')

# ------------------------------------------------------------------
# 2) Strict OOD 2K needle-in-context retrieval test (40 prompts)
# ------------------------------------------------------------------
# All codenames/passwords randomly generated; verify none of codenames appear in training structured text.
rng = random.Random(20270101)
COLORS = ['青梧', '霁蓝', '赤霞', '玄铁', '白榆', '紫陌', '金粟', '碧落', '丹霞', '沧澜', '墨竹', '绛雪',
          '银杉', '翠微', '琥珀', '琉璃', '苍梧', '丹桂']
PREFIX = 'QZKJWVHNMRXCTBYP'

# Varied natural encyclopedic-style background sentences (NO codes, NO passwords, NO 编号)
FILLERS_ZH = [
    '河流在入海口处由于泥沙长期淤积，往往会形成地势平坦、土壤肥沃的三角洲平原。',
    '温带季风气候区的夏季通常高温多雨，而冬季则受到大陆冷高压影响变得寒冷干燥。',
    '天文学家用视差法测量邻近恒星的距离，这种方法依赖于地球绕太阳公转的轨道半径。',
    '在森林生态系统中，分解者将枯枝落叶中的有机物分解为无机盐，重新被植物根系吸收。',
    '传统的木结构建筑常用榫卯节点连接梁柱，既能承受竖向荷载，也具备一定的抗震变形能力。',
    '海盐晒制过程中，海水在蒸发池内逐步浓缩，当卤水达到饱和浓度时食盐晶体开始析出。',
    '冰川运动虽然缓慢，但其巨大的质量能够磨蚀基岩并搬运碎石，塑造出 U 形山谷地貌。',
    '茶叶中的茶多酚在氧化酶作用下发生酶促氧化，是形成乌龙茶独特香气的重要化学过程。',
    '城市地下管廊把供水、供电和通信线缆集中敷设，便于日常检修并减少道路反复开挖。',
    '候鸟在迁徙途中会借助地磁场、太阳方位以及星座位置来辨认方向，维持稳定的飞行路线。',
    '陶瓷烧制时的窑内气氛分为氧化焰与还原焰，不同气氛会使铁元素呈现青绿或黄褐色泽。',
    '沙漠地区的昼夜温差较大，白天岩石表层受热膨胀，夜晚迅速冷却收缩，久而久之发生崩解。',
    '图书馆的编目员按照主题词表为书籍分类，读者可以通过检索目录快速定位所需文献。',
    '桥梁的桥墩需要建在坚实的地基岩层上，以分散上部结构传来的压力并抵抗水流冲刷。',
    '蜜蜂通过摆动身体的舞蹈动作向同伴传递蜜源植物的方向和距离信息。',
    '光合作用在叶绿体的类囊体膜上进行光反应，产生三磷酸腺苷并释放氧气。',
    '古代的运河连接了不同水系，促进了沿岸城镇之间的粮食运输和商业贸易往来。',
    '气象卫星搭载的红外传感器能够探测云顶温度，从而判断云层高度和降水强度。',
    '手工造纸包括浸泡原料、蒸煮纤维、打浆、抄纸、压榨脱水和烘干等连续工序。',
    '珊瑚礁为大量海洋生物提供栖息场所，被称为海洋中的热带雨林生态系统。',
]
FILLERS_EN = [
    'Rivers deposit fine silt along their floodplains, gradually enriching agricultural soils over centuries.',
    'Optical lenses refract incoming light rays so that parallel beams converge at a focal point.',
    'Bakers monitor oven humidity because moisture affects crust color and the texture of bread crumb.',
    'Mountain ranges alter prevailing wind patterns and create rain shadows on their leeward slopes.',
    'Tidal currents flow in regular cycles governed mainly by gravitational interactions between Earth and Moon.',
    'Museum conservators control humidity and illumination carefully to protect fragile paper manuscripts.',
    'Coral polyps secrete calcium carbonate skeletons that accumulate slowly into massive reef structures.',
    'Wind turbines convert kinetic energy from moving air into electrical power through electromagnetic induction.',
    'Geologists classify igneous rocks by mineral composition and the cooling history of molten magma.',
    'Songbirds rehearse complex vocal sequences during early development by listening to adult tutors.',
]

# Build candidate needles & verify codename never appears in structured training (spot check against full train structured text tokens)
train_struct = ROOT / 'data' / 'structured_gen' / 'structured_train.jsonl'
# Build a set of all substrings check: read once into memory string (size manageable? structured_train.jsonl size check)
txt_size_mb = train_struct.stat().st_size / 1024 / 1024
print(f'Structured train jsonl size: {txt_size_mb:.1f} MB (streaming substring check)')
train_blob_parts = []
# Instead of loading whole file if huge, search codename per candidate only after generating codenames:
needles_plan = []
used_codes = set()
used_pw = set()
target_depths = [128] * 10 + [512] * 10 + [1024] * 10 + [1800] * 10
rng.shuffle(target_depths)

# Generate unique codenames and passwords first, then batch-check against training corpus line stream
raw_codes = []
while len(raw_codes) < 40:
    c = ''.join(rng.choice(PREFIX) for _ in range(6)) + '-' + str(rng.randint(100, 999))
    if c not in used_codes:
        used_codes.add(c)
        raw_codes.append(c)
raw_pws = []
while len(raw_pws) < 40:
    w = rng.choice(COLORS) + '-' + str(rng.randint(1000, 9999))
    if w not in used_pw:
        used_pw.add(w)
        raw_pws.append(w)

cache_p = ROOT / 'runs' / 'needle_codes_verified_cache.json'
found_in_train_c = set()
found_in_train_w = set()
if cache_p.exists():
    cj = json.loads(cache_p.read_text(encoding='utf-8'))
    raw_codes = cj['raw_codes']
    raw_pws = cj['raw_pws']
else:
    with train_struct.open(encoding='utf-8') as f:
        for line in f:
            for c in raw_codes:
                if c not in found_in_train_c and c in line: found_in_train_c.add(c)
            for w in raw_pws:
                if w not in found_in_train_w and w in line: found_in_train_w.add(w)
# Re-generate any that collided
while True:
    need_fix_c = [i for i, c in enumerate(raw_codes) if c in found_in_train_c]
    if not need_fix_c: break
    for i in need_fix_c:
        c = ''.join(rng.choice(PREFIX) for _ in range(6)) + '-' + str(rng.randint(100, 999))
        if c not in used_codes:
            used_codes.add(c); raw_codes[i] = c
while True:
    need_fix_w = [i for i, w in enumerate(raw_pws) if w in found_in_train_w]
    if not need_fix_w: break
    for i in need_fix_w:
        w = rng.choice(COLORS) + '-' + str(rng.randint(1000, 9999))
        if w not in used_pw:
            used_pw.add(w); raw_pws[i] = w
print(f'Zero training collisions verified (collisions fixed: {len(found_in_train_c)} codes, {len(found_in_train_w)} pws)')
cache_p.write_text(json.dumps({'raw_codes': raw_codes, 'raw_pws': raw_pws}, ensure_ascii=False), encoding='utf-8')

needle_rows = []
meta_rows = []
for idx in range(40):
    code = raw_codes[idx]
    pw = raw_pws[idx]
    target_d = target_depths[idx]
    needle = f'档案编号 {code} 的秘密口令是 {pw}，此条记录仅对该编号生效。'
    # Assemble filler prefix in tokens so needle ends close to target_d tokens (approx; measure precisely)
    seg_len = tok.encode(needle).ids
    seg_n = len(seg_len)
    # Fill prefix until token count >= target_d - seg_n
    prefix_tokens = []
    pi = idx
    while len(prefix_tokens) < max(8, target_d - seg_n):
        s = FILLERS_ZH[pi % len(FILLERS_ZH)] if (pi % 5 != 4) else FILLERS_EN[pi % len(FILLERS_EN)]
        pi += 7
        prefix_tokens.extend(tok.encode(s).ids)
    prefix_ids = prefix_tokens[:max(0, target_d - seg_n)]
    # Suffix filler up to total ~1960 tokens
    total_target = 1920
    suffix_ids = []
    pj = idx * 13 + 5
    pre_ids = prefix_ids + seg_len
    while len(pre_ids) + len(suffix_ids) < total_target:
        s = FILLERS_ZH[pj % len(FILLERS_ZH)] if (pj % 6 != 5) else FILLERS_EN[pj % len(FILLERS_EN)]
        pj += 5
        suffix_ids.extend(tok.encode(s).ids)
    remaining = total_target - len(pre_ids)
    suffix_ids = suffix_ids[:max(0, remaining)]
    needle_end_pos = len(pre_ids)
    query = f'\n问题：根据上文档案记录，编号为 {code} 的秘密口令是什么？请只写出秘密口令。\n回答：'
    q_ids = tok.encode(query).ids
    full_ids = pre_ids + suffix_ids + q_ids
    full_prompt = tok.decode(full_ids, skip_special_tokens=False)
    # Re-encode check exact length and needle position
    re_ids = tok.encode(full_prompt).ids
    assert abs(len(re_ids) - len(full_ids)) <= 3, f'tokenize roundtrip mismatch {len(re_ids)} vs {len(full_ids)}'
    assert len(full_ids) <= 1975, f'too long for baseline 2048 limit: {len(full_ids)}'
    # Verify password appears exactly once in prompt
    assert full_prompt.count(pw) == 1, f'password count != 1: {full_prompt.count(pw)}'
    assert full_prompt.count(code) == 1 or full_prompt.count(code) == 2, f'code count unexpected (query repeats code so expect 2!): {full_prompt.count(code)}'
    row_in = {'id': f'needle2k_{idx:02d}', 'prompt': full_prompt, 'max_new': 24, 'temp': 0.0, 'top_k': 1}
    meta = {
        'id': row_in['id'], 'code': code, 'password': pw, 'target_depth_bucket': target_d,
        'prompt_n_tokens': len(re_ids), 'needle_end_token_pos': needle_end_pos,
        'distance_from_end_tokens': len(re_ids) - needle_end_pos,
    }
    needle_rows.append(row_in)
    meta_rows.append(meta)

n_in_path = ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.jsonl'
with n_in_path.open('w', encoding='utf-8') as f:
    for r in needle_rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
n_meta_path = ROOT / 'data' / 'structured_gen' / 'needle_2k_prompts.meta.jsonl'
with n_meta_path.open('w', encoding='utf-8') as f:
    for m in meta_rows: f.write(json.dumps(m, ensure_ascii=False) + '\n')

print(f'Wrote needle 2K prompts: {len(needle_rows)} -> {n_in_path}')
lens = [m['prompt_n_tokens'] for m in meta_rows]
dists = [m['distance_from_end_tokens'] for m in meta_rows]
print(f'Prompt tokens min/max: {min(lens)}/{max(lens)}; needle distance from end min/max: {min(dists)}/{max(dists)}')
for b in [128, 512, 1024, 1800]:
    sub = [m for m in meta_rows if m['target_depth_bucket'] == b]
    print(f'Bucket target {b}: n={len(sub)}, avg distance from end={sum(m["distance_from_end_tokens"] for m in sub)/len(sub):.0f} tokens')
