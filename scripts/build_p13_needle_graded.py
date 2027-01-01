#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1-3 graded long-range needle-in-context eval set (64 -> 256 -> 512 -> 1024 -> 2048 tokens).

Builds needle prompts at total token lengths L in {64, 256, 512, 1024, 2048}, with the needle placed
at several depths (25% / 50% / 75% of prefix before the query), saves:
  data/structured_gen/p13_needle_graded_prompts.jsonl   (infer inputs: id, prompt, max_new, temp, top_k)
  data/structured_gen/p13_needle_graded_prompts.meta.jsonl (id, code, password, length_bucket, target_depth_bucket, ...)
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
from tokenizers import Tokenizer

ROOT = Path(r'K:\SXPL4D')
tok = Tokenizer.from_file(str(ROOT / 'tokenizer' / 'tokenizer.json'))

COLORS = ['青梧', '霁蓝', '赤霞', '玄铁', '白榆', '紫陌', '金粟', '碧落', '丹霞', '沧澜', '墨竹', '绛雪',
          '银杉', '翠微', '琥珀', '琉璃', '苍梧', '丹桂']
PREFIX = 'QZKJWVHNMRXCTBYP'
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

LENGTHS = [64, 256, 512, 1024, 2048]
# depths as fraction of the pre-query body
DEPTH_FRACS = [0.25, 0.5, 0.75]
N_PER_CELL = 2  # prompts per (length, depth)


def gen(seed=20270102):
    rng = random.Random(seed)
    used_codes, used_pw = set(), set()
    len_rows, meta_rows = [], []
    for L in LENGTHS:
        for df in DEPTH_FRACS:
            for rep in range(N_PER_CELL):
                while True:
                    code = ''.join(rng.choice(PREFIX) for _ in range(6)) + '-' + str(rng.randint(100, 999))
                    if code not in used_codes:
                        used_codes.add(code); break
                while True:
                    pw = rng.choice(COLORS) + '-' + str(rng.randint(1000, 9999))
                    if pw not in used_pw:
                        used_pw.add(pw); break
                needle = f'档案编号 {code} 的秘密口令是 {pw}，此条记录仅对该编号生效。'
                seg = tok.encode(needle).ids
                seg_n = len(seg)
                query = f'\n问题：根据上文档案记录，编号为 {code} 的秘密口令是什么？请只写出秘密口令。\n回答：'
                q_ids = tok.encode(query).ids
                # total_target: L minus query; but for very small L (64) we need body >= seg + small suffix
                body_target = max(L - len(q_ids), seg_n + 12)
                total_target = body_target + len(q_ids)
                if L < 100:
                    body_target = L - len(q_ids)
                    total_target = L
                # prefix body to depth d
                d_tok = int(body_target * df)
                prefix_target = max(0, d_tok - seg_n)
                prefix_tokens = []
                pi = rng.randint(0, len(FILLERS_ZH) - 1)
                while len(prefix_tokens) < prefix_target:
                    s = FILLERS_ZH[pi % len(FILLERS_ZH)] if (pi % 5 != 4) else FILLERS_EN[pi % len(FILLERS_EN)]
                    pi += 7
                    prefix_tokens.extend(tok.encode(s).ids)
                prefix_ids = prefix_tokens[:prefix_target]
                pre_ids = prefix_ids + seg
                suffix_ids = []
                pj = rng.randint(0, len(FILLERS_ZH) - 1)
                while len(pre_ids) + len(suffix_ids) < body_target:
                    s = FILLERS_ZH[pj % len(FILLERS_ZH)] if (pj % 6 != 5) else FILLERS_EN[pj % len(FILLERS_EN)]
                    pj += 5
                    suffix_ids.extend(tok.encode(s).ids)
                suffix_ids = suffix_ids[:max(0, body_target - len(pre_ids))]
                needle_end_pos = len(pre_ids)
                full_ids = pre_ids + suffix_ids + q_ids
                full_prompt = tok.decode(full_ids, skip_special_tokens=False)
                re_ids = tok.encode(full_prompt).ids
                if full_prompt.count(pw) != 1:
                    continue  # rare: pw text got split/merged weirdly -> regenerate
                idx = len(meta_rows)
                pid = f'p13_{L}_{int(df * 100):02d}_{rep}'
                len_rows.append({'id': pid, 'prompt': full_prompt, 'max_new': 24, 'temp': 0.0, 'top_k': 1})
                meta_rows.append({
                    'id': pid, 'code': code, 'password': pw,
                    'length_bucket': L, 'depth_frac': df,
                    'prompt_n_tokens': len(re_ids), 'needle_end_token_pos': needle_end_pos,
                    'distance_from_end_tokens': len(re_ids) - needle_end_pos,
                    'target_depth_bucket': needle_end_pos,
                })
    return len_rows, meta_rows


def main():
    rows, meta = gen()
    p1 = ROOT / 'data' / 'structured_gen' / 'p13_needle_graded_prompts.jsonl'
    p2 = ROOT / 'data' / 'structured_gen' / 'p13_needle_graded_prompts.meta.jsonl'
    with p1.open('w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with p2.open('w', encoding='utf-8') as f:
        for m in meta: f.write(json.dumps(m, ensure_ascii=False) + '\n')
    from collections import defaultdict
    st = defaultdict(list)
    for m in meta: st[m['length_bucket']].append(m['prompt_n_tokens'])
    for L in LENGTHS:
        v = st[L]; print(f'L={L}: n={len(v)} prompt_tokens min/max={min(v)}/{max(v)}')
    print('WROTE', p1, p2)


if __name__ == '__main__':
    main()
