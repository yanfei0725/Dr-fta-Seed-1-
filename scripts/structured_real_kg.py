# -*- coding: utf-8 -*-
"""
Clean dispatchers for S2 (natural extraction) and S4 (real knowledge data) across zh / en / other.
All predicates, ground-truth answers, closed-world assumptions and negative controls are exact.
"""
import os, re, json, random
from collections import defaultdict
import structured_gen as sg
import structured_real_nat as srn

RAW = sg.RAW
PRED_INFO = srn.PRED_INFO
WD_PROP_CN = srn.WD_PROP_CN

def extract_yr(ts):
    if not ts:
        return None
    m = re.search(r'(\d{4})', str(ts))
    return int(m.group(1)) if m else None

class KGContext:
    def __init__(self, db_triples, wd, musr):
        self.db = db_triples
        self.wd = wd
        self.musr = musr
        self.db_tr = [t for t in db_triples if t['part'] == 'train']
        self.db_ood = [t for t in db_triples if t['part'] == 'ood']
        # Index by subject lower (train/ood separate)
        self.by_s_tr = defaultdict(list)
        self.by_s_ood = defaultdict(list)
        for t in self.db_tr:
            self.by_s_tr[t['s'].lower()].append(t)
        for t in self.db_ood:
            self.by_s_ood[t['s'].lower()].append(t)
        # Same-subject multi-relation subjects with >=3 distinct predicates (train and ood)
        self.multi_subj_tr = [s for s, lst in self.by_s_tr.items() if len({x['r'] for x in lst}) >= 3]
        self.multi_subj_ood = [s for s, lst in self.by_s_ood.items() if len({x['r'] for x in lst}) >= 2]
        # Real 2-hop joins: (A, r1, M) and (M, r2, Z) with M exact subject of another triple
        def build_joins(by_s, pool):
            joins2 = []
            joins_cur = []
            for t1 in pool:
                if t1['r'] in ('country', 'capital', 'location', 'nationality'):
                    cands = by_s.get(t1['o'].lower(), [])
                    # prefer currency or officialLanguage or country as 2nd hop
                    for t2 in cands:
                        if t2['r'] in ('currency', 'officialLanguage', 'capital', 'country') and t2['o'].lower() != t1['o'].lower():
                            joins2.append((t1, t2))
                            if len(joins2) > 30000:
                                break
                if len(joins2) > 30000:
                    break
            return joins2
        self.joins_tr = build_joins(self.by_s_tr, self.db_tr)
        self.joins_ood = build_joins(self.by_s_ood, self.db_ood)
        # Wikidata time intervals with non-empty start & end years (exact interval facts)
        self.wd_intervals = []
        for r in wd['labeled']:
            ys, ye = extract_yr(r.get('start_time')), extract_yr(r.get('end_time'))
            if ys is not None and ye is not None and ye > ys and r.get('o'):
                part = sg.db_part(r.get('s_qid') or r.get('s'))
                self.wd_intervals.append({**r, 'ys': ys, 'ye': ye, 'part': part})
        for r in wd['timed_claims']:
            ys, ye = extract_yr(r.get('start_time')), extract_yr(r.get('end_time'))
            if ys is not None and ye is not None and ye > ys and r.get('o'):
                part = sg.db_part(r.get('qid') or r.get('s'))
                self.wd_intervals.append({**r, 'ys': ys, 'ye': ye, 'part': part})
        # Group wikidata intervals by (s, p_id) to find real multi-interval changes over time
        g = defaultdict(list)
        for r in self.wd_intervals:
            g[(r['s'], r['p_id'], r['part'])].append(r)
        self.wd_change_groups = []
        for (s, pid, part), lst in g.items():
            # dedup by o
            uniq = {}
            for r in lst:
                uniq.setdefault(r['o'], r)
            vals = list(uniq.values())
            if len(vals) >= 2:
                vals.sort(key=lambda x: x['ys'])
                self.wd_change_groups.append((vals, part))
        self.musr_tr = [m for m in musr if m['part'] == 'train']
        self.musr_ood = [m for m in musr if m['part'] == 'ood']
        # MuSR by ability
        self.musr_by_ab_tr = defaultdict(list)
        for m in self.musr_tr:
            self.musr_by_ab_tr[m['ability']].append(m)
        self.musr_by_ab_ood = defaultdict(list)
        for m in self.musr_ood:
            self.musr_by_ab_ood[m['ability']].append(m)

# ---------------- S4 Real KG task generator ----------------
def gen_real_kg(r, kg: KGContext, lang, ability, part='train'):
    sub_lang = None
    if lang == 'other':
        sub_lang = r.choice(['fr', 'de', 'es'])
    is_zh = (lang == 'zh')
    style = r.choice([0, 1, 2, 3]) if lang != 'other' else r.choice([0, 1])

    db_pool = kg.db_tr if part == 'train' else kg.db_ood
    by_s = kg.by_s_tr if part == 'train' else kg.by_s_ood
    joins = kg.joins_tr if part == 'train' else kg.joins_ood

    # ---- ability: compose_multi (includes graph-to-text & text-to-graph flavors!) ----
    if ability == 'compose_multi':
        flavor = r.randint(0, 3)
        if flavor == 0 and joins:
            # Real 2-hop KG path across predicates (e.g. country -> currency)
            t1, t2 = r.choice(joins)
            r1_cn, r1_en, _ = PRED_INFO[t1['r']]
            r2_cn, r2_en, _ = PRED_INFO[t2['r']]
            if lang == 'other':
                return gen_other_from_triples(r, [(t1['s'], r1_en, t1['o']), (t2['s'], r2_en, t2['o'])], sub_lang, 'compose_multi', (t1, t2))
            if is_zh:
                ctx_a = f"真实知识图谱记录了两条事实：<kg>{t1['s']} <rel> {r1_cn} <sep> {t1['o']} <sep> {t2['s']} <rel> {r2_cn} <sep> {t2['o']}"
                ctx_b = f"在知识图谱中，实体“{t1['s']}”的“{r1_cn}”指向节点“{t1['o']}”；而节点“{t2['s']}”的“{r2_cn}”指向“{t2['o']}”。"
                q = f"沿有向图路径从“{t1['s']}”出发，先沿“{r1_cn}”走一跳、再沿“{r2_cn}”走第二跳，最终到达的目标节点是什么？中间连接节点是什么？"
                ans = f"目标节点是“{t2['o']}”，中间连接节点是“{t1['o']}”（路径：{t1['s']} —[{r1_cn}]→ {t1['o']} —[{r2_cn}]→ {t2['o']}）"
                cues = [(r1_cn, 0), (r2_cn, 5)]
                pair_a = f"图谱里先给出 {t1['s']} 的{r1_cn}为 {t1['o']}，接着给出 {t2['s']} 的{r2_cn}为 {t2['o']}。"
            else:
                ctx_a = f"Real KG edges: <kg>{t1['s']} <rel> {r1_en} <sep> {t1['o']} <sep> {t2['s']} <rel> {r2_en} <sep> {t2['o']}"
                ctx_b = f"In the knowledge graph, '{t1['s']}' has {r1_en} = '{t1['o']}', and node '{t2['s']}' has {r2_en} = '{t2['o']}'."
                q = f"Traverse the directed graph from '{t1['s']}' via '{r1_en}' for one hop and then via '{r2_en}' for a second hop: what is the final target node, and which node is the intermediate hop?"
                ans = f"Final target node: {t2['o']}; intermediate node: {t1['o']} (path: {t1['s']} -> [{r1_en}] -> {t1['o']} -> [{r2_en}] -> {t2['o']})"
                cues = [(r1_en, 0), (r2_en, 5)]
                pair_a = f"Two graph edges are given: {t1['s']} -> [{r1_en}] -> {t1['o']}, and {t2['s']} -> [{r2_en}] -> {t2['o']}."
            return sg.mk(ctx_a if style == 2 else ctx_b, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pair_a)
        elif flavor == 1:
            # Text-to-Graph & Graph-to-Text conversion (图结构转文本 + 文本转三元组)
            subj_l = (kg.multi_subj_tr if part == 'train' else kg.multi_subj_ood)
            if not subj_l:
                flavor = 0
            else:
                sk = r.choice(subj_l)
                lst = by_s[sk]
                chosen = r.sample(lst, min(3, len(lst)))
                if lang == 'other':
                    return gen_other_from_triples(r, [(t['s'], PRED_INFO[t['r']][1], t['o']) for t in chosen], sub_lang, 'graph2text', None)
                if is_zh:
                    triple_strs = [f"{t['s']} -[{PRED_INFO[t['r']][0]}]-> {t['o']}" for t in chosen]
                    nat_strs = [f"{t['s']}的{PRED_INFO[t['r']][0]}是{t['o']}" for t in chosen]
                    if r.random() < 0.5:
                        ctx = "<kg>" + " <sep> ".join(f"{t['s']} <rel> {PRED_INFO[t['r']][0]} {t['o']}" for t in chosen)
                        q = "把上述知识图谱三元组转写成一段通顺的自然语言文本，保留全部关系事实"
                        ans = "；".join(nat_strs)
                    else:
                        ctx = "自然语言事实描述：" + "；".join(nat_strs)
                        q = "把上面这段自然语言文本中的实体关系提取为规范三元组列表（格式：主体 -[关系]-> 客体）"
                        ans = "；".join(triple_strs)
                else:
                    triple_strs = [f"({t['s']}, {PRED_INFO[t['r']][1]}, {t['o']})" for t in chosen]
                    nat_strs = [f"{t['s']}'s {PRED_INFO[t['r']][1]} is {t['o']}" for t in chosen]
                    if r.random() < 0.5:
                        ctx = "<kg>" + " <sep> ".join(f"{t['s']} <rel> {PRED_INFO[t['r']][1]} {t['o']}" for t in chosen)
                        q = "Convert the above KG triples into a fluent natural-language paragraph preserving every relation fact."
                        ans = "; ".join(nat_strs)
                    else:
                        ctx = "Natural language facts: " + "; ".join(nat_strs)
                        q = "Extract the entity relations above into canonical triples formatted as (subject, relation, object)."
                        ans = "; ".join(triple_strs)
                cues = [(PRED_INFO[chosen[0]['r']][0 if is_zh else 1], 0)]
                return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=(2 if style == 2 else 0))
        else:
            # Multi-entity facts about same subject from real KG (2 different relations of same entity)
            subj_l = (kg.multi_subj_tr if part == 'train' else kg.multi_subj_ood)
            if not subj_l:
                return gen_real_kg(r, kg, lang, ability, part)
            sk = r.choice(subj_l)
            by_r = {}
            for t in by_s[sk]:
                by_r.setdefault(t['r'], t)
            t_list = list(by_r.values())
            if len(t_list) < 2:
                return gen_real_kg(r, kg, lang, ability, part)
            tA, tB = r.sample(t_list, 2)
            if lang == 'other':
                return gen_other_from_triples(r, [(tA['s'], PRED_INFO[tA['r']][1], tA['o']), (tB['s'], PRED_INFO[tB['r']][1], tB['o'])], sub_lang, 'compose_multi', (tA, tB))
            rA_cn, rA_en, _ = PRED_INFO[tA['r']]
            rB_cn, rB_en, _ = PRED_INFO[tB['r']]
            if is_zh:
                ctx = f"知识库条目摘录：{tA['s']} 的{rA_cn}为 {tA['o']}；另外档案注明 {tB['s']} 的{rB_cn}为 {tB['o']}。"
                q = f"请分别给出“{tA['s']}”的“{rA_cn}”和“{tB['s']}”的“{rB_cn}”。"
                ans = f"{tA['s']} 的{rA_cn}是 {tA['o']}；{tB['s']} 的{rB_cn}是 {tB['o']}"
                cues = [(rA_cn, 1), (rB_cn, 0)]
                pc = f"记录显示：{tA['s']} 对应{rA_cn}={tA['o']}，且 {tB['s']} 对应{rB_cn}={tB['o']}。"
            else:
                ctx = f"KB entries: {tA['s']} has {rA_en} = {tA['o']}; furthermore, {tB['s']} has {rB_en} = {tB['o']}."
                q = f"What are the {rA_en} of {tA['s']} and the {rB_en} of {tB['s']} respectively?"
                ans = f"{rA_en.capitalize()} of {tA['s']}: {tA['o']}; {rB_en} of {tB['s']}: {tB['o']}"
                cues = [(rA_en, 1), (rB_en, 0)]
                pc = f"Two facts on record: {tA['s']}'s {rA_en} is {tA['o']}, while {tB['s']}'s {rB_en} is {tB['o']}."
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)

    # ---- ability: time_change (real Wikidata qualifiers or MuSR object placement state changes) ----
    if ability == 'time_change':
        use_musr = r.random() < 0.45 or len(kg.wd_intervals) == 0
        if use_musr:
            # object_placements = real temporal location state tracking over narrative
            ms = [m for m in (kg.musr_tr if part == 'train' else kg.musr_ood) if m['subtag'] == 'object_tracking']
            if not ms:
                ms = kg.musr_tr if part == 'train' else kg.musr_ood
            m = r.choice(ms)
            if lang == 'other':
                # MuSR is English narrative; for other language use Wikidata intervals below
                pass
            elif is_zh:
                # Keep MuSR in its natural English text inside Chinese meta prompt? No — language purity: MuSR narrative is English -> tag lang='en'!
                ctx = f"真实状态追踪叙事（来源 MuSR object_placements）：\n{m['nar']}\n选项：{m['choices']}"
                q = f"追踪叙事中物体位置随时间的移动变化后回答：{m['q']}"
                ans = m['ans']
                cues = [(m['ans'][:min(18, len(m['ans']))], 3)]
                rec = sg.mk(ctx, q, ans, 'en', ability, 'real_kg', cues, style=(1 if style == 1 else 0), extra_meta={'musr_subset': 'object_placements', 'not_kg_note': '真实多步叙事状态追踪推理数据，非知识图谱三元组'})
                return rec
            else:
                ctx = f"Real temporal tracking narrative (MuSR object placements):\n{m['nar']}\nChoices: {m['choices']}"
                q = f"Track how locations of objects change across events in the narrative, then answer: {m['q']}"
                ans = m['ans']
                cues = [('location', 3) if 'location' in m['nar'].lower() else ('placed', 3)]
                return sg.mk(ctx, q, ans, 'en', ability, 'real_kg', cues, style=(1 if style == 1 else 0), extra_meta={'musr_subset': 'object_placements', 'not_kg_note': 'real reasoning narrative, not KG triples'})

        # Wikidata real interval facts
        wpart = [w for w in kg.wd_intervals if w['part'] == (part if part == 'ood' else 'train') or (part == 'train' and w['part'] == 'train')]
        if not wpart:
            wpart = kg.wd_intervals
        # 50% interval containment lookup, 50% multi-interval comparison if groups exist
        changes = [g for (g, p) in [(g, None) for g, _ in []]]
        chg_list = [vals for vals, p in kg.wd_change_groups if p == part]
        if chg_list and r.random() < 0.45:
            vals = r.choice(chg_list)
            v0, v1 = vals[0], vals[-1]
            pid = v0['p_id']
            pcn, pen, _ = WD_PROP_CN.get(pid, (v0.get('p_zh') or '属性', v0.get('p') or 'property', 1))
            if lang == 'other':
                return gen_other_from_wd(r, v0, v1, sub_lang, pid)
            if is_zh:
                szh = v0.get('s_zh') or v0['s']
                o0, o1 = v0.get('o_zh') or v0['o'], v1.get('o_zh') or v1['o']
                ctx = f"Wikidata 真实带时间限定词的陈述：<time> 在 {v0['ys']} 至 {v0['ye']} 年间，“{szh}”的“{pcn}”记录为“{o0}”；<time> 在 {v1['ys']} 至 {v1['ye']} 年间，同一属性记录为“{o1}”（QID 来源真实数据）。"
                q = f"比较这两个时间段，“{szh}”的“{pcn}”是否发生了变化？前后分别是什么？"
                ans = (f"发生了变化：{v0['ys']}–{v0['ye']} 年是“{o0}”，而 {v1['ys']}–{v1['ye']} 年是“{o1}”") if o0 != o1 else (f"两个时间段记录的值相同，均为“{o0}”（只是记录区间不同，属性值未变）")
                cues = [(pcn, 1), (str(v0['ys']), 3), (str(v1['ys']), 3)]
                pc = f"维基数据限定词显示：{szh} 的{pcn}在 {v0['ys']}-{v0['ye']} 为 {o0}，在 {v1['ys']}-{v1['ye']} 为 {o1}。"
                return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)
            else:
                o0, o1 = v0['o'], v1['o']
                ctx = f"Wikidata statements with temporal qualifiers: <time> from {v0['ys']} to {v0['ye']}, {v0['s']}'s '{pen}' is stated as '{o0}'; <time> from {v1['ys']} to {v1['ye']}, the same attribute is stated as '{o1}'."
                q = f"Comparing these two periods, did the '{pen}' value for {v0['s']} change, and what were the before and after values?"
                ans = (f"Changed: '{o0}' during {v0['ys']}–{v0['ye']} versus '{o1}' during {v1['ys']}–{v1['ye']}") if o0 != o1 else (f"No value change: both periods record '{o0}', only the stated time ranges differ")
                cues = [(pen, 1), (str(v0['ys']), 3), (str(v1['ys']), 3)]
                pc = f"Temporal qualifiers give {pen} = {o0} over {v0['ys']}-{v0['ye']} and {pen} = {o1} over {v1['ys']}-{v1['ye']} for {v0['s']}."
                return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)

        # Single interval point query: pick year strictly inside [ys, ye]
        w = r.choice(wpart)
        pid = w['p_id']
        pcn, pen, _ = WD_PROP_CN.get(pid, (w.get('p_zh') or '属性', w.get('p') or 'property', 1))
        tq = r.randint(w['ys'], w['ye']) if w['ye'] > w['ys'] else w['ys']
        if lang == 'other':
            return gen_other_from_wd_single(r, w, pen, tq, sub_lang)
        if is_zh:
            szh, ozh = w.get('s_zh') or w['s'], w.get('o_zh') or w['o']
            ctx = f"维基数据真实陈述：{szh} 的“{pcn}”带有时间限定条件 <time> 开始时间 {w['ys']} 年、结束时间 {w['ye']} 年，在该时间段内对应的对象是“{ozh}”。"
            q = f"根据该带时间限定词的陈述，{szh} 在 {tq} 年的“{pcn}”是什么？（前提：{tq} 落在上述有效时间区间内）"
            ans = f"{ozh}（因为 {tq} 年位于 {w['ys']}–{w['ye']} 的有效时间限定区间内）"
            cues = [(pcn, 1), (str(tq), 3)]
            pc = f"记录表明：{szh} 的{pcn}在 {w['ys']} 年到 {w['ye']} 年这段时间取值为 {ozh}。"
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)
        else:
            ctx = f"Wikidata statement: for {w['s']}, property '{pen}' has value '{w['o']}' qualified with start time {w['ys']} and end time {w['ye']}."
            q = f"Given this time-qualified statement, what was {w['s']}'s '{pen}' in {tq} (assuming {tq} lies within the stated interval)?"
            ans = f"{w['o']} (since {tq} falls within the {w['ys']}–{w['ye']} validity interval)"
            cues = [(pen, 1), (str(tq), 3)]
            pc = f"Per Wikidata qualifiers, {w['s']}'s {pen} equals {w['o']} over {w['ys']} through {w['ye']}."
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)

    # ---- ability: conflict_detect (real DBpedia triple vs explicit negation, P vs not-P) ----
    if ability == 'conflict_detect':
        t = r.choice(db_pool)
        cn, en, _ = PRED_INFO[t['r']]
        is_conf = r.random() < 0.5
        if lang == 'other':
            return gen_other_from_triples(r, [(t['s'], en, t['o'])], sub_lang, 'conflict_detect', (t, is_conf))
        if is_zh:
            if is_conf:
                ctx = f"知识卡A（来自DBpedia）：{t['s']} 的“{cn}”是“{t['o']}”。<cf> 知识卡B（来自另一份冲突记录，且声明与A描述同一时间点同一属性事实）：{t['s']} 的“{cn}”不是“{t['o']}”（显式否定命题A）。"
                q = "命题A与命题B能否同时为真？它们之间是什么关系？"
                ans = f"不能同时为真，二者构成逻辑矛盾（P 与 ¬P）：一个断言“{t['s']} 的{cn}是 {t['o']}”，另一个在相同时刻否定同一命题"
                cues = [(cn, 1), ('矛盾', 6), ('不是', 6)]
                pc = f"卡片1说：{t['s']} 的{cn}等于 {t['o']}；卡片2在同一时间点上明确否认这一说法，称它不为 {t['o']}。"
            else:
                ctx = f"知识卡A（来自DBpedia）：{t['s']} 的“{cn}”是“{t['o']}”。另一份独立摘要卡B复述道：{t['s']} 对应的“{cn}”同样是“{t['o']}”。"
                q = "命题A与命题B之间是否存在事实矛盾？"
                ans = f"不存在矛盾：两者一致断言“{t['s']} 的{cn}是 {t['o']}”，没有互相否定"
                cues = [(cn, 1)]
                pc = f"两份资料说法一致，都写着 {t['s']} 的{cn}为 {t['o']}，没有任何相反断言。"
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)
        else:
            if is_conf:
                ctx = f"Fact card A (DBpedia): {t['s']} has {en} = '{t['o']}'. <cf> Fact card B (from a conflicting report referring to the same time and attribute) explicitly states: {t['s']} does NOT have {en} equal to '{t['o']}'."
                q = f"Can statement A and statement B both be true at once? What logical relation holds between them?"
                ans = f"No, they cannot both be true: they are contradictory (P vs not-P) over the same subject '{t['s']}', attribute '{en}' and value '{t['o']}'"
                cues = [(en, 1), ('contradictory', 6), ('does NOT', 6)]
                pc = f"Card 1 affirms '{t['s']}' has {en} '{t['o']}'; card 2 explicitly denies this exact proposition for the same time."
            else:
                ctx = f"Fact card A (DBpedia): {t['s']} has {en} = '{t['o']}'. An independent summary card B states the same fact: {t['s']} is recorded with {en} equal to '{t['o']}'."
                q = "Is there any factual contradiction between statement A and statement B?"
                ans = f"No contradiction: both affirm '{t['s']}' has {en} '{t['o']}'"
                cues = [(en, 1)]
                pc = f"Both records agree that {t['s']} has {en} equal to {t['o']}."
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)

    # ---- ability: long_range_ref (MuSR object tracking for en + noisy real KG subgraph multi-hop retrieval for zh/en/other) ----
    if ability == 'long_range_ref':
        if lang == 'en' and r.random() < 0.45 and kg.musr_by_ab_tr.get('long_range_ref'):
            bank = kg.musr_by_ab_tr['long_range_ref'] if part == 'train' else (kg.musr_by_ab_ood.get('long_range_ref') or kg.musr_ood)
            m = r.choice(bank)
            ctx = f"Narrative (MuSR object placements, long-range state tracking):\n{m['nar']}\nChoices: {m['choices']}"
            q = m['q']
            ans = m['ans']
            cues = [(m['ans'][:min(16, len(m['ans']))], 0)]
            return sg.mk(ctx, q, ans, 'en', ability, 'real_kg', cues, style=1, extra_meta={'musr_subset': 'object_placements'})

        # Noisy KG subgraph long-range retrieval: embed target chain facts among ~15–45 real unrelated KG triples
        if not joins:
            return gen_real_kg(r, kg, 'zh', ability, part) if lang != 'zh' else None
        t1, t2 = r.choice(joins)
        n_noise = r.randint(6, 12) if (style == 0 and r.random() < 0.5) else r.randint(16, 38)
        noise = []
        for _ in range(n_noise):
            tn = r.choice(db_pool)
            if tn['s'] in (t1['s'], t1['o'], t2['o']) or tn['o'] in (t1['s'], t1['o'], t2['o']):
                continue
            if lang == 'zh':
                noise.append(f"{tn['s']} 的{PRED_INFO[tn['r']][0]}是 {tn['o']}")
            elif lang == 'en':
                noise.append(f"{tn['s']}'s {PRED_INFO[tn['r']][1]} is {tn['o']}")
            else:
                noise.append(f"{tn['s']} - {tn['r']} - {tn['o']}")
        r.shuffle(noise)
        if lang == 'zh':
            r1cn = PRED_INFO[t1['r']][0]
            r2cn = PRED_INFO[t2['r']][0]
            ctx = f"图谱事实记录开始：{t1['s']} 的{r1cn}是 {t1['o']}。 " + "；".join(noise) + f"。 图谱末尾补充另一跳事实：{t2['s']} 的{r2cn}是 {t2['o']}。"
            q = f"在以上长列表中检索并拼接分散首尾的关系：从 {t1['s']} 出发沿“{r1cn}”再沿“{r2cn}”两跳到达的最终实体是谁？中间桥接节点又是谁？"
            ans = f"最终实体是 {t2['o']}，中间桥接节点是 {t1['o']}"
            cues = [(t1['s'], 0), (r1cn, 5), (r2cn, 5)]
        elif lang == 'en':
            r1en, r2en = PRED_INFO[t1['r']][1], PRED_INFO[t2['r']][1]
            ctx = f"KG dump begins: {t1['s']}'s {r1en} is {t1['o']}. " + "; ".join(noise) + f". Near the end of the file: {t2['s']}'s {r2en} is {t2['o']}."
            q = f"Retrieve from this long fact list the two facts connected via the bridge node and chain them: starting from {t1['s']}, following '{r1en}' then '{r2en}', what final entity do you reach, and via which intermediate node?"
            ans = f"Final entity: {t2['o']}, reached via intermediate node {t1['o']}"
            cues = [(t1['s'], 0), (r1en, 5), (r2en, 5)]
        else:
            r1en, r2en = PRED_INFO[t1['r']][1], PRED_INFO[t2['r']][1]
            ctx = f"KG block: {t1['s']} --{r1en}--> {t1['o']} <sep> " + " <sep> ".join(noise[:18]) + f" <sep> {t2['s']} --{r2en}--> {t2['o']}"
            q, ans, cues, sub_l2 = gen_other_question(sub_lang, 'long_range_ref', {'s': t1['s'], 'm': t1['o'], 'z': t2['o'], 'r1': r1en, 'r2': r2en})
            s = sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=1, sub_lang=sub_lang, pair_ctx=ctx)
            s['sigma'] = 1 if n_noise < 24 else 2
            return s
        s = sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=(1 if n_noise >= 16 else 0))
        s['sigma'] = 0 if n_noise < 14 else (1 if n_noise < 28 else 2)
        return s

    # ---- ability: merge_facts (real 2-hop KG join + MuSR team allocation constraint reasoning) ----
    if ability == 'merge_facts':
        if lang == 'en' and r.random() < 0.35 and kg.musr_by_ab_tr.get('merge_facts'):
            bank = kg.musr_by_ab_tr['merge_facts'] if part == 'train' else (kg.musr_by_ab_ood.get('merge_facts') or kg.musr_ood)
            m = r.choice(bank)
            ctx = f"Constraint allocation narrative (MuSR team allocation):\n{m['nar']}\nOptions: {m['choices']}"
            q = m['q']
            ans = m['ans']
            cues = [(m['ans'][:min(18, len(m['ans']))], 4)]
            return sg.mk(ctx, q, ans, 'en', ability, 'real_kg', cues, style=1, extra_meta={'musr_subset': 'team_allocation', 'note': '真实约束分配推理数据，非KG三元组'})

        if joins:
            t1, t2 = r.choice(joins)
            # Use t1 (A -> M via r1), t2 (M -> Z via r2). Merge to produce new derived relation record via explicit graph composition rule.
            r1_cn, r1_en, _ = PRED_INFO[t1['r']]
            r2_cn, r2_en, _ = PRED_INFO[t2['r']]
            if lang == 'other':
                return gen_other_from_triples(r, [(t1['s'], r1_en, t1['o']), (t2['s'], r2_en, t2['o'])], sub_lang, 'merge_facts', (t1, t2))
            if is_zh:
                ctx = f"给定真实关系事实 F1：“{t1['s']}”的“{r1_cn}”是“{t1['o']}”；事实 F2：“{t2['s']}”的“{r2_cn}”是“{t2['o']}”。图合并规则规定：若存在 F1: (X, r1, M) 与 F2: (M, r2, Z)，则合成派生关系边 (X, r2, Z)（记作“X 的经由 r1 的 r2”）。"
                q = f"依据上述合并规则与事实 F1、F2，新合成的派生边（主体、关系、客体）是什么？"
                ans = f"（{t1['s']}，{r2_cn}，{t2['o']}）（路径 X={t1['s']} → M={t1['o']} → Z={t2['o']}）"
                cues = [(r1_cn, 0), (r2_cn, 5), ('规则', 4)]
                pc = f"已知两条边：{t1['s']} 经 {r1_cn} 连到 {t1['o']}，{t2['s']} 经 {r2_cn} 连到 {t2['o']}；组合规则 (X,r1,M)+(M,r2,Z)=>(X,r2,Z)。"
            else:
                ctx = f"Given real facts F1: '{t1['s']}' --[{r1_en}]--> '{t1['o']}' and F2: '{t2['s']}' --[{r2_en}]--> '{t2['o']}'. Composition rule: an edge (X, r1, M) together with (M, r2, Z) yields a derived edge (X, r2, Z)."
                q = "Apply the composition rule to F1 and F2. What is the derived triple (subject, relation, object)?"
                ans = f"({t1['s']}, {r2_en}, {t2['o']}) (via path {t1['s']} -> {t1['o']} -> {t2['o']})"
                cues = [(r1_en, 0), (r2_en, 5), ('rule', 4)]
                pc = f"Two edges exist: {t1['s']} has {r1_en} {t1['o']}, and {t2['s']} has {r2_en} {t2['o']}. Rule: (X,r1,M) and (M,r2,Z) imply (X,r2,Z)."
            return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=style, pair_ctx=pc)

    # ---- ability: uncertain_missing (closed-world KG subgraph query) ----
    if ability == 'uncertain_missing':
        subj_l = (kg.multi_subj_tr if part == 'train' else kg.multi_subj_ood)
        if not subj_l:
            subj_l = list(by_s.keys())[:500]
        sk = r.choice(subj_l)
        lst = by_s.get(sk) or [t for t in db_pool if t['s'].lower() == sk]
        by_r = {}
        for t in lst:
            by_r.setdefault(t['r'], t)
        present_r = list(by_r.keys())
        all_r = [k for k in PRED_INFO.keys() if k not in present_r]
        if not present_r:
            return None
        answerable = r.random() < 0.45 or not all_r
        chosen_ctx = [by_r[k] for k in r.sample(present_r, min(len(present_r), r.randint(2, min(5, len(present_r))))) ]
        # Make sure we include the queried edge in context when answerable
        if answerable:
            q_r = r.choice([t['r'] for t in chosen_ctx])
        else:
            # ensure not in context predicates (context subset might contain other predicates; query predicate must not appear in subgraph at all)
            ctx_rs = {t['r'] for t in chosen_ctx}
            missing_candidates = [k for k in PRED_INFO.keys() if k not in ctx_rs and k not in by_r]
            q_r = r.choice(missing_candidates) if missing_candidates else None
            if q_r is None:
                answerable = True
                q_r = chosen_ctx[0]['r']
        # Render subgraph as real triples
        if lang == 'other':
            return gen_other_from_triples(r, [(t['s'], PRED_INFO[t['r']][1], t['o']) for t in chosen_ctx], sub_lang, 'uncertain_missing', (chosen_ctx, q_r, answerable))
        q_cn, q_en, _ = PRED_INFO[q_r]
        if is_zh:
            sub_str = " <sep> ".join(f"{t['s']} -[{PRED_INFO[t['r']][0]}]-> {t['o']}" for t in chosen_ctx)
            ctx = f"给定封闭知识图谱子图（采用闭世界假设：只有子图中显式列出的关系边才算已知，未列出的关系边视为图中无证据）：<kg>{sub_str}"
            if answerable:
                target_o = [t['o'] for t in chosen_ctx if t['r'] == q_r][0]
                q = f"在此子图中，主体“{chosen_ctx[0]['s']}”的“{q_cn}”关系边指向哪个对象？（若主体名不同请以包含“{q_cn}”的边为准）"
                # Use explicit exact subject for query to avoid ambiguity:
                subj_q = [t for t in chosen_ctx if t['r'] == q_r][0]['s']
                q = f"按闭世界子图查询，三元组（{subj_q}，{q_cn}，?）的客体是什么？"
                ans = f"{target_o}（子图中显式存在该关系边：{subj_q} -[{q_cn}]-> {target_o}）"
                cues = [(q_cn, 0), (target_o[:min(12, len(target_o))], 0)]
            else:
                subj_q = chosen_ctx[0]['s']
                q = f"按闭世界子图查询，子图中是否给出了三元组（{subj_q}，{q_cn}，?）的关系边？该关系结论能否确定？"
                ans = f"尚不能确定：封闭子图中没有列出主体“{subj_q}”的“{q_cn}”关系边，闭世界规则下缺少该关系的图证据"
                cues = [(q_cn, 0), ('尚不能确定', 4)]
        else:
            sub_str = " <sep> ".join(f"({t['s']}, {PRED_INFO[t['r']][1]}, {t['o']})" for t in chosen_ctx)
            ctx = f"Closed KG subgraph (closed-world assumption: only explicitly listed edges exist as graph evidence in this subgraph): <kg>{sub_str}"
            if answerable:
                t_hit = [t for t in chosen_ctx if t['r'] == q_r][0]
                subj_q = t_hit['s']
                target_o = t_hit['o']
                q = f"Query the closed subgraph: what is the object O in the triple ({subj_q}, {q_en}, O)?"
                ans = f"{target_o} (explicitly listed edge in the subgraph: ({subj_q}, {q_en}, {target_o}))"
                cues = [(q_en, 0)]
            else:
                subj_q = chosen_ctx[0]['s']
                q = f"Query the closed subgraph: does the edge ({subj_q}, {q_en}, O) exist in the listed subgraph, and can O be determined?"
                ans = f"Cannot be determined: the closed subgraph lists no '{q_en}' edge from subject '{subj_q}', so there is no graph evidence for this relation"
                cues = [(q_en, 0), ('Cannot be determined', 4)]
        return sg.mk(ctx, q, ans, lang, ability, 'real_kg', cues, style=(1 if style == 1 else 0))

    return None

# ---------------- Clean S2 dispatcher (never uses messy internal conflict branch) ----------------
def gen_nat_clean(r, pools, nli, lang, ability):
    if ability == 'conflict_detect':
        if lang == 'zh':
            return srn.gen_nli_clean(r, nli, style=r.choice([0, 1]))
        # English real-extracted relation + negation / restatement with 50% negative controls
        bank = pools['en_triples']
        t = r.choice(bank)
        a, b, rel, ast_c, _, s_orig = t
        is_conf = r.random() < 0.5
        style = r.choice([0, 1])
        if is_conf:
            ctx = f"Text 1 (real corpus sentence): \"{s_orig}\" This states that {a} is connected by '{rel}' to {b}. <cf> Statement 2 (explicit denial from another note) says: It is false that {a} has '{rel}' equal to {b}."
            q = "Do Text 1's assertion and Statement 2 contradict each other?"
            ans = f"Yes, they contradict each other: one asserts '{a}' has {rel} '{b}' and the other explicitly denies that exact proposition"
            cues = [(a, 0), ('false', 6), ('contradict', 6)]
        else:
            ctx = f"Text 1: \"{s_orig}\" Summary note: the passage links {a} with {b} under the relation '{rel}', and does not state any opposing value."
            q = "Is there a factual conflict between Text 1 and the summary note?"
            ans = f"No conflict: the summary agrees with Text 1 on {a} and {b} under '{rel}'"
            cues = [(a, 0), (b, 1)]
        return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)

    if lang == 'other':
        # Use real French/German/Spanish Wikipedia sentences? Or real DBpedia triples with fr/de/es surface — here use real fr/de wiki excerpts passed via global? Simpler: build from real DBpedia triples in native fr/de/es:
        return None

    rec = srn.gen_natural_extract(r, pools, nli, lang, ability)
    if rec is None:
        return None
    # Recompute sigma cleanly & keep prompt_full aligned to clean <ans> boundary when style includes <u>
    rec['sigma'] = 0 if len(rec['text']) < 420 else (1 if len(rec['text']) < 1100 else 2)
    return rec

# ---------------- 'other' language (fr / de / es) rendering over real KG / program facts ----------------
def gen_other_question(sub_lang, ability, d):
    fr, de, es = (sub_lang == 'fr'), (sub_lang == 'de'), (sub_lang == 'es')
    if ability == 'long_range_ref':
        if fr:
            return (f"En partant de {d['s']}, en suivant d'abord « {d['r1']} » puis « {d['r2']} », quel est le nœud final atteint et par quel nœud intermédiaire passe-t-on ?",
                    f"Le nœud final est {d['z']}, atteint par le nœud intermédiaire {d['m']}", [(d['s'], 0), (d['m'], 0)])
        if de:
            return (f"Beginnend bei {d['s']}: Welcher Zielknoten wird über „{d['r1']}“ und danach „{d['r2']}“ erreicht, und welcher Zwischenknoten liegt dazwischen?",
                    f"Zielknoten ist {d['z']}, erreicht über den Zwischenknoten {d['m']}", [(d['s'], 0), (d['m'], 0)])
        return (f"Partiendo de {d['s']} y siguiendo «{d['r1']}» y luego «{d['r2']}», ¿cuál es el nodo final y cuál es el nodo intermedio?",
                f"El nodo final es {d['z']}, a través del nodo intermedio {d['m']}", [(d['s'], 0), (d['m'], 0)])
    return ('Quelle est la relation ?', d.get('ans', ''), [])

def gen_other_from_triples(r, triples, sub_lang, ability, extra):
    fr, de, es = (sub_lang == 'fr'), (sub_lang == 'de'), (sub_lang == 'es')
    if ability == 'compose_multi' and extra is not None and isinstance(extra, tuple) and len(extra) == 2 and isinstance(extra[0], dict):
        t1, t2 = extra
        d = {'s': t1['s'], 'm': t1['o'], 'z': t2['o'], 'r1': t1['r'], 'r2': t2['r']}
        ctx = f"<kg>{t1['s']} <rel> {t1['r']} <sep> {t1['o']} <sep> {t2['s']} <rel> {t2['r']} <sep> {t2['o']}"
        q, ans, cues = gen_other_question(sub_lang, 'long_range_ref', d)
        # Note: question phrased as traversal path from s via r1, r2 -> returns z and m — exact!
        return sg.mk(ctx, q, ans, 'other', ability, 'real_kg', cues, style=1, sub_lang=sub_lang)
    if ability == 'graph2text':
        if fr:
            parts = [f"{s} a pour relation « {rel} » la valeur {o}" for (s, rel, o) in triples]
            ctx = f"Graphe de connaissances : " + " ; ".join(f"({s}, {rel}, {o})" for s, rel, o in triples)
            q, ans = "Traduisez ces triplets en une phrase naturelle en français.", ", et ".join(parts)
        elif de:
            parts = [f"Die Relation „{rel}“ von {s} hat den Wert {o}" for (s, rel, o) in triples]
            ctx = f"Wissensgraph: " + " ; ".join(f"({s}, {rel}, {o})" for s, rel, o in triples)
            q, ans = "Formulieren Sie diese Tripel als einen natürlichen deutschen Satz.", "; ".join(parts)
        else:
            parts = [f"{s} tiene como «{rel}» el valor {o}" for (s, rel, o) in triples]
            ctx = f"Grafo de conocimiento: " + " ; ".join(f"({s}, {rel}, {o})" for s, rel, o in triples)
            q, ans = "Convierte estas tripletas en una frase natural en español.", ", y ".join(parts)
        cues = [(triples[0][1], 0)]
        return sg.mk(ctx, q, ans, 'other', ability, 'real_kg', cues, style=0, sub_lang=sub_lang)
    if ability == 'conflict_detect':
        t, is_conf = extra
        s, o = t['s'], t['o']
        rel = PRED_INFO[t['r']][1]
        if fr:
            if is_conf:
                ctx = f"Source A affirme : « {s} » a pour « {rel} » la valeur {o}. <cf> Source B affirme au contraire que ce n'est pas vrai : {s} n'a pas {rel} égal à {o} (même propriété au même moment)."
                q, ans = "Ces deux affirmations peuvent-elles être vraies en même temps ?", f"Contradiction : non, l'une affirme P et l'autre affirme non-P sur la même propriété « {rel} » de {s}"
            else:
                ctx = f"Source A indique : « {s} » a pour « {rel} » la valeur {o}. Source B confirme exactement la même valeur {o}."
                q, ans = "Y a-t-il une contradiction entre ces deux sources ?", f"Aucune contradiction : les deux sources indiquent la même valeur {o}"
        elif de:
            if is_conf:
                ctx = f"Quelle A sagt: {s} hat „{rel}“ = {o}. <cf> Quelle B behauptet ausdrücklich das Gegenteil: Es stimmt nicht, dass {s} den Wert {o} für „{rel}“ hat (gleiche Eigenschaft, gleicher Zeitpunkt)."
                q, ans = "Können beide Aussagen gleichzeitig wahr sein?", f"Widerspruch: Nein, Aussage A behauptet P und Aussage B behauptet nicht-P über dieselbe Eigenschaft von {s}"
            else:
                ctx = f"Quelle A sagt: {s} hat „{rel}“ = {o}. Eine unabhängige Notiz bestätigt denselben Wert {o}."
                q, ans = "Besteht ein Widerspruch zwischen den Quellen?", f"Kein Widerspruch: Beide Quellen nennen denselben Wert {o}"
        else:
            if is_conf:
                ctx = f"Fuente A afirma: {s} tiene «{rel}» igual a {o}. <cf> Fuente B niega explícitamente lo mismo: no es cierto que {s} tenga {rel} igual a {o} (misma propiedad, mismo momento)."
                q, ans = "¿Pueden ser ciertas ambas afirmaciones a la vez?", f"Contradicción: no, A afirma P y B afirma no-P sobre el mismo atributo de {s}"
            else:
                ctx = f"Fuente A indica que {s} tiene «{rel}» igual a {o}, y otra fuente confirma también el valor {o}."
                q, ans = "¿Existe contradicción entre ambas fuentes?", f"No hay contradicción: ambas indican el mismo valor {o}"
        cues = [(rel, 1), ('Contradiction' if is_conf and fr else ('Widerspruch' if is_conf and de else ('Contradicción' if is_conf else None)), 6)] if is_conf else [(rel, 1)]
        cues = [c for c in cues if c[0]]
        return sg.mk(ctx, q, ans, 'other', ability, 'real_kg', cues, style=0, sub_lang=sub_lang)
    if ability == 'uncertain_missing':
        chosen_ctx, q_r, answerable = extra
        subj = chosen_ctx[0]['s']
        q_en = PRED_INFO[q_r][1]
        sub_str = " ; ".join(f"({t['s']}, {PRED_INFO[t['r']][1]}, {t['o']})" for t in chosen_ctx)
        if fr:
            ctx = f"Sous-graphe fermé (hypothèse du monde fermé : seules les arêtes listées existent) : {sub_str}"
            if answerable:
                t_hit = [t for t in chosen_ctx if t['r'] == q_r][0]
                q, ans = f"Quel est l'objet O du triplet ({t_hit['s']}, {q_en}, O) dans ce sous-graphe ?", f"{t_hit['o']} (arête explicitement présente dans la liste)"
            else:
                q, ans = f"Le triplet ({subj}, {q_en}, O) est-il présent dans ce sous-graphe fermé ?", f"Impossible à déterminer : aucune arête « {q_en} » pour {subj} n'est listée dans ce sous-graphe fermé"
        elif de:
            ctx = f"Geschlossener Teilgraph (Closed-World-Annahme: nur gelistete Kanten gelten als vorhanden): {sub_str}"
            if answerable:
                t_hit = [t for t in chosen_ctx if t['r'] == q_r][0]
                q, ans = f"Welches Objekt O hat das Tripel ({t_hit['s']}, {q_en}, O) in diesem Teilgraphen?", f"{t_hit['o']} (Kante ist ausdrücklich in der Liste enthalten)"
            else:
                q, ans = f"Ist das Tripel ({subj}, {q_en}, O) im geschlossenen Teilgraphen vorhanden?", f"Kann nicht bestimmt werden: Im Teilgraphen ist keine „{q_en}“-Kante für {subj} aufgeführt"
        else:
            ctx = f"Subgrafo cerrado (mundo cerrado: solo existen las aristas listadas): {sub_str}"
            if answerable:
                t_hit = [t for t in chosen_ctx if t['r'] == q_r][0]
                q, ans = f"¿Cuál es el objeto O en la tripleta ({t_hit['s']}, {q_en}, O)?", f"{t_hit['o']} (arista explícita en la lista)"
            else:
                q, ans = f"¿Existe la arista ({subj}, {q_en}, O) en el subgrafo?", f"No se puede determinar: no hay ninguna arista «{q_en}» de {subj} en el subgrafo cerrado"
        cues = [(q_en, 0)] if answerable else [(q_en, 0), ('determin', 4)]
        return sg.mk(ctx, q, ans, 'other', ability, 'real_kg', cues, style=0, sub_lang=sub_lang)
    if ability == 'merge_facts':
        t1, t2 = extra
        r1, r2 = t1['r'], t2['r']
        ctx = f"F1: {t1['s']} --{r1}--> {t1['o']} ; F2: {t2['s']} --{r2}--> {t2['o']}"
        if fr:
            q = f"Règle de composition : (X, {r1}, M) et (M, {r2}, Z) donnent (X, {r2}, Z). Quel triplet résulte de F1 et F2 ?"
            ans = f"({t1['s']}, {r2}, {t2['o']})"
        elif de:
            q = f"Regel: (X, {r1}, M) und (M, {r2}, Z) ergibt (X, {r2}, Z). Welches Tripel folgt aus F1 und F2?"
            ans = f"({t1['s']}, {r2}, {t2['o']})"
        else:
            q = f"Regla: (X, {r1}, M) y (M, {r2}, Z) producen (X, {r2}, Z). ¿Qué tripleta resulta de F1 y F2?"
            ans = f"({t1['s']}, {r2}, {t2['o']})"
        return sg.mk(ctx, q, ans, 'other', ability, 'real_kg', [(r1, 0), (r2, 5)], style=0, sub_lang=sub_lang)

# Wikidata helpers for other language
def gen_other_from_wd(r, v0, v1, sub_lang, pid):
    pen = v0.get('p') or pid
    s = v0['s']
    if sub_lang == 'fr':
        ctx = f"Données Wikidata de {s} pour « {pen} » : <time> de {v0['ys']} à {v0['ye']}, valeur « {v0['o']} » ; <time> de {v1['ys']} à {v1['ye']}, valeur « {v1['o']} »."
        q = f"La valeur de « {pen} » a-t-elle changé entre ces deux périodes ?"
        ans = f"Changement : {v0['o']} ({v0['ys']}–{v0['ye']}) puis {v1['o']} ({v1['ys']}–{v1['ye']})" if v0['o'] != v1['o'] else f"Pas de changement : la valeur reste {v0['o']}"
        cues = [(pen, 1), (str(v0['ys']), 3)]
    elif sub_lang == 'de':
        ctx = f"Wikidata-Angaben für {s} („{pen}“): <time> von {v0['ys']} bis {v0['ye']} = „{v0['o']}“, <time> von {v1['ys']} bis {v1['ye']} = „{v1['o']}“."
        q = f"Hat sich der Wert von „{pen}“ zwischen diesen beiden Zeiträumen geändert?"
        ans = f"Geändert: von {v0['o']} ({v0['ys']}–{v0['ye']}) auf {v1['o']} ({v1['ys']}–{v1['ye']})" if v0['o'] != v1['o'] else f"Keine Änderung: Der Wert bleibt {v0['o']}"
        cues = [(pen, 1), (str(v0['ys']), 3)]
    else:
        ctx = f"Datos de Wikidata para {s} («{pen}»): <time> de {v0['ys']} a {v0['ye']} = «{v0['o']}», <time> de {v1['ys']} a {v1['ye']} = «{v1['o']}»."
        q = f"¿Cambió el valor de «{pen}» entre esos dos periodos?"
        ans = f"Cambió: de {v0['o']} ({v0['ys']}–{v0['ye']}) a {v1['o']} ({v1['ys']}–{v1['ye']})" if v0['o'] != v1['o'] else f"No cambió: el valor sigue siendo {v0['o']}"
        cues = [(pen, 1), (str(v0['ys']), 3)]
    return sg.mk(ctx, q, ans, 'other', 'time_change', 'real_kg', cues, style=0, sub_lang=sub_lang)

def gen_other_from_wd_single(r, w, pen, tq, sub_lang):
    s, o = w['s'], w['o']
    if sub_lang == 'fr':
        ctx = f"Wikidata indique que « {pen} » de {s} vaut {o}, avec une période de validité allant de {w['ys']} à {w['ye']}."
        q, ans = f"Quelle était la valeur de « {pen} » de {s} en {tq} (année comprise dans l'intervalle valide) ?", f"{o} (car {tq} se situe entre {w['ys']} et {w['ye']})"
    elif sub_lang == 'de':
        ctx = f"Laut Wikidata hat „{pen}“ von {s} den Wert {o} mit Gültigkeitszeitraum von {w['ys']} bis {w['ye']}."
        q, ans = f"Was war „{pen}“ von {s} im Jahr {tq} (liegt innerhalb des Intervalls)?", f"{o} (weil {tq} zwischen {w['ys']} und {w['ye']} liegt)"
    else:
        ctx = f"Según Wikidata, «{pen}» de {s} es {o} durante el intervalo de {w['ys']} a {w['ye']}."
        q, ans = f"¿Cuál era «{pen}» de {s} en el año {tq} (dentro del intervalo válido)?", f"{o} (porque {tq} está entre {w['ys']} y {w['ye']})"
    return sg.mk(ctx, q, ans, 'other', 'time_change', 'real_kg', [(pen, 1), (str(tq), 3)], style=0, sub_lang=sub_lang)
