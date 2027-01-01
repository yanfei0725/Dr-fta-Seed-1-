# -*- coding: utf-8 -*-
"""
SXPL-4D structured relation data generator (5% target content bucket).
Covers 6 abilities x 4 source families, with:
  - non-pure-template rendering (random graph topology + diverse surface realizations + real corpora extraction + manual scenario stories + real KG)
  - negative controls (non-conflicts, answerable counterparts) to prevent shortcut guessing
  - strict entity / scenario / DBpedia-hash partition separation between train and OOD evaluation
  - explicit AST relation cues aligned later by char offsets -> token offsets (classes 0..6)
AST class mapping (canonical, documented in manifest):
  0=实体关联 (entity association), 1=属性 (attribute), 2=因果 (causality), 3=时间 (time),
  4=条件 (condition), 5=从属 (subordination/hierarchy), 6=矛盾 (contradiction)
Flat special-token syntax (NO closing tags such as </u> exist in vocab!):
  <kg> context start; <sep> item/triple separator; <rel> relation separator inside triples;
  <time> before time expr; <cf> before conflicting statement; <u> before user question;
  <a> before response; <ans> before concise answer span; <end> end of structured answer.
"""
import os, re, json, csv, random, hashlib, ast, sys
from collections import defaultdict

RAW = r'K:\SXPL4D\data\raw'
rng = random.Random(20270101)

ABILITIES = ['time_change', 'compose_multi', 'conflict_detect', 'long_range_ref', 'merge_facts', 'uncertain_missing']
SOURCES = ['program', 'natural_extract', 'manual', 'real_kg']

# ---------------- Disjoint entity name pools ----------------
ZH_NAMES_TR = ['林岚','周远','沈知行','苏晚晴','顾承泽','唐雨桐','陆景行','许星河','韩沐阳','秦语嫣','方鹤鸣','白露微',
    '江临川','叶知秋','楚云帆','温以宁','霍峻熙','宋清欢','姜暮烟','傅斯年','程望舒','裴砚舟','夏栀言','萧北辞',
    '阮青禾','谢云深','孟繁星','秦墨白','纪云禾','邵景琛','喻安然','柳承宇','蓝心怡','欧文博','梅若雪','凌霄寒',
    '燕归宁','祁云舒','童嘉树','穆清歌','殷浩宇','常春藤','甘沛霖','费南星','倪夏末','屠岸贾','储望海','岑今歌']
EN_NAMES_TR = ['Elena Vargas','Marcus Lin','Clara Bennett','Julian Foster','Nadia Hassan','Owen Gallagher','Priya Raman',
    'Victor Hale','Sofia Lindqvist','Daniel Mercer','Hannah Kowalski','Lucas Moreau','Iris Nakamura','Tobias Richter',
    'Maya Castellanos','Ethan Whitaker','Amina Diallo','Rafael Mendes','Chloe Dubois','Nathan Brooks','Yuna Park',
    'Felix Wagner','Leila Farouk','Oscar Nilsson','Tessa Brennan','Arjun Mehta','Bianca Rossi','Caleb Turner',
    'Daphne Laurent','Elias Novak','Freya Holm','Gideon Moss','Helena Costa','Idris Kane','Juniper Shaw','Kieran Patel']
ZH_PLACES_TR = ['杭州','成都','西安','苏州','青岛','厦门','长沙','合肥','大连','昆明','宁波','无锡','珠海','福州','南昌','济南','洛阳','桂林','泉州','三亚']
EN_PLACES_TR = ['Berlin','Lyon','Osaka','Porto','Aarhus','Bergen','Tallinn','Bristol','Valencia','Gdansk','Utrecht','Leipzig','Lucerne','Galway','Naples','Malmo']
ZH_ORGS_TR = ['星云科技','远山研究所','北辰集团','澄光实验室','青云制造','沧浪物流','皓月传媒','启明医院','蓝湾港口','松柏基金会','锐驰汽车','灵犀半导体']
EN_ORGS_TR = ['Helios Labs','Northgate Systems','BluePeak Logistics','Aster Medical','Crestline Robotics','Vanguard Optics','Meridian Energy','Solstice Bio']

# Disjoint OOD-only pools (NEVER used in training generation)
ZH_NAMES_OOD = ['岑照野','蔺扶摇','晏清商','裴叙白','邬惊鸿','冷疏影','燕绥之','闻人棠','司空霁月','皇甫青梧','端木晚舟','轩辕听澜',
    '慕容云深','欧阳千雪','夏侯宁安','诸葛青灯','司徒南絮','令狐小满','赫连沉舟','拓跋灵犀','独孤雁回','尉迟枫眠','长孙霁风','完颜新月']
EN_NAMES_OOD = ['Xavier Quillon','Zora Bellwether','Quentin Nightingale','Ysolde Marchetti','Vesper Alvarado','Barnaby Thorne','Cressida Wexler',
    'Dorian Voss','Eleonora Quimby','Falco Zarate','Gwyneira Solace','Haldor Brannigan','Isolde Pemberton','Jorah Vinter','Kestrel Amaro','Lirien Delacroix']
ZH_PLACES_OOD = ['临汐市','望岘县','栖霞湾','鹤鸣岭','岚皋镇','汀兰港','紫微塬','青鸾谷','赤霞峪','白鹭洲']
EN_PLACES_OOD = ['Norwyn','Zellhaven','Quarrybridge','Vaelmont','Kestrel Bay','Drakenfjord','Briarholme','Solvaris']
ZH_ORGS_OOD = ['玄铁重工','琉璃光电','鲲鹏空天','青梧书院','赤霄研究院','白泽智库']
EN_ORGS_OOD = ['Quorinox Labs','Zephyrion Labs','Virelia Bio','Tarnhelm Foundry','Lumenveil Optics','Brontide Systems']

# DBpedia partition: hash(s_uri or s) % 10 == 9 -> OOD-only real entities; else train
def db_part(s):
    h = int(hashlib.md5(str(s).encode('utf-8')).hexdigest()[:8], 16) % 10
    return 'ood' if h == 9 else 'train'

def pick(r, lst):
    return r.choice(lst)

def yr_range(r, base=1970, span=40):
    y0 = r.randint(base, base + span)
    y1 = y0 + r.randint(3, 12)
    return y0, y1

# Build a structured sample record with uniform schema
def mk(ctx, q, a, lang, ability, source_kind, cues=None, expl='', style=0, pair_ctx=None, pair_q=None, sub_lang=None, extra_meta=None):
    cues = list(cues or [])
    # Format in diverse surface styles using ONLY existing flat special tokens
    if style == 0:
        # Natural narrative Q&A
        text = f"{ctx}\n问题：{q}\n回答：{expl + '。' if expl else ''}结论是：{a}。" if lang == 'zh' else f"{ctx}\nQuestion: {q}\nAnswer: {expl + '. ' if expl else ''}{a}."
        pair_full = None
    elif style == 1:
        # Special-token delimited turn
        text = f"<u>{ctx} <sep> {q}<a>{expl + ' <sep> ' if expl else ''}<ans>{a}<end>"
        pair_full = None
    elif style == 2 and pair_ctx is not None:
        # Structured KG + natural query mix (caller supplies kg_inline in ctx or we wrap)
        text = f"<kg>{ctx}<end>\n<u>{q}<a><ans>{a}<end>"
        pair_full = None
    else:
        # Half special-tokens, half plain with <time>/<cf>/<rel> annotations injected via cues later? Keep plain here:
        text = f"{ctx}\n{q}\n→ {a}" if lang == 'zh' else f"{ctx}\nQ: {q}\nA: {a}"
    if pair_ctx is not None:
        if style == 1:
            pair_text = f"<u>{pair_ctx} <sep> {(pair_q or q)}<a>{expl + ' <sep> ' if expl else ''}<ans>{a}<end>"
        elif style == 2:
            pair_text = f"<kg>{pair_ctx}<end>\n<u>{(pair_q or q)}<a><ans>{a}<end>"
        else:
            pair_text = f"{pair_ctx}\n{(pair_q or q)}\n→ {a}" if lang == 'zh' else f"{pair_ctx}\n{(pair_q or q)}\nA: {a}"
    else:
        # Default paraphrase for consistency loss: swap natural question lead-in only (same semantics)
        pair_text = text.replace('问题：', '问：', 1) if lang == 'zh' else text.replace('Question:', 'Q:', 1)
        if pair_text == text:
            pair_text = text.replace('回答：', '答：', 1) if lang == 'zh' else text.replace('Answer:', 'Ans:', 1)

    L = len(text)
    # sigma heuristic default refined by caller
    sigma = 0 if L < 420 else (1 if L < 1050 else 2)
    rec = {'text': text, 'pair_text': pair_text, 'lang': lang, 'sigma': sigma,
           'ability': ability, 'source_kind': source_kind, 'cues': cues,
           'prompt_full': build_prompt_only(ctx, q, lang, style, pair_ctx),
           'answer_text': a, 'expl_text': expl}
    if sub_lang:
        rec['sub_lang'] = sub_lang
    if extra_meta:
        rec['meta'] = extra_meta
    return rec

def build_prompt_only(ctx, q, lang, style, kg_ctx=None):
    # Prompt ends at <ans> so model generation starts directly with the concise answer!
    if style == 0:
        return f"{ctx}\n问题：{q}\n回答：结论是：" if lang == 'zh' else f"{ctx}\nQuestion: {q}\nAnswer:"
    elif style == 1:
        return f"<u>{ctx} <sep> {q}<a><ans>"
    elif style == 2:
        return f"<kg>{ctx}<end>\n<u>{q}<a><ans>"
    else:
        return f"{ctx}\n{q}\n→ " if lang == 'zh' else f"{ctx}\nQ: {q}\nA: "

# ---------------- S1: Programmatic stochastic graph generator ----------------
def gen_program(r, lang, ability, names, places, orgs, sigma_target=None, n_max=10**9):
    if lang == 'zh':
        style = r.choice([0, 1, 2, 3])
    else:
        style = r.choice([0, 1, 2, 3])

    if ability == 'time_change':
        e = pick(r, names)
        org_seq = r.sample(orgs, 3)
        y0, y1 = yr_range(r, 1975, 25)
        y2 = y1 + r.randint(3, 10)
        yn = y2 + r.randint(3, 10)
        dom = r.choice(['employer', 'city', 'role']) if lang == 'zh' else r.choice(['employer', 'city', 'role'])
        if dom == 'employer':
            vals = [f'{o}' for o in org_seq]
            rel_cn, rel_en = '任职单位', 'employer'
            rel_word_cn, rel_word_en = '任职于', 'works for'
        elif dom == 'city':
            vals = r.sample(places, 3)
            rel_cn, rel_en = '居住城市', 'residence'
            rel_word_cn, rel_word_en = '居住于', 'resides in'
        else:
            vals = ['助理研究员', '项目负责人', '实验室主任'] if lang == 'zh' else ['Research Associate', 'Project Lead', 'Lab Director']
            rel_cn, rel_en = '职位', 'job title'
            rel_word_cn, rel_word_en = '担任', 'serves as'
        # intervals: [y0,y1), [y1,y2), [y2,open)
        t_q_mode = r.randint(0, 2)
        if t_q_mode == 0:
            # value at strict interior year of segment k
            k = r.randint(0, 2)
            lo = [y0, y1, y2][k]
            hi = [y1, y2, yn][k]
            tq = r.randint(lo, hi - 1) if hi - 1 >= lo else lo
            ans = vals[k]
            if lang == 'zh':
                if dom == 'employer':
                    ctx = f"{e}的人事档案记载：<time> {y0}年至{y1}年，{e}在{vals[0]}任职；<time> {y1}年至{y2}年，{e}跳槽到{vals[1]}工作；<time> {y2}年起，{e}入职{vals[2]}至今。"
                elif dom == 'city':
                    ctx = f"{e}的居住档案记载：<time> {y0}年至{y1}年，{e}居住于{vals[0]}；<time> {y1}年至{y2}年，{e}迁居至{vals[1]}；<time> {y2}年起，{e}定居在{vals[2]}至今。"
                else:
                    ctx = f"{e}的任职履历记载：<time> {y0}年至{y1}年，{e}担任{vals[0]}；<time> {y1}年至{y2}年，{e}升任{vals[1]}；<time> {y2}年起，{e}出任{vals[2]}至今。"
                ctx2 = f"档案时间线如下：<sep> {e} <rel> {rel_cn} <sep> {y0}-{y1} <sep> {vals[0]} <sep> {y1}-{y2} <sep> {vals[1]} <sep> {y2}-至今 <sep> {vals[2]}"
                q = f"{e}在{tq}年的{rel_cn}是什么？"
                pair_ctx = f"根据时间线记录，{y0}到{y1}年间{e}对应的是{vals[0]}；从{y1}到{y2}年变为{vals[1]}；自{y2}年以后则为{vals[2]}。"
                pair_q = f"请问{tq}这一年{e}的{rel_cn}？"
            else:
                ctx = f"According to the personnel file of {e}, from {y0} to {y1} {e} {rel_word_en} {vals[0]}; from {y1} to {y2}, {e} moved to {vals[1]}; starting in {y2}, {e} joined {vals[2]} and has stayed there since." if dom == 'employer' else f"Records for {e} show: from {y0} to {y1}, residence was {vals[0]}; between {y1} and {y2}, residence was {vals[1]}; from {y2} onward, residence is {vals[2]}."
                ctx2 = f"Timeline: <sep> {e} <rel> {rel_en} <sep> {y0}-{y1} {vals[0]} <sep> {y1}-{y2} {vals[1]} <sep> {y2}-present {vals[2]}"
                q = f"What was {e}'s {rel_en} in {tq}?"
                pair_ctx = f"Timeline records list three periods for {e}: {vals[0]} during {y0}-{y1}, {vals[1]} during {y1}-{y2}, and {vals[2]} from {y2} to the present."
                pair_q = f"In the year {tq}, which {rel_en} applies to {e}?"
        elif t_q_mode == 1:
            # earliest vs latest comparison / number of changes
            k_changes = 2
            ans = (f"经历了两次变化：{vals[0]} → {vals[1]} → {vals[2]}，最新的是{vals[2]}" if lang == 'zh'
                   else f"Two changes: from {vals[0]} to {vals[1]}, then to {vals[2]} (the latest)")
            if lang == 'zh':
                ctx = f"<time> {y0}年{e}的{rel_cn}是{vals[0]}，<time> {y1}年变更为{vals[1]}，<time> {y2}年再次变更为{vals[2]}。"
                ctx2 = f"<kg>{e} <rel> {rel_cn} <sep> {vals[0]} <time> {y0} <sep> {vals[1]} <time> {y1} <sep> {vals[2]} <time> {y2}"
                q = f"从{y0}年到{y2}年，{e}的{rel_cn}发生了几次变化？最新值是什么？"
                pair_ctx = f"{y0}年记录为{vals[0]}，随后{y1}年更新成{vals[1]}，到了{y2}年又更新成{vals[2]}。"
                pair_q = f"{e}在{y0}至{y2}年间更换过几次{rel_cn}？现在这一项是什么？"
            else:
                ctx = f"Timeline: in {y0}, {e}'s {rel_en} was {vals[0]}; in {y1}, it changed to {vals[1]}; in {y2}, it changed again to {vals[2]}."
                ctx2 = f"<kg>{e} <rel> {rel_en} <sep> {y0} {vals[0]} <sep> {y1} {vals[1]} <sep> {y2} {vals[2]}"
                q = f"How many times did {e}'s {rel_en} change between {y0} and {y2}, and what is the latest value?"
                pair_ctx = f"Three dated entries exist for {e}: {vals[0]} ({y0}), {vals[1]} ({y1}), and {vals[2]} ({y2})."
                pair_q = f"Count the transitions in {e}'s {rel_en} from {y0} through {y2} and state the most recent one."
        else:
            # which years had a specific value / did value hold at year?
            target_v = r.choice(vals)
            idx_v = vals.index(target_v)
            lo = [y0, y1, y2][idx_v]
            hi = [y1, y2, yn][idx_v]
            tq = r.randint(lo, hi - 1) if hi - 1 >= lo else lo
            ans = '是' if target_v == vals[1] and y1 <= tq < y2 else ('是' if target_v == vals[0] and y0 <= tq < y1 else ('是' if target_v == vals[2] and tq >= y2 else '否'))
            if lang == 'zh':
                ctx = f"{e}的时间记录：<time> {y0}–{y1}年 {rel_cn}={vals[0]}；<time> {y1}–{y2}年 {rel_cn}={vals[1]}；<time> {y2}年以后 {rel_cn}={vals[2]}。"
                ctx2 = f"<kg>{e} <rel> {rel_cn} <sep> {vals[0]} <time> {y0}-{y1} <sep> {vals[1]} <time> {y1}-{y2} <sep> {vals[2]} <time> {y2}以后"
                q = f"{tq}年时，{e}的{rel_cn}是否等于{vals[1]}？"
                ans = '是' if y1 <= tq < y2 else f"否（{tq}年对应的{rel_cn}是{vals[2] if tq>=y2 else vals[0]}）"
                pair_ctx = f"时间分三段：第一段 {y0} 至 {y1} 为{vals[0]}，第二段 {y1} 至 {y2} 为{vals[1]}，第三段从 {y2} 起为{vals[2]}。"
                pair_q = f"判断{tq}年{e}的{rel_cn}是不是{vals[1]}。"
            else:
                ctx = f"Intervals for {e}: [{y0}, {y1}) -> {rel_en} = {vals[0]}; [{y1}, {y2}) -> {vals[1]}; [{y2}, present) -> {vals[2]}."
                ctx2 = f"<kg>{e} <rel> {rel_en} <sep> {y0}:{vals[0]} <sep> {y1}:{vals[1]} <sep> {y2}:{vals[2]}"
                q = f"Was {e}'s {rel_en} equal to {vals[1]} in {tq}?"
                cur_v = vals[2] if tq >= y2 else vals[0]
                ans = 'Yes' if y1 <= tq < y2 else f"No ({cur_v} applied in {tq})"
                pair_ctx = f"Three time segments are recorded: {vals[0]} over {y0}-{y1}, {vals[1]} over {y1}-{y2}, and {vals[2]} from {y2} onwards."
                pair_q = f"Check whether {vals[1]} was {e}'s {rel_en} during {tq}."
        cues = [(rel_cn if lang == 'zh' else rel_en, 1), (str(y0), 3), (str(y1), 3)]
        c = ctx2 if style == 2 else ctx
        s = mk(c, q if style != 2 else q, ans, lang, ability, 'program', cues, style=style, pair_ctx=(ctx2 if style == 2 else pair_ctx), pair_q=pair_q)
        return s

    if ability == 'compose_multi':
        # Multi-entity composition with explicit deductively sound chains
        people = r.sample(names, 4)
        p1, p2, p3, p4 = people
        kind = r.randint(0, 2)
        if kind == 0:
            # management chain: p1 manages p2, p2 manages p3 -> direct supervisor of p3's supervisor = p1
            org = pick(r, orgs)
            if lang == 'zh':
                c1 = f"在{org}的汇报体系中，{p1}直接管理{p2}，而{p2}直接管理{p3}（中间还隔着{p4}所在的平级部门，{p4}向{p1}平级汇报）。"
                c2 = f"<kg>{p1} <rel> 直接上级 <sep> {p2} <sep> {p2} <rel> 直接上级 <sep> {p3} <sep> {p4} <rel> 平级同事 <sep> {p2}"
                q = f"{p3}的直接上级的主管（即隔一级的上级）是谁？{p4}是不是{p3}的直接上级？"
                ans = f"{p1}；{p4}不是{p3}的直接上级（{p2}才是）"
                pc = f"{org}内部：{p2}向{p1}汇报，{p3}向{p2}汇报；另外{p4}与{p2}同级，不直接管辖{p3}。"
                pq = f"谁的下属是{p3}的直接上级？请给出{p3}的上级的上级姓名。"
            else:
                c1 = f"In {org}'s reporting chart, {p1} directly supervises {p2}, and {p2} directly supervises {p3}. Separately, {p4} is a peer of {p2} and does not supervise {p3}."
                c2 = f"<kg>{p1} <rel> direct_supervisor <sep> {p2} <sep> {p2} <rel> direct_supervisor <sep> {p3} <sep> {p4} <rel> peer_of <sep> {p2}"
                q = f"Who is the direct supervisor of {p3}'s direct supervisor, and is {p4} a direct supervisor of {p3}?"
                ans = f"{p1}; no, {p2} (not {p4}) is {p3}'s direct supervisor"
                pc = f"Org chart of {org}: {p3} reports to {p2}, {p2} reports to {p1}; {p4} is only a peer of {p2}."
                pq = f"Name the supervisor of {p3}'s supervisor and state whether {p4} supervises {p3} directly."
            cues = [(p1, 0), (p2, 0), (p3, 0)]
            c = c2 if style == 2 else c1
            return mk(c, pq if style == 2 else q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc, pair_q=pq)
        elif kind == 1:
            # location chain: A located in B, B located in C -> A in B which is in C -> A is within C's region
            pA, pB, pC = r.sample(places, 3)
            lab = pick(r, names)
            if lang == 'zh':
                c1 = f"{lab}位于{pA}高新区；{pA}是{pB}下辖的行政区；而{pB}地处{pC}都会圈内（{pC}是省级直辖市或副省级核心城市）。"
                c2 = f"<kg>{lab} <rel> 位于 <sep> {pA} <sep> {pA} <rel> 属于 <sep> {pB} <sep> {pB} <rel> 位于 <sep> {pC}"
                q = f"从行政区划隶属链看，{lab}先位于哪个行政区{pA}所在的上级城市{pB}？它是否直接挂在{pC}下面而不经过{pB}？"
                ans = f"上级城市是{pB}（链路：{lab}→{pA}→{pB}→{pC}）；不是直接挂在{pC}下，中间隔着{pA}"
                pc = f"{lab}坐落在{pA}；行政归属上，{pA}归{pB}管辖，而{pB}本身位于{pC}都会圈内。"
                pq = f"{lab}所在园区{pA}归哪座城市管辖？这座城市的上级都会圈又是哪里？"
                # make first q answer exact and unambiguous
                q = f"{pA}的上级管辖城市是哪一座？{lab}所在的{pA}是不是直接隶属于{pC}？"
                ans = f"{pB}；不是，{pA}隶属于{pB}"
            else:
                c1 = f"{lab} is situated in {pA} Science Park. {pA} is a district administered by {pB}, and {pB} lies inside the {pC} metropolitan region."
                c2 = f"<kg>{lab} <rel> located_in <sep> {pA} <sep> {pA} <rel> part_of <sep> {pB} <sep> {pB} <rel> located_in <sep> {pC}"
                q = f"Which city administers {pA}, and is {pA} directly part of {pC} without {pB} in between?"
                ans = f"{pB}; no, {pA} belongs to {pB}"
                pc = f"{lab} sits in {pA}; administratively {pA} is governed by {pB}, while {pB} lies in the {pC} metropolitan area."
                pq = f"Which governing city sits directly above {pA} in the hierarchy?"
            cues = [(pA, 0), (pB, 5), (pC, 5)]
            c = c2 if style == 2 else c1
            return mk(c, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc, pair_q=pq)
        else:
            # supply/use chain with negation distractor
            prod = r.choice(['光纤传感器', '电池模组', '液压阀门', '图像芯片', '精密轴承']) if lang == 'zh' else r.choice(['optical sensor', 'battery module', 'hydraulic valve', 'vision chip', 'precision bearing'])
            a1, a2, a3 = r.sample(orgs, 3)
            if lang == 'zh':
                c1 = f"{a1}向{a2}供应{prod}；{a2}把{prod}组装进整机后交给{a3}集成测试；{a1}并不直接向{a3}供货。"
                c2 = f"<kg>{a1} <rel> 供应 <sep> {prod} <sep> {a2} <sep> {a2} <rel> 供货给 <sep> {a3} <sep> {a1} <rel> 不直接供货给 <sep> {a3}"
                q = f"{a3}用到的{prod}最初由哪家供应商制造？{a3}的{prod}能绕开{a2}直接来自{a1}吗（按给定供应链路）？"
                ans = f"最初由{a1}制造；按给定链路不能绕开{a2}，因为{a1}只供货给{a2}，再由{a2}交给{a3}"
                pc = f"物料流向为：{a1} → ({prod}) → {a2} → (整机) → {a3}。图中没有{a1}到{a3}的直达边。"
                pq = f"沿物料图追溯，{a3}接收的{prod}源头厂商是谁？是否存在{a1}直达{a3}的边？"
            else:
                c1 = f"{a1} supplies {prod} to {a2}; {a2} integrates them into assemblies and ships the assemblies to {a3}. {a1} has no direct shipping edge to {a3}."
                c2 = f"<kg>{a1} <rel> supplies <sep> {prod} <sep> {a2} <sep> {a2} <rel> ships_to <sep> {a3} <sep> {a1} <rel> no_direct_edge_to <sep> {a3}"
                q = f"Who originally manufactures the {prod} used by {a3}, and does {a1} ship directly to {a3} according to the graph?"
                ans = f"{a1} manufactures it originally; no direct shipping from {a1} to {a3} ({a2} is the intermediate node)"
                pc = f"Material flow: {a1} --({prod})--> {a2} --(assemblies)--> {a3}, with no edge directly from {a1} to {a3}."
                pq = f"Trace back {prod} along the directed supply edges: which node is the source for {a3}, and is there a direct {a1}→{a3} edge?"
            cues = [(prod, 0), (a1, 0), (a2, 5)]
            c = c2 if style == 2 else c1
            return mk(c, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc, pair_q=pq)

    if ability == 'conflict_detect':
        e = pick(r, names)
        p1, p2 = r.sample(places, 2)
        o1, o2 = r.sample(orgs, 2)
        conflict = r.random() < 0.5  # 50% non-conflict negative control!
        subj_kind = r.choice(['city', 'employer'])
        is_conf = conflict
        if subj_kind == 'city':
            valA, valB = (p1, p2) if is_conf else (p1, p1)
            tA, tB = 2021, 2021
            attr_cn, attr_en = '常驻城市', 'home city'
        else:
            valA, valB = (o1, o2) if is_conf else (o1, o1)
            tA, tB = 2020, 2020
            attr_cn, attr_en = '工作单位', 'employer'
        # Make non-conflict branch sometimes differ only in year (explicitly compatible sequential, or overlapping non-overlapping times)
        diff_year = (not is_conf) and (r.random() < 0.5)
        if diff_year:
            tB = tA + r.choice([-4, 3, 5])
            valB = p2 if subj_kind == 'city' else o2
        if lang == 'zh':
            sA = f"档案甲记载：{e}在{tA}年的{attr_cn}是{valA}。"
            sB = f"档案乙却写道：{e}在{tB}年的{attr_cn}是{valB}。"
            if diff_year:
                ctx = f"{sA}<cf> {sB}（注：两份档案记录的是不同年份的状态）。"
                q = f"这两份档案关于{e}的记录是否构成事实矛盾？"
                ans = f"不构成矛盾：两者描述的是不同时间（{tA}年与{tB}年），属性随时间可以合理变化，并未断言同一时刻状态互斥"
            elif is_conf:
                ctx = f"{sA}<cf> {sB}（补充规则：{attr_cn}在单一给定年份只能有一个唯一值，两份档案被声明均声称自己的{tA}年记录为真）。"
                q = f"{sA}与{sB}能否同时为真？矛盾涉及什么属性？"
                ans = f"存在矛盾，不能同时为真：同一主体{e}在{tA}年的同一属性“{attr_cn}”同时被断言为“{valA}”和“{valB}”（互斥值）"
            else:
                # same year, same value -> consistent (negative control)
                ctx = f"{sA}另一份独立核验报告也确认：{e}在{tB}年的{attr_cn}为{valB}。"
                q = f"这两段陈述之间有没有事实冲突？"
                ans = f"没有矛盾：两份记录都指向同一主体{e}在{tB}年的{attr_cn}={valB}，内容一致"
            ctx2 = f"{e} <rel> {attr_cn} <sep> {valA} <time> {tA} <sep> {e} <rel> {attr_cn} <sep> {valB} <time> {tB}" + (' <sep> 同一属性同年唯一' if (is_conf and not diff_year) else ' <sep> 记录时间不同')
            pair_ctx = (f"第一份材料说{e}于{tA}年{attr_cn}为{valA}，第二份材料说{tB}年{attr_cn}为{valB}。"
                        + (f"注意规则要求{e}在某一年的{attr_cn}唯一确定。" if (is_conf and not diff_year) else "两条记录年份不同。"))
        else:
            attr_en2 = attr_en
            sA = f"Record A states that {e}'s {attr_en2} in {tA} is {valA}."
            sB = f"Record B states that {e}'s {attr_en2} in {tB} is {valB}."
            if diff_year:
                ctx = f"{sA} <cf> {sB} (Note: the two records refer to different calendar years.)"
                q = f"Do these two statements contradict each other?"
                ans = f"No contradiction: they describe different years ({tA} vs {tB}), so a change over time is fully consistent"
            elif is_conf:
                ctx = f"{sA} <cf> {sB} (Assumption: each person has a single unique {attr_en2} in any given year, and both sources claim their {tA} statement is true.)"
                q = f"Can both statements hold simultaneously, and if not, what attribute is in conflict?"
                ans = f"Contradiction: both cannot be true; for subject {e} in {tA}, attribute '{attr_en2}' is assigned mutually exclusive values {valA} and {valB}"
            else:
                ctx = f"{sA} An independent audit also confirms that {e}'s {attr_en2} in {tB} is {valB}."
                q = f"Is there any factual conflict between these two statements?"
                ans = f"No conflict: both assign {valB} to the same {attr_en2} attribute of {e} for year {tB}"
            ctx2 = f"{e} <rel> {attr_en} <sep> {valA} <time> {tA} <sep> {e} <rel> {attr_en} <sep> {valB} <time> {tB}" + (' <sep> unique_per_year' if (is_conf and not diff_year) else ' <sep> different_years')
            pair_ctx = (f"Source one assigns {valA} as {e}'s {attr_en} for {tA}; source two assigns {valB} for {tB}. "
                        + (f"A rule states {attr_en} is unique per year." if (is_conf and not diff_year) else "The timestamps differ."))
        cues = [(attr_cn if lang == 'zh' else attr_en, 1), ('<cf>', 6), (str(tA), 3), ('矛盾', 6) if lang == 'zh' else ('Contradiction', 6)]
        if not is_conf and not diff_year:
            cues = [c for c in cues if c[0] not in ('<cf>', '矛盾', 'Contradiction')]
        c = ctx2 if style == 2 else ctx
        return mk(c, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pair_ctx, pair_q=q)

    if ability == 'long_range_ref':
        proj = r.choice(['蓝鲸', '曙光', '苍穹', '远帆', '磐石', '天工', '星轨']) + '计划' if lang == 'zh' else r.choice(['BlueWhale', 'DawnStar', 'SkyVault', 'IronPeak', 'Helios']) + ' Program'
        lead = pick(r, names)
        decoy_leads = r.sample([n for n in names if n != lead], 12)
        # Build intervening unrelated mini-events referencing decoys (so naive last-name heuristic fails!)
        n_fill = {'zh': 4, 'en': 4}
        if sigma_target == 0 or (sigma_target is None and style == 0):
            k_fill = r.randint(3, 6)
        elif sigma_target == 1:
            k_fill = r.randint(10, 20)
        else:
            k_fill = r.randint(28, 48)
        # Always include decoy project leads so answer isn't just "any name in context"
        fillers_zh = []
        fillers_en = []
        for i in range(k_fill):
            d = decoy_leads[i % len(decoy_leads)]
            subproj = r.choice(['青禾', '长风', '砾石', '微光', '溪流', '松涛', '磐石']) + str(100 + i)
            city_d = pick(r, places)
            fillers_zh.append(f"同期的{subproj}子课题由{d}负责日常考勤，办公地点在{city_d}，该子课题与主项目的预算互不通用（记录编号{i+1}）。")
            fillers_en.append(f"Side task {subproj} (record #{i+1}) was administered for attendance by {d} in {city_d}; its petty budget was separate from the main program.")
        r.shuffle(fillers_zh) if r.random() < 0.3 else None
        # Ensure late decoy event right before question mentions a different person
        d_last = decoy_leads[-1]
        pronouns = ['她', '他'] if lang == 'zh' else (['she'] if rng.random() < 0.5 else ['he'])
        pro = pronouns[0]
        if lang == 'zh':
            open_s = f"在{proj}立项文件的首页明确写着：本项目的唯一技术负责人是{lead}（其余出现的名字均为外围行政协助人员，不具备技术负责人身份）。"
            close_s = f"最终验收会上，主持人指着白板说：“{pro}就是当初被正式任命为{proj}唯一技术负责人的那个人。”随后补充了一条无关通知：{d_last}当天只负责会议室门禁登记。"
            q = f"这句话里“{pro}”（即被正式任命为{proj}唯一技术负责人的人）具体指谁？"
            ans = lead
            pair_ctx = open_s + ''.join(fillers_zh) + f"最后主持人强调，那个唯一技术负责人正是开篇任命文件里指定的姓名，{pro}即指该人。"
        else:
            pro = 'the person'
            open_s = f"On page one of the {proj} charter, it is explicitly stated: the sole technical lead of this program is {lead} (all other names mentioned later belong to administrative staff without technical-lead authority)."
            close_s = f"At the final review meeting, the chair pointed to the whiteboard and said: '{pro} is the person formally appointed as the sole technical lead of {proj}.' Separately, {d_last} only handled door access registration that day."
            q = f"Who exactly does \"{pro}\" (the formally appointed sole technical lead of {proj}) refer to?"
            ans = lead
            pair_ctx = open_s + ' '.join(fillers_en) + f" The closing note confirms {pro} denotes the single officially appointed lead from the charter."
        text_ctx = open_s + ''.join(fillers_zh if lang == 'zh' else fillers_en) + close_s
        # Replace close_s pronoun by '他/她' consistently (Chinese doesn't gender-mark writing; pick 她 or 其 consistently -> use '此人' or '她')
        if lang == 'zh':
            pro = r.choice(['此人', '这位负责人'])
            close_s = f"最终验收会上，主持人总结道：“{pro}正是当初立项文件首页正式任命的{proj}唯一技术负责人。”"
            text_ctx = open_s + ''.join(fillers_zh) + close_s
            q = f"句中“{pro}”所指的{proj}唯一技术负责人是谁？"
            ans = lead
            pair_ctx = open_s + ''.join(fillers_zh) + f"总结时主持人重申，{pro}就是首页文件里指定的那位负责人。"
        cues = [(lead, 0), (pro, 0), (proj, 0)]
        s = mk(text_ctx, q, ans, lang, ability, 'program', cues, style=(1 if k_fill >= 10 else style), pair_ctx=pair_ctx)
        s['sigma'] = 0 if k_fill <= 6 else (1 if k_fill <= 22 else 2)
        # Update prompt_full to match adjusted style
        st = s['text'].split('\n')
        # Rebuild clean prompt_full based on style
        s['prompt_full'] = (f"<u>{text_ctx} <sep> {q}<a><ans>" if s['sigma'] > 0 else
                            (f"{text_ctx}\n问题：{q}\n回答：结论是：" if lang == 'zh' else f"{text_ctx}\nQuestion: {q}\nAnswer:"))
        return s

    if ability == 'merge_facts':
        # Forward chaining with explicit rules + observed facts (sound modus ponens chains)
        chain_type = r.randint(0, 2)
        if chain_type == 0:
            # Industrial process threshold chain
            temp = r.randint(75, 130)
            th = 80
            valve_closed = r.choice([True, False])
            if not valve_closed:
                # set temp clearly and ask about valve? To keep ground truth deterministic, make observation satisfy both conditions:
                valve_closed = True
            obs_v = r.choice([True, False]) if style == 3 else valve_closed
            if style == 3:
                # mixture of positive/negative chains
                valve_closed = obs_v
            if lang == 'zh':
                c1 = f"安全规程R1规定：若炉温超过{th}°C且泄压副阀V2处于关闭状态，则主压力腔压力会快速上升。规程R2进一步规定：主压力腔压力快速上升将直接导致顶部安全阀开启。当前传感器读数显示炉温为{temp}°C，巡检日志确认V2当前状态为{'关闭' if valve_closed else '开启'}。"
                c2 = f"<kg>规则R1 <rel> 条件 <sep> 炉温>{th}°C 且 V2关闭 <sep> 结论 <sep> 压力上升 <sep> 规则R2 <rel> 因果 <sep> 压力上升 <sep> 结果 <sep> 安全阀开启 <sep> 观测 <time> 当前 <sep> 炉温={temp}°C，V2={'关闭' if valve_closed else '开启'}"
                q = f"根据R1和R2合并推导，当前顶部安全阀是否会开启？"
                ans = ('会开启：炉温' + str(temp) + f"°C超过{th}°C且V2关闭，由R1推出压力上升，再由R2推出安全阀开启") if valve_closed else (f"不会由该链路触发开启：虽然炉温{temp}°C超过{th}°C，但V2当前为开启状态，R1所需“V2关闭”条件不满足，无法推出压力上升和安全阀开启")
                pc = f"手册写明两条因果规则：(1) 温度高于{th}°C 并且 副阀V2关闭 ⇒ 主腔压力上升；(2) 主腔压力上升 ⇒ 顶部安全阀启动。现场仪表显示温度={temp}°C，V2={'关闭' if valve_closed else '开启'}。"
            else:
                c1 = f"Safety rule R1 states: if furnace temperature exceeds {th}°C and relief valve V2 is closed, main-chamber pressure rises sharply. Rule R2 states: a sharp rise in main-chamber pressure directly causes the top safety valve to open. Current sensor reading: furnace temperature is {temp}°C; inspection log confirms V2 is currently {'closed' if valve_closed else 'open'}."
                c2 = f"<kg>R1 <rel> condition <sep> temp>{th} AND V2_closed <sep> implies <sep> pressure_rise <sep> R2 <rel> cause <sep> pressure_rise <sep> implies <sep> safety_valve_opens <sep> obs <time> now <sep> temp={temp}, V2={'closed' if valve_closed else 'open'}"
                q = f"By combining R1 and R2, will the top safety valve open right now?"
                ans = (f"Yes: temperature {temp}°C exceeds {th}°C and V2 is closed, so R1 gives pressure rise and R2 gives valve opening") if valve_closed else (f"No trigger via this chain: temperature exceeds {th}°C, but V2 is open so R1's conjunction condition fails and pressure rise is not entailed")
                pc = f"Two rules apply: (1) temp > {th}°C AND valve V2 closed implies pressure increase; (2) pressure increase implies top safety valve opens. Observed now: temp = {temp}°C and V2 is {'closed' if valve_closed else 'open'}."
            cues = [('若' if lang == 'zh' else 'if', 4), ('导致' if lang == 'zh' else 'causes', 2), ('条件' if lang == 'zh' else 'condition', 4), ('因果' if lang == 'zh' else 'cause', 2)]
            c = c2 if style == 2 else c1
            return mk(c, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc)
        elif chain_type == 1:
            # Spatial administrative rule chain
            org = pick(r, orgs)
            city = pick(r, places)
            lang_c = pick(r, ['汉语普通话', '英语', '法语', '德语']) if lang == 'zh' else r.choice(['French', 'English', 'German', 'Dutch', 'Portuguese'])
            if lang == 'zh':
                c1 = f"园区管理条例第3条规定：凡注册在{city}市高新区的机构，其对外官方文书必须使用{city}园区指定的通用工作语言。补充名录显示，{city}高新区的通用工作语言为{lang_c}。另外，{org}的注册地址确实在{city}市高新区（{org}另外在海外还有一个未说明语言的办事处）。"
                q = f"{org}在该市高新区的机构其官方文书应使用哪种语言？其海外未说明办事处的情况能否一并确定？"
                ans = f"高新区机构官方文书使用{lang_c}；海外办事处的语言不能据此确定（不在规则适用范围内）"
                pc = f"规则：注册于{city}高新区的机构 → 官方文书使用园区通用工作语言；已知园区工作语言是{lang_c}，且{org}注册在该高新区。海外办事处不在该规则域内。"
            else:
                c1 = f"Park regulation #3 states: every institution registered inside the {city} High-Tech Zone must use the zone's designated working language for official documents. The registry lists {lang_c} as the working language of the {city} High-Tech Zone. {org} is registered in this zone (it also has an overseas branch whose language is not stated)."
                q = f"Which language must {org}'s zone-registered institution use for official documents, and can we also determine its overseas branch's language?"
                ans = f"{lang_c} for the zone-registered institution's official documents; the overseas branch's language cannot be determined from these facts"
                pc = f"Rule: registered in {city} High-Tech Zone => official documents use the zone working language ({lang_c}). {org} is registered in this zone; an overseas branch is outside this domain."
            cues = [('规定' if lang == 'zh' else 'must', 4), ('语言' if lang == 'zh' else 'language', 1)]
            return mk(c1, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc)
        else:
            # 3-hop causal chain with intervening decoy chain
            cA = r.choice(['冷却泵故障', '网络路由环路', '原料湿度超标', '轴承润滑不足']) if lang == 'zh' else r.choice(['coolant pump failure', 'routing loop', 'excess raw-material humidity', 'insufficient bearing lubrication'])
            cB = r.choice(['主轴温度升高', '数据包重复转发', '混合物料结块', '摩擦阻力增大']) if lang == 'zh' else r.choice(['spindle temperature rise', 'duplicate packet forwarding', 'material clumping', 'increased friction'])
            cC = r.choice(['过热保护停机', '链路带宽耗尽', '喂料管道堵塞', '电机能耗飙升']) if lang == 'zh' else r.choice(['overheat shutdown', 'link bandwidth exhaustion', 'feed pipe blockage', 'motor power surge'])
            decA, decB = r.choice(['环境照明调暗', '办公室空调调高一度', '门卫更换班次']) if lang == 'zh' else r.choice(['dimmed corridor lights', 'office AC raised by one degree', 'security shift change'])
            if lang == 'zh':
                ctx = f"设备故障树记录：{cA}会导致{cB}，而{cB}又是{cC}的直接诱因。同一份日志还记载了无关事件“{decA}”。现场监测确认当前已经发生了“{cA}”，并且故障树中上述两条因果边在当前工况下均有效。"
                q = f"合并两条因果边推导，当前若按故障树演化，最终会触发什么后果？该后果是由哪条中间环节传导的？"
                ans = f"会触发{cC}；传导路径为：{cA} → {cB} → {cC}（中间环节是{cB}，与“{decA}”无关）"
                pc = f"已知因果链：{cA} ⇒ {cB} ⇒ {cC}；干扰信息“{decA}”不在因果链上。现已观测到起点事件{cA}发生。"
            else:
                ctx = f"Failure-tree notes: {cA} causes {cB}, and {cB} is a direct cause of {cC}. The same log also mentions an unrelated event: '{decA}'. Monitoring confirms that {cA} is currently occurring, and both causal links hold under present conditions."
                q = f"Combining the two causal edges, what downstream outcome follows, and through which intermediate mechanism?"
                ans = f"{cC} will be triggered via {cA} → {cB} → {cC} (intermediate link: {cB}; '{decA}' is irrelevant)"
                pc = f"Causal chain given: {cA} => {cB} => {cC}. Irrelevant note: {decA}. It is observed that {cA} has occurred."
            cues = [('导致' if lang == 'zh' else 'causes', 2), ('直接诱因' if lang == 'zh' else 'direct cause', 2)]
            return mk(ctx, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc)

    # ability == 'uncertain_missing'
    a1, a2, a3 = r.sample(names, 3)
    r1 = r.choice(['雇佣', '借贷', '亲属', '合作持股', '担保']) if lang == 'zh' else r.choice(['employment', 'loan/debt', 'family', 'co-ownership', 'guarantee'])
    answerable = r.random() < 0.45  # 45% answerable positive controls, 55% genuinely missing
    if lang == 'zh':
        base = f"{a1}与{a2}签订了为期三年的软件外包合同；{a2}的老板是{a3}（{a3}持股80%，{a2}持股20%给{a1}作为期权池——注：此处仅说明{a2}公司内部股权，未提{a1}与{a3}之间的直接{ r1 if r1 not in ('合作持股',) else '私人借贷' }关系）。"
        # Clean base to avoid accidental giveaway for missing:
        if answerable:
            ctx = f"{a3}与{a1}于去年签署了一份50万元的个人借款协议（明确写明借款人是{a1}，出借人是{a3}）。背景补充：{a1}同时在{a2}公司担任产品经理，{a2}公司的法人代表也是{a3}。"
            q = f"{a1}与{a3}之间是否存在个人借贷关系？具体方向是什么？"
            ans = f"存在：{a1}是借款人（欠款方），{a3}是出借人（债权方），依据双方签署的个人借款协议"
        else:
            ctx = f"{a1}与{a2}签订了软件外包合同；{a3}是{a2}公司的法定代表人，也是{a2}持股60%的大股东。材料里多次提到{a1}和{a3}在同一场行业会议上发言，但没有写{a1}与{a3}个人之间是否签订过{r1}协议或存在私人{r1}关系。"
            q = f"仅根据以上材料，{a1}与{a3}个人之间的“{r1}”关系能否确定？"
            ans = f"尚不能确定：材料只说明{a1}与{a2}的合同关系以及{a3}在{a2}的身份，缺少{a1}与{a3}之间直接{r1}关系的证据，不能凭间接关联推断"
        pc = (f"明确证据：{a3}借钱给{a1}并签了借款协议（{a1}借入，{a3}借出）。其余背景：{a1}在{a2}任职，{a2}法人代表为{a3}。" if answerable else
              f"材料只给出：{a1}给{a2}做外包；{a3}是{a2}的法人代表和大股东；二人曾在同一会议发言。没有提及{a1}和{a3}私下有无{r1}往来。")
        cues = [(r1, 0), ('尚不能确定' if not answerable else '借款协议', 4)]
        # simpler clean cues:
        cues = [(r1, 0), ('借款协议', 4)] if answerable else [(r1, 0), ('不能确定', 4)]
        return mk(ctx, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc)

    # English uncertain_missing
    rel = r.choice(['loan', 'kinship', 'equity ownership', 'personal guarantee'])
    if answerable:
        ctx = f"{a3} lent $40,000 directly to {a1} under a signed personal loan agreement naming {a1} as borrower and {a3} as lender. As background, {a1} also works as a product manager at {a2}, where {a3} serves as CEO."
        q = f"Is there a direct personal loan relationship between {a1} and {a3}, and in which direction?"
        ans = f"Yes: {a1} is the borrower (owes money) and {a3} is the lender (creditor), per their signed personal loan agreement"
        pc = f"A signed contract states that {a3} is lender and {a1} is borrower of a $40,000 personal loan. Separately, {a1} works at {a2} where {a3} is CEO."
        cues = [(rel if rel != 'kinship' else 'loan', 0), ('loan agreement', 4)]
    else:
        ctx = f"{a1} signed a software outsourcing contract with {a2}. {a3} is the legal representative and 60% shareholder of {a2}. The report notes that {a1} and {a3} both spoke at the same industry conference, but says nothing about any direct personal {rel} agreement between {a1} and {a3}."
        q = f"Based only on the text, can we determine a direct personal {rel} relationship between {a1} and {a3}?"
        ans = f"Cannot be determined: the text only gives {a1}-to-{a2} and {a3}-to-{a2} links, and lacks evidence of a direct {rel} relation between {a1} and {a3}"
        pc = f"Given facts: {a1} works with {a2}; {a3} owns part of {a2}; both attended one conference. There is no statement of any personal {rel} link between {a1} and {a3}."
        cues = [(rel, 0), ('Cannot be determined', 4), ('lacks', 4)]
    return mk(ctx, q, ans, lang, ability, 'program', cues, style=style, pair_ctx=pc)
