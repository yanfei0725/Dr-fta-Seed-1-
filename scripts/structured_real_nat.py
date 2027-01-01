# -*- coding: utf-8 -*-
"""
S2 (natural text extraction) and S4 (real knowledge data) for SXPL-4D structured relation bucket.
Sources:
  - S2: local Wikipedia zh/en (via ModelScope AI-ModelScope/wikipedia parquet shards), Firefly NLI real labels,
        Chinese/English Gutenberg narrative excerpts, DBpedia free-text labels for triple-context narratives.
  - S4: DBpedia SPARQL real triples (24,000 + 784 founder), Wikidata time-qualified triples (wd_triples_labeled)
        and claims_extracted qualifiers with qid_labels, MuSR real reasoning narratives (object_placements,
        murder_mystery, team_allocation — explicitly labeled as reasoning datasets, never mislabeled as KG).
"""
import os, re, json, csv, sys, random
from collections import defaultdict

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
import pyarrow.parquet as pq
import structured_gen as sg

RAW = sg.RAW

PRED_INFO = {
    'almaMater': ('毕业院校', 'alma mater', 1),
    'author': ('作者', 'author', 0),
    'birthPlace': ('出生地', 'birthplace', 1),
    'capital': ('首都/首府', 'capital', 1),
    'composer': ('作曲者', 'composer', 0),
    'country': ('所属国家', 'country', 5),
    'currency': ('使用货币', 'currency', 1),
    'deathPlace': ('逝世地点', 'place of death', 1),
    'director': ('导演', 'director', 0),
    'founder': ('创始人', 'founder', 0),
    'genre': ('体裁类型', 'genre', 1),
    'industry': ('所属行业', 'industry', 5),
    'location': ('所在地', 'location', 1),
    'nationality': ('国籍', 'nationality', 1),
    'officialLanguage': ('官方语言', 'official language', 1),
    'owner': ('所有者', 'owner', 5),
    'parentCompany': ('母公司', 'parent company', 5),
    'publisher': ('出版方', 'publisher', 0),
    'spouse': ('配偶', 'spouse', 0),
    'writer': ('作者/编剧', 'writer', 0),
}

WD_PROP_CN = {
    'P69': ('毕业于', 'educated at', 1), 'P26': ('的配偶是', 'spouse of', 0),
    'P463': ('所属组织', 'member of', 5), 'P31': ('的实例类型是', 'instance of', 1),
    'P106': ('的职业是', 'occupation', 1), 'P1412': ('使用语言', 'languages spoken', 1),
    'P19': ('出生地是', 'place of birth', 1), 'P40': ('的子女包括', 'child of', 0),
    'P937': ('工作地点在', 'work location', 1), 'P27': ('国籍是', 'country of citizenship', 5),
    'P20': ('逝世地点是', 'place of death', 1), 'P108': ('的雇主是', 'employer', 5),
}

def clean_ent(s, maxlen=42):
    s = re.sub(r'\s+', ' ', str(s or '')).strip()
    s = s.strip('.,;:"“”‘’()[]{} ')
    if len(s) < 2 or len(s) > maxlen:
        return None
    if re.match(r'^\d+$', s):
        return None
    return s

def clean_triples():
    out = []
    d = os.path.join(RAW, 'structured_real', 'dbpedia_sparql')
    for prop in sorted(PRED_INFO.keys()):
        p = os.path.join(d, f'{prop}_full.jsonl')
        if not os.path.exists(p):
            continue
        seen_uri = set()
        for line in open(p, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            s = clean_ent(r.get('s'))
            o = clean_ent(r.get('o'))
            if not s or not o or s.lower() == o.lower():
                continue
            key = (r.get('s_uri', s), r.get('o_uri', o))
            if key in seen_uri:
                continue
            seen_uri.add(key)
            out.append({'s': s, 'r': prop, 'o': o, 's_uri': r.get('s_uri', ''), 'o_uri': r.get('o_uri', ''), 'part': sg.db_part(r.get('s_uri', s))})
    # founder extra file if distinct schema
    fp = os.path.join(d, 'company_founder.jsonl')
    if os.path.exists(fp):
        for line in open(fp, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            s = clean_ent(r.get('s'))
            o = clean_ent(r.get('o'))
            if s and o and s.lower() != o.lower():
                out.append({'s': s, 'r': 'founder', 'o': o, 's_uri': r.get('s_uri', s), 'o_uri': r.get('o_uri', o), 'part': sg.db_part(r.get('s_uri', s))})
    return out

def load_nli_pool(max_items=26000):
    p = os.path.join(RAW, 'dialogue', 'modelscope', 'AI-ModelScope__Firefly-train-1.1M', 'firefly-train-1.1M.jsonl')
    pos, neg = [], []
    with open(p, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if len(pos) >= max_items // 3 and len(neg) >= max_items * 2 // 3:
                break
            if i > 650000 and (len(pos) < 2500 or len(neg) < 6000):
                pass
            if i > 800000:
                break
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get('kind') != 'NLI':
                continue
            inp = d.get('input', '')
            tgt = str(d.get('target', '')).strip()
            m = re.search(r'前提[:：]\s*(.+?)\s*\n?假设[:：]\s*(.+?)(?:\n|$)', inp, flags=re.S)
            if not m:
                continue
            prem = re.sub(r'\s+', ' ', m.group(1)).strip()
            hyp = re.sub(r'\s+', ' ', m.group(2)).strip()
            prem = re.sub(r'\s*选项[:：].*$', '', prem)
            hyp = re.sub(r'\s*选项[:：].*$', '', hyp)
            prem = re.sub(r'\s*两者是什么关系.*$', '', prem)
            hyp = re.sub(r'\s*两者是什么关系.*$', '', hyp)
            if len(prem) < 8 or len(hyp) < 6 or len(prem) > 220 or len(hyp) > 180:
                continue
            if tgt == '矛盾' and len(pos) < max_items // 3:
                pos.append((prem, hyp, tgt))
            elif tgt in ('蕴含', '中立') and len(neg) < max_items * 2 // 3:
                neg.append((prem, hyp, tgt))
    return {'contradict': pos, 'noncontradict': neg}

def load_wiki_and_prose_pools():
    """Extract real relation triples, multi-year sentences, long-range entity paragraphs, causal sentences from local Wikipedia & books."""
    zh_triples, en_triples = [], []
    zh_multiyear, en_multiyear = [], []
    zh_longref, en_longref = [], []
    zh_causal, en_causal = [], []
    zh_sent_bank, en_sent_bank = [], []

    # Regexes (high-precision natural relation patterns)
    zh_pats = [
        (re.compile(r'([\u4e00-\u9fff]{2,8})毕业于([\u4e00-\u9fff]{2,15}(?:大学|学院))'), 'alma', 1),
        (re.compile(r'([\u4e00-\u9fff]{2,8})(?:出生于|生于)([\u4e00-\u9fff]{2,10})'), 'birth', 1),
        (re.compile(r'([\u4e00-\u9fff]{2,12})位于([\u4e00-\u9fff]{2,12})'), 'loc', 1),
        (re.compile(r'([\u4e00-\u9fff]{2,10})属于([\u4e00-\u9fff]{2,12})'), 'belong', 5),
        (re.compile(r'([\u4e00-\u9fff]{2,8})曾任([\u4e00-\u9fff]{2,14})'), 'role', 1),
        (re.compile(r'([\u4e00-\u9fff]{2,8})担任([\u4e00-\u9fff]{2,14})'), 'role', 1),
    ]
    en_pat = re.compile(r'\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2})\s+(was born in|is located in|graduated from|served as|was directed by|was written by|is the capital of|was founded by)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\b')

    def proc_zh(text):
        sents = re.split(r'[。！？\n]', text)
        sents = [s.strip() for s in sents if 18 <= len(s.strip()) <= 150]
        for s in sents:
            if len(zh_sent_bank) < 120000:
                zh_sent_bank.append(s)
            for pat, tag, ast_c in zh_pats:
                for m in pat.finditer(s):
                    a, b = m.group(1).strip(), m.group(2).strip()
                    if len(zh_triples) < 60000 and a != b and len(a) >= 2:
                        zh_triples.append((a, b, pat.pattern[1:12], ast_c, tag, s))
            years = re.findall(r'(?:19|20)\d{2}\s*年', s)
            if len(set(years)) >= 2 and any(w in s for w in ('任', '担任', '任职', '迁都', '迁至', '改为', '成立', '毕业', '任...', '总理', '总统', '主席', '市长', '院长')):
                if len(zh_multiyear) < 30000:
                    zh_multiyear.append(s)
            if any(k in s for k in ('因为', '由于')) and any(k in s for k in ('所以', '因此', '导致', '使得')):
                if len(zh_causal) < 20000:
                    zh_causal.append(s)
        # Paragraph-level single-dominant-entity reference resolution samples
        paras = [p.strip().replace('\n', '') for p in text.split('\n\n') if len(p.strip()) > 350]
        for para in paras[:3]:
            sents2 = [s.strip() for s in re.split(r'(?<=。)', para) if len(s.strip()) >= 12]
            if len(sents2) < 4:
                continue
            m0 = re.match(r'^([\u4e00-\u9fff]{2,6})(?:是|，|，是|，又名)', sents2[0])
            if not m0:
                continue
            ent = m0.group(1)
            if not (2 <= len(ent) <= 5) or ent in ('我们', '他们', '中国', '这个', '一个', '这些', '其中', '目前', '当时'):
                continue
            # find first pronoun occurrence at index >= 2
            for idx in range(2, min(len(sents2), 18)):
                if any(pr in sents2[idx] for pr in ('他', '她', '它')):
                    ctx_sents = sents2[:idx + 1]
                    # avoid if another capitalized strong competitor repeated often? Keep only if ent mentioned again near pronoun or dominant in ctx
                    full = ' '.join(ctx_sents)
                    if full.count(ent) >= 2:
                        zh_longref.append((ctx_sents[idx], ctx_sents[:idx], ent))
                    break

    def proc_en(text):
        sents = re.split(r'(?<=[.!?])\s+', text)
        sents = [s.strip() for s in sents if 45 <= len(s.strip()) <= 320]
        for s in sents:
            if len(en_sent_bank) < 120000:
                en_sent_bank.append(s)
            m = en_pat.search(s)
            if m and len(en_triples) < 60000:
                a, rel, b = clean_ent(m.group(1)), m.group(2), clean_ent(m.group(3))
                if a and b:
                    en_triples.append((a, b, rel, 0 if rel in ('was founded by', 'was directed by', 'was written by') else 1, 'en_rel', s))
            yrs = re.findall(r'\b(?:19|20)\d{2}\b', s)
            if len(set(yrs)) >= 2 and any(w in s for w in ('served', 'became', 'moved', 'elected', 'joined', 'president', 'mayor', 'minister', 'director', 'until')):
                if len(en_multiyear) < 30000:
                    en_multiyear.append(s)
            if ('because' in s.lower() or 'due to' in s.lower()) and any(k in s.lower() for k in ('therefore', 'thus', 'caused', 'led to', 'resulted in')):
                if len(en_causal) < 20000:
                    en_causal.append(s)
        paras = [p.strip().replace('\n', ' ') for p in text.split('\n\n') if len(p.strip()) > 600]
        for para in paras[:3]:
            sents2 = re.split(r'(?<=[.!?])\s+', para)
            if len(sents2) < 4:
                continue
            m0 = re.match(r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})', sents2[0])
            if not m0:
                continue
            ent = m0.group(1)
            for idx in range(2, min(len(sents2), 16)):
                if re.search(r'\b(he|she|it)\b', sents2[idx]):
                    if para.count(ent) >= 2:
                        en_longref.append((sents2[idx], sents2[:idx], ent))
                    break

    # Stream 3 shards of Chinese Wikipedia (limit items per shard for speed)
    wiki_base = os.path.join(RAW, 'general', 'modelscope', 'AI-ModelScope__wikipedia')
    for fn in ['20231101.zh__train-00000-of-00006.parquet', '20231101.zh__train-00001-of-00006.parquet', '20231101.zh__train-00002-of-00006.parquet']:
        p = os.path.join(wiki_base, fn)
        if not os.path.exists(p):
            continue
        pf = pq.ParquetFile(p)
        cnt = 0
        for batch in pf.iter_batches(batch_size=200, columns=['text']):
            for row in batch.to_pylist():
                t = row['text'] or ''
                if len(t) >= 400:
                    proc_zh(t)
                    cnt += 1
            if cnt >= 65000:
                break

    # Stream 3 shards of English Wikipedia
    for fn in ['20231101.en__train-00000-of-00041.parquet', '20231101.en__train-00001-of-00041.parquet']:
        p = os.path.join(wiki_base, fn)
        if not os.path.exists(p):
            continue
        pf = pq.ParquetFile(p)
        cnt = 0
        for batch in pf.iter_batches(batch_size=200, columns=['text']):
            for row in batch.to_pylist():
                t = row['text'] or ''
                if len(t) >= 500:
                    proc_en(t)
                    cnt += 1
            if cnt >= 55000:
                break

    # Also supplement Chinese prose from local Chinese Wikipedia filtered jsonl (has longer contiguous passages)
    p_cn = os.path.join(RAW, 'general', 'modelscope', 'AI-ModelScope__wikipedia-cn-20230720-filtered', 'wikipedia-cn-20230720-filtered.jsonl')
    if os.path.exists(p_cn) and len(zh_longref) < 4000:
        with open(p_cn, encoding='utf-8', errors='ignore') as f:
            for i, l in enumerate(f):
                if i >= 60000 or len(zh_longref) >= 9000:
                    break
                try:
                    d = json.loads(l)
                    t = d.get('completion') or d.get('text') or ''
                    if len(t) > 350:
                        proc_zh(t.replace('\n', '\n\n') if '\n\n' not in t else t)
                except Exception:
                    pass

    return {
        'zh_triples': zh_triples, 'en_triples': en_triples,
        'zh_multiyear': zh_multiyear, 'en_multiyear': en_multiyear,
        'zh_longref': zh_longref, 'en_longref': en_longref,
        'zh_causal': zh_causal, 'en_causal': en_causal,
        'zh_sent_bank': zh_sent_bank, 'en_sent_bank': en_sent_bank,
    }

def load_wikidata():
    p = os.path.join(RAW, 'structured_real', 'wikidata_api', 'wd_triples_labeled.jsonl')
    labeled = []
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            try:
                labeled.append(json.loads(l))
            except Exception:
                pass
    qlab_p = os.path.join(RAW, 'structured_real', 'wikidata_api', 'qid_labels.json')
    qlab = json.load(open(qlab_p, encoding='utf-8')) if os.path.exists(qlab_p) else {}
    timed_claims = []
    cp = os.path.join(RAW, 'structured_real', 'wikidata_api', 'claims_extracted.jsonl')
    if os.path.exists(cp):
        for l in open(cp, encoding='utf-8'):
            try:
                c = json.loads(l)
            except Exception:
                continue
            subj_en, subj_zh = c.get('en'), c.get('zh')
            if not subj_en:
                continue
            for pid, entries in (c.get('rels') or {}).items():
                if pid not in WD_PROP_CN:
                    continue
                for e in entries:
                    oq = e.get('obj_qid')
                    labs = qlab.get(oq) or {}
                    o_en = labs.get('en') or oq
                    o_zh = labs.get('zh') or o_en
                    quals = e.get('quals') or {}
                    st = quals.get('start_time')
                    en = quals.get('end_time')
                    if st or en:
                        timed_claims.append({'s': subj_en, 's_zh': subj_zh or subj_en, 'p_id': pid, 'o': o_en, 'o_zh': o_zh,
                                             'start_time': st, 'end_time': en, 'qid': c.get('qid', subj_en)})
    # Also group wd_triples_labeled by (s, p_id) having >=2 values with or without time to build real attribute comparison
    by_sp = defaultdict(list)
    for r in labeled:
        by_sp[(r.get('s'), r.get('p_id'))].append(r)
    return {'labeled': labeled, 'by_sp': by_sp, 'timed_claims': timed_claims, 'qid_labels': qlab}

def load_musr():
    out = []
    base = os.path.join(RAW, 'structured_real', 'modelscope_kg', 'AI-ModelScope__MuSR')
    mapping = [
        ('object_placements.csv', 'long_range_ref', 'object_tracking'),
        ('murder_mystery.csv', 'conflict_detect', 'motive_evidence_elimination'),
        ('team_allocation.csv', 'merge_facts', 'constraint_allocation'),
    ]
    for fn, abil, tag in mapping:
        p = os.path.join(base, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8', errors='ignore', newline='') as f:
            rd = csv.DictReader(f)
            for i, row in enumerate(rd):
                nar = (row.get('narrative') or '').strip()
                q = (row.get('question') or '').strip()
                ans = (row.get('answer_choice') or '').strip()
                choices = (row.get('choices') or '').strip()
                if nar and q and ans and len(nar) < 5200:
                    # Partition MuSR 90% train / 10% OOD by row hash so OOD MuSR narratives NEVER appear in training!
                    part = 'ood' if (i % 10 == 9) else 'train'
                    out.append({'nar': nar, 'q': q, 'ans': ans, 'choices': choices, 'ability': abil, 'subtag': tag, 'part': part})
    return out

# ---------------- S2 natural extraction task generators ----------------
def gen_natural_extract(r, pools, nli, lang, ability, part='train'):
    style = r.choice([0, 1, 3])

    if lang in ('zh', 'en'):
        is_zh = (lang == 'zh')
        if ability == 'conflict_detect':
            # Use REAL Firefly NLI human-labeled data, balanced contradiction vs entail/neutral
            use_conf = r.random() < 0.5
            bank = nli['contradict'] if use_conf else nli['noncontradict']
            prem, hyp, tgt = r.choice(bank)
            # Ask binary contradiction detection with calibrated third option when target is 中立:
            if is_zh:
                if tgt == '矛盾':
                    q = f"前提：“{prem}”\n假设：“{hyp}”\n仅根据前提判断，该假设与前提之间是否存在事实矛盾？"
                    ans = "存在矛盾（假设陈述的事实与前提所述事实不能同时为真）"
                    cues = [(prem[:min(12, len(prem))], 0), (hyp[:min(10, len(hyp))], 6), ('矛盾', 6)]
                elif tgt == '蕴含':
                    q = f"前提：“{prem}”\n假设：“{hyp}”\n该假设是否与前提矛盾？（请回答：不矛盾，并说明二者是何种逻辑关系）"
                    ans = "不矛盾：假设可以从前提中推出（逻辑关系为蕴含）"
                    cues = [(prem[:min(12, len(prem))], 0)]
                else:
                    q = f"前提：“{prem}”\n假设：“{hyp}”\n该假设是否与前提构成事实矛盾？若既不矛盾也不能由前提推出，请说明。"
                    ans = "不构成明确矛盾，但也不能由前提确定其真假（中立，证据不足以判定蕴含或矛盾）"
                    cues = [(prem[:min(12, len(prem))], 0)]
            else:
                # English NLI from translated? Firefly NLI is Chinese — English natural conflict uses multi-year/negation real sentences or skip:
                # Build real English conflict from real extracted sentences with negation vs assertion? Better: use real Wikipedia extracted facts + explicit source disagreement framing (50% non-conflict)
                bank2 = pools['en_triples']
                a, b, rel, ast_c, _, s_orig = r.choice(bank2)
                if use_conf:
                    alt_b = b
                    # Choose different object from another real triple of same relation to be plausible real entity
                    same_rel = [x for x in bank2[r.randint(0, max(0, len(bank2)-50)):r.randint(50, len(bank2))] if x[2] == rel]
                    for cand in same_rel:
                        if cand[1].lower() != b.lower():
                            alt_b = cand[1]; break
                    ctx = f"Biography source 1 writes: \"{s_orig}\" (reporting that {a} is associated with {b} via '{rel}'). Another conflicting profile claims instead that {a}'s corresponding value for '{rel}' is {alt_b}, and explicitly asserts that at this same point in time {alt_b} excludes {b}."
                    q = f"Do the two stated claims about '{rel}' for {a} conflict?"
                    ans = f"Yes, they conflict as stated: one assigns {b} and the other assigns {alt_b} for the same relation while asserting mutual exclusivity"
                    cues = [(a, 0), ('conflict', 6), (alt_b, 1)]
                    return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
                else:
                    ctx = f"Source 1 states: \"{s_orig}\". An independent reference article repeats this information and likewise links {a} with {b} under the same relation '{rel}'."
                    q = f"Is there a factual contradiction between the two sources regarding {a}'s '{rel}'?"
                    ans = f"No contradiction: both sources consistently link {a} with {b} for '{rel}'"
                    cues = [(a, 0), (b, 1)]
                    return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
            return sg.mk(ctx if False else s_orig if False else f"前提：{prem}\n假设：{hyp}" if False else build_nli_ctx(prem, hyp, style), q, ans, 'zh', ability, 'natural_extract', cues, style=style)

        # Other 5 abilities from real natural text
        triples = pools['zh_triples'] if is_zh else pools['en_triples']
        if not triples:
            return sg.mk("缺少抽取池样本。", "是否有关系？", "无", lang, ability, 'natural_extract', style=style)

        if ability == 'compose_multi':
            # Join two real extracted triples sharing a real entity (1st triple's object == 2nd triple's subject, or same subject two predicates)
            by_s = defaultdict(list)
            for t in triples:
                by_s[t[0]].append(t)
            # build chain via shared object->subject or shared subject with 2 relations
            multi_s = [s for s, lst in by_s.items() if len(lst) >= 2]
            if multi_s and r.random() < 0.6:
                mid = r.choice(multi_s)
                t1, t2 = r.sample(by_s[mid], 2)
                if is_zh:
                    ctx = f"真实语料原句A：“{t1[5]}”\n真实语料原句B：“{t2[5]}”"
                    q = f"上述两句都提到了共同实体“{mid}”。请分别列出句A和句B中“{mid}”对应的关系对象（不要混淆两句的角色）。"
                    ans = f"句A中“{mid}”对应“{t1[1]}”，句B中“{mid}”对应“{t2[1]}”（两个宾语/属性不同，分别来自不同原句）"
                    pc = f"句A写到：“{t1[5]}”；而另一句原文是：“{t2[5]}”。两句共同主语为{mid}。"
                    cues = [(mid, 0), (t1[1], 1), (t2[1], 1)]
                else:
                    ctx = f"Real sentence A: \"{t1[5]}\"\nReal sentence B: \"{t2[5]}\""
                    q = f"Both sentences mention \"{mid}\". What does sentence A state about {mid}, and what does sentence B state about {mid}?"
                    ans = f"In A: \"{t1[1]}\" (relation: {t1[2]}); in B: \"{t2[1]}\" (relation: {t2[2]})"
                    pc = f"Two separate excerpts mention {mid}: first, \"{t1[5]}\" and second, \"{t2[5]}\"."
                    cues = [(mid, 0)]
                return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
            else:
                # Join t1=(A->B) and t2=(B->C) if object matches another triple's subject
                by_exact = defaultdict(list)
                for t in triples:
                    by_exact[t[0].lower()].append(t)
                chains = []
                for t1 in triples[:8000]:
                    nxt = by_exact.get(t1[1].lower(), [])
                    if nxt:
                        t2 = r.choice(nxt)
                        chains.append((t1, t2))
                        if len(chains) > 4000:
                            break
                if chains:
                    t1, t2 = r.choice(chains)
                    if is_zh:
                        ctx = f"文本片段1：“{t1[5]}”。文本片段2（另一处）：“{t2[5]}”。"
                        q = f"结合片段1和片段2，通过共同实体“{t1[1]}”连接，{t1[0]} 与 {t2[1]} 之间在文本中相隔几层关系？这两层关系分别是什么？"
                        ans = f"相隔两层关系（路径：{t1[0]} → {t1[1]} → {t2[1]}）：第一层“{t1[0]}—{t1[1]}”，第二层“{t1[1]}—{t2[1]}”"
                    else:
                        ctx = f"Excerpt 1: \"{t1[5]}\" Excerpt 2 (elsewhere): \"{t2[5]}\"."
                        q = f"Joining through shared entity \"{t1[1]}\", how many relation hops separate {t1[0]} and {t2[1]} along this chain, and what is the intermediate node?"
                        ans = f"Two hops, with intermediate node {t1[1]} (path: {t1[0]} -> {t1[1]} -> {t2[1]})"
                    cues = [(t1[0], 0), (t1[1], 5), (t2[1], 1)]
                    return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)

        if ability == 'time_change':
            bank = pools['zh_multiyear'] if is_zh else pools['en_multiyear']
            if bank:
                s = r.choice(bank)
                yrs = sorted(set(re.findall(r'(?:19|20)\d{2}' if not is_zh else r'(?:19|20)\d{2}', s)))
                ys = [int(y) for y in yrs]
                ys = sorted(set(ys))
                if len(ys) >= 2:
                    # Extract clause segments separated by year mentions to pair year -> local clause text
                    if is_zh:
                        segs = re.split(r'((?:19|20)\d{2}\s*年(?:\d+月(?:\d+日)?)?)', s)
                        pairs = []
                        for i in range(1, len(segs) - 1, 2):
                            yr_str = segs[i].strip()
                            content = segs[i+1].split('，')[0].split('；')[0][:40].strip('，。；、 ')
                            if content:
                                pairs.append((yr_str, content))
                        if len(pairs) >= 2:
                            pA, pB = pairs[0], pairs[-1]
                            ctx = f"原文句子：“{s}”"
                            q = f"请按原文梳理这句话中两个时间点（{pA[0]} 与 {pB[0]}）各自紧跟陈述的情况，说明同一事项随时间有何记录变化（仅引用原句信息）。"
                            ans = f"按原句顺序：{pA[0]}对应“{pA[1]}”，到{pB[0]}对应“{pB[1]}”；两个年份节点记录的内容不同，体现先后顺序"
                            cues = [(pA[0], 3), (pB[0], 3)]
                            return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
                    else:
                        # English: split around years, pair each year with following 8 words
                        ms = list(re.finditer(r'\b(?:19|20)\d{2}\b', s))
                        pairs = []
                        for m in ms:
                            tail = s[m.end():m.end()+65].strip()
                            tail = re.sub(r'^[\s,;:–-]+', '', tail)
                            pairs.append((m.group(0), tail))
                        if len(pairs) >= 2:
                            pA, pB = pairs[0], pairs[-1]
                            ctx = f"Original passage sentence: \"{s}\""
                            q = f"What does this sentence report for the time points {pA[0]} and {pB[0]} respectively (quote the exact wording near each year)?"
                            ans = f"At {pA[0]}: \"{pA[1]}\"; at {pB[0]}: \"{pB[1]}\""
                            cues = [(pA[0], 3), (pB[0], 3)]
                            return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)

        if ability == 'long_range_ref':
            lr = pools['zh_longref'] if is_zh else pools['en_longref']
            if lr:
                target_sent, prior_sents, ent = r.choice(lr)
                # Only use cases where ent appears in prior_sents[0].. and question asks who pronoun refers to with high confidence
                pron = None
                if is_zh:
                    mp = re.search(r'[他她它]', target_sent)
                    pron = mp.group(0) if mp else None
                else:
                    mp = re.search(r'\b(he|she|it)\b', target_sent)
                    pron = mp.group(1) if mp else None
                if pron:
                    ctx = ' '.join(prior_sents[-6:] + [target_sent])
                    if is_zh:
                        q = f"最后一句“{target_sent}”中的代词“{pron}”指代前文提到的哪个人或事物？"
                        ans = f"指代前文主体“{ent}”（原文开头提出该主体，中间穿插背景说明，末句用“{pron}”回指）"
                        cues = [(ent, 0), (pron, 0)]
                    else:
                        q = f"In the final sentence, who or what does the pronoun \"{pron}\" refer to in the preceding passage?"
                        ans = f"It refers back to \"{ent}\", the entity introduced earlier in the passage"
                        cues = [(ent, 0), (pron, 0)]
                    rec = sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
                    rec['meta'] = {'extraction_note': 'natural pronoun heuristic filtered by dominant repeated subject'}
                    return rec

        if ability == 'merge_facts':
            bank = pools['zh_causal'] if is_zh else pools['en_causal']
            if bank:
                s = r.choice(bank)
                if is_zh:
                    # Split causal sentence into cause clause and effect clause by 所以/因此/导致
                    m = re.search(r'(?:因为|由于)(.+?)(?:所以|因此|导致|使得)(.+)', s)
                    if m:
                        cause, eff = m.group(1).strip('，。'), m.group(2).strip('，。')
                        ctx = f"真实语料因果句：“{s}”"
                        q = f"按原句的因果结构拆解：引发结果的原因是什么？产生的结果又是什么？"
                        ans = f"原因：“{cause}”；结果：“{eff}”（原文由因果连接词将二者连接）"
                        cues = [(cause[:min(10, len(cause))], 2), (eff[:min(10, len(eff))], 2)]
                        return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
                else:
                    m = re.search(r'(.+?)\b(?:because|due to)\b(.+)', s, flags=re.I)
                    if m:
                        before, after = m.group(1).strip(' ,.;'), m.group(2).strip(' ,.;')
                        ctx = f"Real causal sentence: \"{s}\""
                        q = f"Identify the effect part and the cause part expressed by this sentence."
                        ans = f"Cause segment: \"{after}\"; connected effect context: \"{before}\""
                        cues = [('because' if 'because' in s.lower() else 'due to', 2), (after[:25], 2)]
                        return sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)

        if ability == 'uncertain_missing':
            # Real paragraph with >=2 entities; ask an unstated relation between two entities never stated together with relation cue
            sents = pools['zh_sent_bank'] if is_zh else pools['en_sent_bank']
            s1, s2 = r.sample(sents, 2)
            ctx = (s1 + ('。' if is_zh and not s1.endswith('。') else '. ') if is_zh else s1 + '. ') + s2
            # Extract two capitalized entities (en) or two 3-char noun-like tokens
            ents = []
            if is_zh:
                ents = re.findall(r'[\u4e00-\u9fff]{3,6}(?:公司|大学|研究院|集团|城市|省|市|县)', ctx)
                if len(set(ents)) < 2:
                    ents = re.findall(r'[\u4e00-\u9fff]{2,4}', s1)[:2]
            else:
                ents = re.findall(r'\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b', ctx)
            ents = list(dict.fromkeys([e for e in ents if len(e) >= 2]))
            if len(ents) >= 2:
                ea, eb = ents[0], ents[1]
                # Verify no explicit relation phrase between ea and eb within 15 chars
                win = re.escape(ea) + r'.{0,18}' + re.escape(eb)
                no_rel = (re.search(win, ctx) is None)
                rel_k = r.choice([('婚姻/配偶关系', '婚姻'), ('借贷债务关系', '债务'), ('股权持股比例', '持股')] if is_zh else
                                 [('marital/spouse relationship', 'spouse'), ('loan debt', 'loan'), ('equity share ownership', 'shares')])
                q = (f"仅根据这段真实语料，{ea} 与 {eb} 之间的“{rel_k[0]}”在原文中是否有明确记载？能否给出结论？"
                     if is_zh else
                     f"Does the provided passage explicitly state a {rel_k[0]} between {ea} and {eb}?")
                ans = (f"原文未明确记载二者之间的{rel_k[0]}，因此该具体关系尚不能确定（不能因为两者出现在同一段落就臆测存在该关系）"
                       if is_zh else
                       f"Not stated in the passage; the {rel_k[0]} between {ea} and {eb} cannot be determined from this text")
                cues = [(ea, 0), (eb, 0), ('未明确记载' if is_zh else 'Not stated', 4)]
                rec = sg.mk(ctx, q, ans, lang, ability, 'natural_extract', cues, style=style)
                rec['meta'] = {'near_cooccurrence': not no_rel}
                return rec

    # Fallback for 'other' language natural extraction (real French/German sentences used in long_range/uncertain? Handle in other_lang generator)
    return None

def build_nli_ctx(prem, hyp, style):
    if style == 1:
        return f"<u>前提：{prem} <sep> 假设：{hyp} <sep> 判断两者逻辑关系<a>"
    return f"前提：{prem}\n假设：{hyp}"

# Fix mk ctx for NLI style=1 duplication: wrap clean NLI formatter below
def gen_nli_clean(r, nli, style):
    use_conf = r.random() < 0.5
    bank = nli['contradict'] if use_conf else nli['noncontradict']
    prem, hyp, tgt = r.choice(bank)
    if style == 1:
        ctx = f"前提：{prem} <sep> 假设：{hyp}"
        q = "判断该假设与前提是“矛盾”、“蕴含”还是“中立”关系，并给出结论"
    else:
        ctx = f"前提：{prem}\n假设：{hyp}"
        q = "仅根据前提判断，该假设与前提的逻辑关系是什么（矛盾 / 蕴含 / 中立）？"
    ans = f"{tgt}（前提与假设的关系判定为{tgt}）" if tgt != '中立' else "中立（前提既不能证明假设为真，也不与假设构成明确矛盾）"
    if tgt == '矛盾':
        cues = [(hyp[:min(10, len(hyp))], 6), ('矛盾', 6)]
    else:
        cues = [(prem[:min(10, len(prem))], 0)]
    rec = sg.mk(ctx, q, ans, 'zh', 'conflict_detect', 'natural_extract', cues, style=(1 if style == 1 else 0))
    return rec
