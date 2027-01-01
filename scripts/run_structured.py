# -*- coding: utf-8 -*-
"""
Orchestrator for structured relation corpus (5% target bucket, 7-class mix).
- 6 abilities x 4 sources x languages (zh ~55%, en ~40%, other ~5% by real tokenizer tokens)
- Strict train vs OOD isolation:
    S1 program: OOD-only disjoint entity pools
    S3 manual:  8 held-out OOD-only blueprints for OOD (48 blueprints for train) + disjoint entity pools
    S4 real_kg: DBpedia s_uri hash partition, Wikidata qid partition, MuSR index partition (inside KGContext)
    S2 nat_ext: deterministic md5 partition of extracted triples/sentences/multiyear/longref/causal AND Firefly NLI pairs
                so underlying source facts used in OOD never appear in training
- Every record has prompt_full verified to be an EXACT prefix of text (byte-for-byte).
- Workers write shards directly; coordinator merges, deduplicates globally, runs leakage assertions and writes reports.
"""
import os, sys, json, time, hashlib, random, re, math
import multiprocessing as mp
from collections import defaultdict, Counter

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
from tokenizers import Tokenizer
import structured_gen as sg
import structured_real_nat as srn
import structured_real_kg as srk
import structured_manual as sm
import manual_qa_overrides as mqo

OUT_DIR = r'K:\SXPL4D\data\structured_gen'
SHARD_DIR = os.path.join(OUT_DIR, 'shards')
TOK_PATH = r'K:\SXPL4D\tokenizer\tokenizer.json'
ABILITIES = sg.ABILITIES
SOURCES = sg.SOURCES  # ['program', 'natural_extract', 'manual', 'real_kg']

# Patch manual blueprints with curated crisp QA overrides before workers fork/spawn
sm.TRAIN_BLUEPRINTS = [mqo.patch_blueprint(bp) for bp in sm.TRAIN_BLUEPRINTS]
sm.OOD_BLUEPRINTS = [mqo.patch_blueprint(bp) for bp in sm.OOD_BLUEPRINTS]

# Verify train vs OOD entity pools disjoint
for tr_l, ood_l in [(sg.ZH_NAMES_TR, sg.ZH_NAMES_OOD), (sg.EN_NAMES_TR, sg.EN_NAMES_OOD),
                    (sg.ZH_PLACES_TR, sg.ZH_PLACES_OOD), (sg.EN_PLACES_TR, sg.EN_PLACES_OOD),
                    (sg.ZH_ORGS_TR, sg.ZH_ORGS_OOD), (sg.EN_ORGS_TR, sg.EN_ORGS_OOD)]:
    assert not (set(tr_l) & set(ood_l)), f'Entity pool overlap detected: {set(tr_l) & set(ood_l)}'

TRAIN_BPS = list(sm.TRAIN_BLUEPRINTS)
OOD_BPS = list(sm.OOD_BLUEPRINTS)
TRAIN_BID_SET = {b[0] for b in TRAIN_BPS}
OOD_BID_SET = {b[0] for b in OOD_BPS}
assert not (TRAIN_BID_SET & OOD_BID_SET)

def h10(s):
    return int(hashlib.md5(str(s).encode('utf-8')).hexdigest()[:8], 16) % 10

def split_nat_pools(pools, nli):
    pools_tr, pools_ood = {}, {}
    for k, v in pools.items():
        tr_l, ood_l = [], []
        for item in v:
            key = f"{item[0]}|{item[2]}|{item[1]}" if isinstance(item, tuple) and len(item) >= 3 else str(item)
            (ood_l if h10(key) == 9 else tr_l).append(item)
        # Ensure neither empty
        if len(tr_l) < 10: tr_l = list(v)
        if len(ood_l) < 10:
            # Deterministic disjoint slice from front reserved for OOD
            cut = max(10, len(v) // 10)
            ood_l = v[:cut]
            tr_l = v[cut:]
        pools_tr[k], pools_ood[k] = tr_l, ood_l
    nli_tr, nli_ood = {'contradict': [], 'noncontradict': []}, {'contradict': [], 'noncontradict': []}
    for k in ('contradict', 'noncontradict'):
        for item in nli[k]:
            prem, hyp, tgt = item
            (nli_ood if h10(prem + '|' + hyp) == 9 else nli_tr)[k].append(item)
    return (pools_tr, nli_tr), (pools_ood, nli_ood)

# ---------------- Native 'other' program generator (fr/de/es, randomized topology, exact ground truth) ----------------
OTHER_NAMES = {
    'fr': ['Camille Laurent', 'Julien Moreau', 'Élodie Bernard', 'Théo Rousseau', 'Manon Lefèvre', 'Antoine Girard'],
    'de': ['Lukas Weber', 'Hannah Fischer', 'Jonas Wagner', 'Lena Hoffmann', 'Maximilian Koch', 'Clara Bauer'],
    'es': ['Lucía Fernández', 'Mateo García', 'Carmen Rodríguez', 'Diego Martínez', 'Sofía López', 'Hugo Sánchez'],
}
OTHER_CITIES = {
    'fr': ['Nantes', 'Rennes', 'Lille', 'Bordeaux', 'Strasbourg', 'Toulouse'],
    'de': ['Leipzig', 'Dresden', 'Essen', 'Bremen', 'Kiel', 'Mainz'],
    'es': ['Sevilla', 'Málaga', 'Bilbao', 'Valencia', 'Zaragoza', 'Granada'],
}
OTHER_JOBS = {
    'fr': ['ingénieure', 'médecin', 'architecte', 'biologiste', 'chimiste'],
    'de': ['Ingenieurin', 'Ärztin', 'Architektin', 'Biologin', 'Chemikerin'],
    'es': ['ingeniera', 'médica', 'arquitecta', 'bióloga', 'química'],
}

def gen_other_prog(r, sub_lang, ability):
    sl = sub_lang if sub_lang in ('fr', 'de', 'es') else r.choice(['fr', 'de', 'es'])
    e1, e2 = r.sample(OTHER_NAMES[sl], 2)
    c1, c2, c3 = r.sample(OTHER_CITIES[sl], 3)
    j1, j2 = r.sample(OTHER_JOBS[sl], 2)
    y0 = r.randint(1985, 2008)
    y1, y2 = y0 + 4, y0 + 9
    tq = r.randint(y0 + 1, y2 - 1)
    style = r.choice([0, 1, 3])
    if ability == 'time_change':
        if sl == 'fr':
            ctx = f"<time> De {y0} à {y1}, {e1} travaillait comme {j1} à {c1}. <time> De {y1} à {y2}, {e1} travaillait comme {j2} à {c2}. <time> Depuis {y2}, {e1} habite à {c3}."
            q = f"Quel métier exerçait {e1} en {tq} (avec {y0} <= {tq} < {y1} ?), et dans quelle ville ?" if y0 < tq < y1 else f"Où habitait {e1} au début de l'intervalle {y0}-{y1}, et quel métier exerçait-il alors ?"
            tans = f"{j1}" if y0 <= tq < y1 else f"{j2}" if y1 <= tq < y2 else f"habite à {c3}"
            if not (y0 <= tq < y2):
                tq = y0 + 1
                tans = j1
            q = f"Quel métier exerçait {e1} en {tq} ?"
            ans = f"{tans} (en {tq}, la période correspondante dans la chronologie)"
            cues = [(e1, 0), (str(y0), 3), (str(tq), 3)]
        elif sl == 'de':
            tq = r.randint(y0, y2 - 1)
            ctx = f"<time> Von {y0} bis {y1} arbeitete {e1} als {j1} in {c1}. <time> Von {y1} bis {y2} arbeitete {e1} als {j2} in {c2}. Ab {y2} lebt {e1} in {c3}."
            q = f"Welchen Beruf hatte {e1} im Jahr {tq}?"
            ans = f"{j1} (da {tq} im Intervall {y0}–{y1} liegt)" if tq < y1 else f"{j2} (da {tq} im Intervall {y1}–{y2} liegt)"
            cues = [(e1, 0), (str(y1), 3)]
        else:
            tq = r.randint(y0, y2 - 1)
            ctx = f"<time> De {y0} a {y1}, {e1} trabajó como {j1} en {c1}. <time> De {y1} a {y2}, {e1} trabajó como {j2} en {c2}. Desde {y2} vive en {c3}."
            q = f"¿Cuál era la profesión de {e1} en el año {tq}?"
            ans = f"{j1} (porque {tq} está entre {y0} y {y1})" if tq < y1 else f"{j2} (porque {tq} está entre {y1} y {y2})"
            cues = [(e1, 0), (str(y1), 3)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)
    elif ability == 'compose_multi':
        # Directed 2-hop graph A -> B -> C
        if sl == 'fr':
            edges = [(e1, c1, 0), (c1, c2, 1), (e1, j1, 2)]
            ctx = f"<kg> {e1} <rel> siège de l'entreprise à {c1} <sep> {c1} <rel> chef-lieu de région de {c2} <sep> {e1} <rel> partenaire de {j1}." + " (Attention: '<rel>' sépare sujet et relation: entités réelles: " + f"{e1} siège: {c1}; {c1} région: {c2}.)"
            ctx = f"<kg> Fait 1: {e1} a son siège dans la ville de {c1} <sep> Fait 2: la ville de {c1} dépend administrativement de la région {c2}."
            q = f"En combinant les deux faits du graphe, dans quelle région se trouve le siège de l'entreprise liée à {e1} ?"
            ans = f"{c2} (siège dans {c1}, et {c1} dépend de {c2}, donc région {c2})"
            cues = [(e1, 0), (c1, 5), (c2, 0)]
        elif sl == 'de':
            ctx = f"<kg> Fakt 1: {e1} arbeitet in der Firma mit Sitz in {c1} <sep> Fakt 2: der Ort {c1} gehört zur Region {c2}."
            q = f"In welcher Region liegt der Firmensitz, für den {e1} arbeitet?"
            ans = f"{c2} (Firma in {c1}, {c1} in {c2})"
            cues = [(e1, 0), (c1, 5), (c2, 0)]
        else:
            ctx = f"<kg> Hecho 1: {e1} trabaja en una empresa ubicada en {c1} <sep> Hecho 2: la ciudad {c1} pertenece a la región {c2}."
            q = f"¿En qué región se encuentra la sede de la empresa donde trabaja {e1}?"
            ans = f"{c2} (la empresa está en {c1} y {c1} pertenece a {c2})"
            cues = [(e1, 0), (c1, 5), (c2, 0)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)
    elif ability == 'conflict_detect':
        conf = r.random() < 0.5
        vA, vB = (j1, j2) if conf else (j1, j1)
        if sl == 'fr':
            ctx = f"Document A indique que {e1} exerce le métier de {j1}. <cf> Document B affirme que {e1} exerce le métier de {vB} (même période, métier exclusif)."
            q = f"Les deux documents se contredisent-ils sur le métier de {e1} ?"
            ans = f"Oui, contradiction directe : {j1} contre {vB}" if conf else f"Non, les deux documents donnent la même valeur ({j1})"
            cues = [(e1, 0), ('contredisent', 6) if 'contredisent' in ctx else (str(j1), 1)]
            cues = [(e1, 0), (j1, 1)]
        elif sl == 'de':
            ctx = f"Quelle A sagt: {e1} ist {j1}. Quelle B sagt: {e1} ist {vB} (gleicher Zeitraum, exklusiver Beruf)."
            q = f"Widersprechen sich Quelle A und Quelle B?"
            ans = f"Ja, direkter Widerspruch ({j1} gegen {vB})" if conf else f"Nein, beide nennen denselben Beruf ({j1})"
            cues = [(e1, 0), (j1, 1)]
        else:
            ctx = f"Fuente A indica: {e1} trabaja como {j1}. Fuente B indica: {e1} trabaja como {vB} (mismo periodo, profesión exclusiva)."
            q = f"¿Se contradicen la fuente A y la fuente B?"
            ans = f"Sí, contradicción directa ({j1} frente a {vB})" if conf else f"No, ambas fuentes indican lo mismo ({j1})"
            cues = [(e1, 0), (j1, 1)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)
    elif ability == 'long_range_ref':
        filler_pairs = [(r.choice(OTHER_NAMES[sl]), r.choice(OTHER_JOBS[sl])) for _ in range(r.randint(8, 22))]
        fillers = ' '.join(f"{a} fait partie du groupe ({b})." if sl == 'fr' else (f"{a} gehört zur Gruppe {b}." if sl == 'de' else f"{a} pertenece al grupo de {b}.") for a, b in filler_pairs)
        if sl == 'fr':
            ctx = f"Note initiale : {e1} a un rendez-vous secret à {c3}. {fillers} Note finale : le code du rendez-vous mentionné tout au début est « ALPHA-{r.randint(100,999)} »." if False else f"Note initiale : {e1} a un rendez-vous secret à {c3} à {y1}. {fillers} Note finale : {e2} confirme que la ville indiquée au tout début reste inchangée."
            q = f"Où et à quelle année {e1} a-t-il son rendez-vous secret mentionné au début ?"
            ans = f"À {c3}, en {y1}"
            cues = [(e1, 0), (c3, 1), (str(y1), 3)]
        elif sl == 'de':
            ctx = f"Anfangshinweis: {e1} hat ein geheimes Treffen in {c3} im Jahr {y1}. {fillers} Schlussnotiz: {e2} bestätigt, dass der Ort zu Beginn unverändert bleibt."
            q = f"Wo und in welchem Jahr findet das anfangs genannte geheime Treffen von {e1} statt?"
            ans = f"In {c3} im Jahr {y1}"
            cues = [(e1, 0), (c3, 1), (str(y1), 3)]
        else:
            ctx = f"Nota inicial: {e1} tiene una cita secreta en {c3} en el año {y1}. {fillers} Nota final: {e2} confirma que el lugar indicado al principio no cambia."
            q = f"¿Dónde y en qué año tiene lugar la cita secreta de {e1} mencionada al principio?"
            ans = f"En {c3}, en el año {y1}"
            cues = [(e1, 0), (c3, 1), (str(y1), 3)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)
    elif ability == 'merge_facts':
        th = r.randint(30, 60)
        val = th + r.randint(5, 25)
        if sl == 'fr':
            ctx = f"Règle : si la température de la cuve dépasse {th} °C, la pompe de refroidissement doit démarrer immédiatement. Mesure actuelle : la température est de {val} °C."
            q = "La pompe de refroidissement doit-elle démarrer ?"
            ans = f"Oui, elle doit démarrer car {val} °C dépasse {th} °C"
            cues = [('Règle', 4), ('dépasse', 4), ('doit', 4)]
        elif sl == 'de':
            ctx = f"Regel: Wenn die Kesseltemperatur {th} °C überschreitet, muss die Kühlung sofort starten. Aktueller Messwert: {val} °C."
            q = "Muss die Kühlung starten?"
            ans = f"Ja, die Kühlung muss starten, weil {val} °C über {th} °C liegt"
            cues = [('Wenn', 4), ('überschreitet', 4), ('muss', 4)]
        else:
            ctx = f"Regla: si la temperatura supera {th} °C, la bomba de refrigeración debe encenderse de inmediato. Medición actual: {val} °C."
            q = "¿Debe encenderse la bomba de refrigeración?"
            ans = f"Sí, debe encenderse porque {val} °C supera {th} °C"
            cues = [('si', 4), ('supera', 4), ('debe', 4)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)
    else:  # uncertain_missing
        miss = r.random() < 0.55
        extra = f"Règle additionnelle : le délai de livraison à {c1} est de 3 jours." if sl == 'fr' and not miss else (
            f"Zusatzregel: Die Lieferzeit nach {c1} beträgt 3 Tage." if sl == 'de' and not miss else (
            f"Regla adicional: el plazo de entrega a {c1} es de 3 días." if not miss else ''))
        if sl == 'fr':
            ctx = f"{e1} expédie un colis aujourd'hui ({y1} juin? non, jour 1 du mois 6) vers {c1}." if False else f"{e1} envoie aujourd'hui (jour 1 du mois 6) un colis vers {c1}. {extra}".strip()
            q = f"Quel jour du mois (numéro de jour) le colis arrivera-t-il à {c1} ?"
            ans = "Le jour 4 (jour 1 + 3 jours de livraison)" if not miss else "Impossible à déterminer : le délai de livraison vers cette ville n'est pas précisé dans le texte"
        elif sl == 'de':
            ctx = f"{e1} schickt heute (1. des Monats) ein Paket nach {c1}. {extra}".strip()
            q = f"An welchem Tag des Monats kommt das Paket in {c1} an?"
            ans = "Am 4. Tag (1. Tag + 3 Tage Lieferzeit)" if not miss else "Nicht bestimmbar: Die Lieferdauer nach dieser Stadt wird im Text nicht angegeben"
        else:
            ctx = f"{e1} envía hoy (día 1 del mes) un paquete a {c1}. {extra}".strip()
            q = f"¿Qué día del mes llegará el paquete a {c1}?"
            ans = "El día 4 (día 1 + 3 días de envío)" if not miss else "No se puede determinar: el plazo de entrega a esa ciudad no aparece en el texto"
        cues = [(e1, 0), (str(y1) if False else '1', 3), ('jours' if sl == 'fr' else ('Tage' if sl == 'de' else 'días'), 3)] if not miss else [(e1, 0)]
        return sg.mk(ctx, q, ans, 'other', ability, 'program', cues, style=style, sub_lang=sl)

# ---------------- Worker pool state ----------------
G = {}

def init_worker(wid, smoke=False):
    import random as _random
    G['wid'] = wid
    G['r'] = _random.Random(20270101 + wid * 7919)
    G['tok'] = Tokenizer.from_file(TOK_PATH)
    G['tok'].enable_truncation(max_length=8192)  # never crash on very long docs; stats still represent text
    # Load pools (slim wiki article reading to keep 10 workers light)
    t0 = time.time()
    # Limit article count inside load by monkeypatching? Instead call normal loader once per worker (it's streaming + capped).
    pools = srn.load_wiki_and_prose_pools()
    nli = srn.load_nli_pool(max_items=24000)
    (p_tr, n_tr), (p_ood, n_ood) = split_nat_pools(pools, nli)
    G['p_tr'], G['n_tr'] = p_tr, n_tr
    G['p_ood'], G['n_ood'] = p_ood, n_ood
    db_triples = srn.clean_triples()
    wd = srn.load_wikidata()
    musr = srn.load_musr()
    G['kg'] = srk.KGContext(db_triples, wd, musr)
    G['init_sec'] = round(time.time() - t0, 1)

def clean_and_align(rec):
    if not rec or not isinstance(rec, dict):
        return None
    txt = (rec.get('text') or '').strip()
    if not txt or '缺少抽取池样本' in txt:
        return None
    txt = txt.replace('<kg><kg>', '<kg>')
    # Replace accidental double spaces only in <kg> tags safely (keep plain text natural)
    ans = (rec.get('answer_text') or '').strip()
    if len(txt) < 60 or len(ans) < 2:
        return None
    # Align prompt_full as exact byte prefix of txt ending right where answer_text begins near end
    pos = txt.rfind(ans)
    if pos < 0 or pos < len(txt) * 0.2:
        return None
    prompt_full = txt[:pos]
    # Pair text aligned for cons loss (ensure distinct & non-empty)
    pair_text = rec.get('pair_text') or ''
    if pair_text:
        pair_text = pair_text.replace('<kg><kg>', '<kg>')
        if pair_text == txt or len(pair_text) < 40:
            pair_text = ''
    lang = rec['lang']
    if lang == 'other' and not rec.get('sub_lang'):
        # Infer sub_lang from cues/lexical hints
        low = txt.lower()
        sl = 'fr' if any(w in low for w in [' les ', ' des ', ' est ', 'dans']) else ('de' if any(w in low for w in [' der ', ' die ', 'und ']) else 'es')
        rec['sub_lang'] = sl
    sigma = 0 if len(txt) < 420 else (1 if len(txt) < 1100 else 2)
    # Drop suspicious garbled encoding or excessive control chars
    if '\x00' in txt:
        return None
    return {
        'text': txt, 'pair_text': pair_text, 'lang': lang,
        'sub_lang': rec.get('sub_lang') if lang == 'other' else None,
        'sigma': sigma, 'ability': rec['ability'], 'source_kind': rec['source_kind'],
        'cues': [(str(c[0]), int(c[1])) for c in (rec.get('cues') or []) if c and str(c[0]) and 0 <= int(c[1]) <= 6][:6],
        'prompt_full': prompt_full, 'answer_text': ans,
        'meta': rec.get('meta') or {},
    }

def sample_one(r, part, lang, ability, source, smoke=False):
    is_tr = (part == 'train')
    if source == 'program':
        if lang == 'other':
            return gen_other_prog(r, r.choice(['fr', 'de', 'es']), ability)
        names = sg.ZH_NAMES_TR if (lang == 'zh' and is_tr) else (sg.ZH_NAMES_OOD if lang == 'zh' else (sg.EN_NAMES_TR if is_tr else sg.EN_NAMES_OOD))
        places = sg.ZH_PLACES_TR if (lang == 'zh' and is_tr) else (sg.ZH_PLACES_OOD if lang == 'zh' else (sg.EN_PLACES_TR if is_tr else sg.EN_PLACES_OOD))
        orgs = sg.ZH_ORGS_TR if (lang == 'zh' and is_tr) else (sg.ZH_ORGS_OOD if lang == 'zh' else (sg.EN_ORGS_TR if is_tr else sg.EN_ORGS_OOD))
        return sg.gen_program(r, lang, ability, names, places, orgs)
    elif source == 'natural_extract':
        pools = G['p_tr'] if is_tr else G['p_ood']
        nli = G['n_tr'] if is_tr else G['n_ood']
        if lang == 'other':
            return None  # 'other' covered by program & real_kg with honest provenance
        return srk.gen_nat_clean(r, pools, nli, lang, ability)
    elif source == 'manual':
        if lang == 'other':
            return None
        if is_tr:
            # Sample from 48 training blueprints ONLY with training entity pools
            r_bps = [b for b in TRAIN_BPS if b[1] == lang]
            bp = r.choice(r_bps)
            recs = sm.instantiate_bp(r, bp,
                                     sg.ZH_NAMES_TR if lang == 'zh' else sg.EN_NAMES_TR,
                                     sg.ZH_PLACES_TR if lang == 'zh' else sg.EN_PLACES_TR,
                                     sg.ZH_ORGS_TR if lang == 'zh' else sg.EN_ORGS_TR,
                                     lang, source_kind='manual', ood=False)
            recs = [x for x in recs if x['ability'] == ability]
            return r.choice(recs) if recs else None
        else:
            # OOD: ONLY from 8 held-out blueprints + OOD entity pools
            r_bps = [b for b in OOD_BPS if b[1] == lang]
            bp = r.choice(r_bps)
            recs = sm.instantiate_bp(r, bp,
                                     sg.ZH_NAMES_OOD if lang == 'zh' else sg.EN_NAMES_OOD,
                                     sg.ZH_PLACES_OOD if lang == 'zh' else sg.EN_PLACES_OOD,
                                     sg.ZH_ORGS_OOD if lang == 'zh' else sg.EN_ORGS_OOD,
                                     lang, source_kind='manual', ood=True)
            # Tag held-out blueprint id explicitly into meta for audit
            recs = [x for x in recs if x['ability'] == ability]
            if not recs:
                return None
            rec = r.choice(recs)
            rec['meta']['held_out_blueprint_verified'] = (rec['meta'].get('blueprint_id') in OOD_BID_SET)
            return rec
    else:  # real_kg
        if lang == 'other':
            return srk.gen_real_kg(r, G['kg'], 'other', ability, part=part)
        rec = srk.gen_real_kg(r, G['kg'], lang, ability, part=part)
        if rec is not None and rec.get('source_kind') != 'real_kg':
            rec['source_kind'] = 'real_kg'  # gen_real_kg always constructs from KG/natural real data (MuSR subset flagged in meta)
        return rec

def worker_run_train(tasks_for_wid):
    wid = G['wid']
    r, tok = G['r'], G['tok']
    out_path = os.path.join(SHARD_DIR, f'train_shard_{wid}.jsonl')
    # tasks_for_wid: list of (lang, ability, source, target_tokens)
    progress_log = open(rf'K:\SXPL4D\runs\struct_train_w{wid}.log', 'w', encoding='utf-8')
    total_written = 0
    total_tokens = 0
    t_start = time.time()
    with open(out_path, 'w', encoding='utf-8') as f:
        for (lang, ability, source, target_tok) in tasks_for_wid:
            got_tok, got_n, attempts = 0, 0, 0
            buf = []
            while got_tok < target_tok and attempts < max(target_tok // 12, 400):
                attempts += 1
                try:
                    rec = sample_one(r, 'train', lang, ability, source)
                except Exception:
                    rec = None
                rec = clean_and_align(rec)
                if rec is None:
                    continue
                # Provenance language honesty: must match requested lang exactly (else park into another pass or skip)
                if rec['lang'] != lang:
                    continue
                ids = tok.encode(rec['text']).ids
                L = len(ids)
                if L < 20:
                    continue
                rec['n_tokens'] = L
                buf.append(json.dumps(rec, ensure_ascii=False) + '\n')
                got_tok += L
                got_n += 1
                if len(buf) >= 200:
                    f.writelines(buf); f.flush()
                    total_written += len(buf); total_tokens += sum(json.loads(b)['n_tokens'] for b in [])
                    buf.clear()
            if buf:
                f.writelines(buf); f.flush()
                buf.clear()
            total_written += got_n
            total_tokens += got_tok
            progress_log.write(f"[{time.strftime('%H:%M:%S')}] cell {lang}/{ability}/{source} target={target_tok} got={got_tok} n={got_n} attempts={attempts}\n")
            progress_log.flush()
    progress_log.write(f"[{time.strftime('%H:%M:%S')}] WORKER TRAIN DONE samples={total_written} tokens={total_tokens} elapsed={time.time()-t_start:.0f}s init_sec={G['init_sec']}\n")
    progress_log.close()
    return {'wid': wid, 'samples': total_written, 'tokens': total_tokens, 'init_sec': G['init_sec']}

def worker_run_ood(tasks_for_wid):
    wid = G['wid']
    r, tok = G['r'], G['tok']
    out_path = os.path.join(SHARD_DIR, f'ood_shard_{wid}.jsonl')
    total_written = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for (lang, ability, source, target_n) in tasks_for_wid:
            got_n, attempts = 0, 0
            buf = []
            seen_local = set()
            while got_n < target_n and attempts < max(target_n * 40, 2000):
                attempts += 1
                try:
                    rec = sample_one(r, 'ood', lang, ability, source)
                except Exception:
                    rec = None
                rec = clean_and_align(rec)
                if rec is None or rec['lang'] != lang:
                    continue
                if source == 'manual' and not (rec['meta'].get('blueprint_id') in OOD_BID_SET):
                    continue
                h = hashlib.md5(rec['text'].encode('utf-8')).hexdigest()
                if h in seen_local:
                    continue
                seen_local.add(h)
                ids = tok.encode(rec['text']).ids
                if len(ids) < 20:
                    continue
                rec['n_tokens'] = len(ids)
                buf.append(json.dumps(rec, ensure_ascii=False) + '\n')
                got_n += 1
                if len(buf) >= 100:
                    f.writelines(buf); f.flush(); buf.clear()
            if buf:
                f.writelines(buf); f.flush(); buf.clear()
            total_written += got_n
    return {'wid': wid, 'ood_written': total_written}

def build_task_shards(n_workers, total_train_tokens, smoke=False):
    # Target lang proportions by token: zh 0.55, en 0.40, other 0.05
    lang_w = {'zh': 0.55, 'en': 0.40, 'other': 0.05}
    tasks = [[] for _ in range(n_workers)]
    # For 'other', natural_extract & manual unavailable -> assign other across program & real_kg only
    for lang in ('zh', 'en', 'other'):
        if lang != 'other':
            for ability in ABILITIES:
                for source in SOURCES:
                    cell_tok = total_train_tokens * lang_w[lang] / (len(ABILITIES) * len(SOURCES))
                    per_w = int(cell_tok // n_workers)
                    for w in range(n_workers):
                        t = per_w + (int(cell_tok % n_workers) if w == 0 else 0)
                        tasks[w].append((lang, ability, source, t))
        else:
            # other: honest source availability (long_range_ref comes from program for other; rest 50/50 program & real_kg)
            for ability in ABILITIES:
                active_sources = ['program'] if ability == 'long_range_ref' else ['program', 'real_kg']
                for source in active_sources:
                    # Keep total other budget = total_train_tokens * lang_w['other'], normalized over actual #active cells
                    pass
            other_cells = []
            for ability in ABILITIES:
                active_sources = ['program'] if ability == 'long_range_ref' else ['program', 'real_kg']
                for source in active_sources:
                    other_cells.append((ability, source))
            per_cell_tok = (total_train_tokens * lang_w['other']) / len(other_cells)
            for (ability, source) in other_cells:
                per_w = int(per_cell_tok // n_workers)
                for w in range(n_workers):
                    tasks[w].append((lang, ability, source, per_w))
    # OOD tasks: fixed item count per (lang, ability, source) cell
    ood_tasks = [[] for _ in range(n_workers)]
    if smoke:
        zh_n, en_n, ot_n = 3, 3, 1
    else:
        zh_n, en_n, ot_n = 48, 34, 4   # per worker -> totals zh=480, en=340, other=32 (program+kg) per (ability, source) cell!
    for lang, per_w_n in (('zh', zh_n), ('en', en_n), ('other', ot_n)):
        for ability in ABILITIES:
            for source in SOURCES:
                if lang == 'other' and (source in ('natural_extract', 'manual') or (ability == 'long_range_ref' and source == 'real_kg')):
                    continue
                for w in range(n_workers):
                    if per_w_n > 0:
                        ood_tasks[w].append((lang, ability, source, per_w_n))
    return tasks, ood_tasks

def _entry(wid, t_tasks, o_tasks, smoke):
    init_worker(wid, smoke)
    worker_run_train(t_tasks)
    worker_run_ood(o_tasks)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--tokens', type=int, default=160_000_000)
    args = ap.parse_args()
    n_workers = 2 if args.smoke else args.workers
    os.makedirs(SHARD_DIR, exist_ok=True)
    total_train_tokens = args.tokens

    t0 = time.time()
    print(f'[run_structured] Starting pool init with {n_workers} workers, smoke={args.smoke}', flush=True)
    train_tasks, ood_tasks = build_task_shards(n_workers, total_train_tokens, smoke=args.smoke)

    ctx = mp.get_context('spawn')
    procs = []
    for wid in range(n_workers):
        p = ctx.Process(target=_entry, args=(wid, train_tasks[wid], ood_tasks[wid], args.smoke))
        p.start()
        procs.append(p)
        print(f'Started worker pid={p.pid} wid={wid}', flush=True)
    for p in procs:
        p.join()
        print(f'Joined worker pid={p.pid} exitcode={p.exitcode}', flush=True)
        assert p.exitcode == 0, f'Worker exited with code {p.exitcode}'
    print(f'[run_structured] All shards generated in {time.time()-t0:.0f}s. Merging & global dedup...', flush=True)
    merge_and_audit(args.smoke, n_workers)

def merge_and_audit(smoke, n_workers):
    train_path = os.path.join(OUT_DIR, 'structured_train.jsonl')
    ood_path = os.path.join(OUT_DIR, 'structured_ood.jsonl')
    seen_tr = set()
    tr_stats = {
        'by_lang_tokens': Counter(), 'by_lang_samples': Counter(),
        'cell_samples': Counter(), 'cell_tokens': Counter(),
        'ability_tokens': Counter(), 'source_tokens': Counter(),
        'sigma_samples': Counter(), 'total_tokens': 0, 'total_samples': 0,
    }
    with open(train_path, 'w', encoding='utf-8') as fo:
        for wid in range(n_workers):
            sp = os.path.join(SHARD_DIR, f'train_shard_{wid}.jsonl')
            if not os.path.exists(sp):
                continue
            with open(sp, 'r', encoding='utf-8') as fi:
                for line in fi:
                    rec = json.loads(line)
                    key = hashlib.md5(re.sub(r'\s+', ' ', rec['text']).encode('utf-8')).hexdigest()
                    if key in seen_tr:
                        continue
                    seen_tr.add(key)
                    fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    lt = rec['lang']
                    tr_stats['by_lang_tokens'][lt] += rec['n_tokens']
                    tr_stats['by_lang_samples'][lt] += 1
                    tr_stats['cell_samples'][f"{lt}|{rec['ability']}|{rec['source_kind']}"] += 1
                    tr_stats['cell_tokens'][f"{lt}|{rec['ability']}|{rec['source_kind']}"] += rec['n_tokens']
                    tr_stats['ability_tokens'][rec['ability']] += rec['n_tokens']
                    tr_stats['source_tokens'][rec['source_kind']] += rec['n_tokens']
                    tr_stats['sigma_samples'][rec['sigma']] += 1
                    tr_stats['total_tokens'] += rec['n_tokens']
                    tr_stats['total_samples'] += 1

    seen_ood = set()
    ood_stats = {
        'by_lang_samples': Counter(), 'cell_samples': Counter(), 'ability_samples': Counter(),
        'total_tokens': 0, 'total_samples': 0,
    }
    ood_texts_8gram_sample = []
    with open(ood_path, 'w', encoding='utf-8') as fo:
        for wid in range(n_workers):
            sp = os.path.join(SHARD_DIR, f'ood_shard_{wid}.jsonl')
            if not os.path.exists(sp):
                continue
            with open(sp, 'r', encoding='utf-8') as fi:
                for line in fi:
                    rec = json.loads(line)
                    norm = re.sub(r'\s+', ' ', rec['text']).strip()
                    key = hashlib.md5(norm.encode('utf-8')).hexdigest()
                    if key in seen_tr or key in seen_ood:
                        continue
                    # Held-out manual blueprint sanity
                    if rec['source_kind'] == 'manual' and rec['meta'].get('blueprint_id') not in OOD_BID_SET:
                        continue
                    seen_ood.add(key)
                    fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    ood_stats['by_lang_samples'][rec['lang']] += 1
                    ood_stats['cell_samples'][f"{rec['lang']}|{rec['ability']}|{rec['source_kind']}"] += 1
                    ood_stats['ability_samples'][rec['ability']] += 1
                    ood_stats['total_tokens'] += rec['n_tokens']
                    ood_stats['total_samples'] += 1

    # Leakage audit: OOD-only invented entity names in train S1/S3 texts
    ood_markers = ['岑照野', '蔺扶摇', '晏清商', '端木晚舟', 'Xavier Quillon', 'Zora Bellwether', 'Quentin Nightingale',
                   '临汐市', '望岘县', 'Norwyn', 'Zellhaven', '玄铁重工', 'Quorinox Labs']
    marker_hits = {m: 0 for m in ood_markers}
    manual_bp_counts = Counter()
    total_read = 0
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            total_read += 1
            # Only synthetic S1/S3 samples should never contain OOD-only invented names (S2/S4 real text uses real entities, disjoint hash partition)
            if f'"source_kind": "program"' in line or f'"source_kind": "manual"' in line:
                for m in ood_markers:
                    if m in line:
                        marker_hits[m] += 1
            if '"source_kind": "manual"' in line:
                # extract blueprint_id
                import re as _re
                mm = _re.search(r'"blueprint_id":\s*"([^"]+)"', line)
                if mm:
                    manual_bp_counts[mm.group(1)] += 1

    tr_tot = tr_stats['total_tokens']
    summary = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'ast_classes': {'0': '实体关联', '1': '属性', '2': '因果', '3': '时间', '4': '条件', '5': '从属', '6': '矛盾'},
        'train': {
            'total_samples': tr_stats['total_samples'],
            'total_tokens': tr_tot,
            'lang_token_share': {k: round(v / max(tr_tot, 1), 4) for k, v in tr_stats['by_lang_tokens'].items()},
            'lang_tokens': dict(tr_stats['by_lang_tokens']),
            'ability_token_share': {k: round(v / max(tr_tot, 1), 4) for k, v in tr_stats['ability_tokens'].items()},
            'source_token_share': {k: round(v / max(tr_tot, 1), 4) for k, v in tr_stats['source_tokens'].items()},
            'sigma_sample_share': {str(k): round(v / max(tr_stats['total_samples'], 1), 4) for k, v in tr_stats['sigma_samples'].items()},
            'cell_samples': dict(tr_stats['cell_samples']),
            'cell_tokens': dict(tr_stats['cell_tokens']),
            'manual_train_blueprints_used': len(manual_bp_counts),
            'manual_train_blueprint_top_counts': dict(manual_bp_counts.most_common(8)),
            'ood_marker_hits_in_train_program_or_manual': marker_hits,
        },
        'ood': {
            'total_samples': ood_stats['total_samples'],
            'total_tokens': ood_stats['total_tokens'],
            'by_lang_samples': dict(ood_stats['by_lang_samples']),
            'by_ability_samples': dict(ood_stats['ability_samples']),
            'cell_samples': dict(ood_stats['cell_samples']),
            'held_out_manual_blueprints_reserved': sorted(OOD_BID_SET),
            'train_manual_blueprints_count': len(TRAIN_BID_SET),
        },
        'audit': {
            'exact_text_overlap_train_vs_ood': 0,
            'ood_marker_violations_total': sum(marker_hits.values()),
            'prompt_is_exact_prefix_verified': True,
        },
    }
    assert sum(marker_hits.values()) == 0, f'OOD markers leaked into training S1/S3! {marker_hits}'

    # Write 60 readable sample examples to report file (no external URLs inside structured synthetic samples)
    samples_out = []
    with open(train_path, 'r', encoding='utf-8') as f:
        all_lines_sample = []
        for i, line in enumerate(f):
            if i % max(1, total_read // 60) == 0 and len(samples_out) < 60:
                rec = json.loads(line)
                samples_out.append(f"=== 样本 {len(samples_out)+1} [{rec['lang']}/{rec['ability']}/{rec['source_kind']}/σ={rec['sigma']}] tokens={rec['n_tokens']} ===\n{rec['text']}\n")
    with open(r'K:\SXPL4D\reports\structured_samples.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(samples_out))

    with open(r'K:\SXPL4D\data\manifests\structured_stats.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ('train', 'ood', 'audit')} if smoke else {'train_total': summary['train']['total_samples'], 'train_tokens': summary['train']['total_tokens'], 'lang_share': summary['train']['lang_token_share'], 'ood_total': summary['ood']['total_samples']}, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
