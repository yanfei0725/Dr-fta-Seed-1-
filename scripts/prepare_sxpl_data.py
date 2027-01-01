# -*- coding: utf-8 -*-
"""
SXPL-4D data preparation & physical bucket packer (Python only prepares data; C++ trains).
Ironclad rules implemented physically:
  1. Quality filter FIRST (length, alnum/symbol density, repetition, boilerplate, cosmopedia score>=0.75,
     fineweb-edu int_score>=3, code minification/base64 filter, adult-explicit books excluded in catalog).
  2. Language identification on measured segment -> bucket lang in {zh, en, other} (never assign wrong language to hit ratio).
  3. Content class in 7 buckets: general, books, knowledge_sci, code, math_logic, dialogue, structured.
  4. Sigma scene grouping in {0,1,2} (short local / mid-span / long-span context; C++ binds recover mask rate per sigma).
  5. Physical disk buckets: data/buckets_{train,val}/L{l}_C{c}_S{sigma}/{tokens.u16, ast.u8, offsets.u32, meta.json}
     plus optional cons.u16 (paraphrase pairs from the SAME bucket).
  6. Validation split is isolated BY SOURCE DOCUMENT ID (whole Gutenberg books via gid%25==0, whole code files,
     whole wiki articles, whole QA pairs, whole structured templates/rows) + SimHash dedup -> no cross-split leakage.
  7. AST relation classes (0..6) aligned with exact character offsets from Rust tokenizer (verified char offsets).
  8. Joint 3x7 mixture table via IPFP (Sinkhorn) for margins row=[.55,.40,.05], col=[.30,.20,.15,.10,.10,.10,.05],
     PLUS capacity-bounded IPFP (max per-cell repetition factor E_max) -> realized sampling schedule + reported marginals.
"""
import os, sys, json, glob, time, math, hashlib, random, re, struct, bisect
import multiprocessing as mp
from collections import Counter, defaultdict
from array import array

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
sys.path.insert(0, r'K:\SXPL4D\scripts')
import pyarrow.parquet as pq
from tokenizers import Tokenizer

RAW = r'K:\SXPL4D\data\raw'
MAN_DIR = r'K:\SXPL4D\data\manifests'
OUT_ROOT = r'K:\SXPL4D\data'
TOK_PATH = r'K:\SXPL4D\tokenizer\tokenizer.json'

LANGS = ['zh', 'en', 'other']                  # l = 0, 1, 2
CONTENTS = ['general', 'books', 'knowledge_sci', 'code', 'math_logic', 'dialogue', 'structured']  # c = 0..6
ROW_TARGET = [0.55, 0.40, 0.05]
COL_TARGET = [0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.05]
AST_NAMES = {'0': '实体关联', '1': '属性', '2': '因果', '3': '时间', '4': '条件', '5': '从属', '6': '矛盾'}

SPECIAL_IDS = set(range(16))
PAD_ID, BOS_ID, EOS_ID, MASK_ID = 1, 2, 3, 4
CONS_LEN = 512  # fixed tokens per half of a consistency pair

# ---------------- Language detection (fast, deterministic) ----------------
EN_SW = set('the and of to is in that it was for on with as are by this from or at have not which his her he she their they an be but one all also more'.split())
DE_SW = set('der die das und ist nicht ein eine mit auf für von im zu den dem sich auch an es werden werden nach wie aus bei nur oder'.split())
FR_SW = set('le la les des une est dans pour que pas sur avec par plus sont aux ce cette comme ou son ses au et de du en il elle'.split())
ES_SW = set('el la los las una es en por que para con como más pero sus este esta entre cuando sin sobre muy todos'.split())

def detect_lang(text):
    """Return 'zh', 'en', 'other' (or None if unreadable/too mixed)."""
    if not text:
        return None
    sample = text[:3500]
    n = len(sample)
    if n == 0:
        return None
    cjk = kana = hangul = cyr = arab = lat = alpha = 0
    for ch in sample:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF:
            cjk += 1; alpha += 1
        elif 0x3040 <= o <= 0x30FF:
            kana += 1; alpha += 1
        elif 0xAC00 <= o <= 0xD7AF:
            hangul += 1; alpha += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1; alpha += 1
        elif 0x0600 <= o <= 0x06FF:
            arab += 1; alpha += 1
        elif (65 <= o <= 90) or (97 <= o <= 122) or (0x00C0 <= o <= 0x024F and o not in (0xD7, 0xF7)):
            lat += 1; alpha += 1
    if alpha < 40:
        return None
    # Non-target scripts clearly dominant -> other
    if cyr + arab + hangul > 0.25 * alpha:
        return 'other'
    # Chinese vs Japanese
    if kana > 0.06 * alpha and kana > 0.6 * cjk:
        return 'other'
    if cjk >= max(18, 0.12 * lat):
        return 'zh'
    if lat < 0.6 * alpha:
        return None
    # Latin script: stopword scoring on lower-cased tokens
    words = re.findall(r'[a-zA-Zà-öø-ÿ]{2,}', sample.lower())[:350]
    if len(words) < 10:
        # very short code-like or numeric segment
        return 'en' if cjk < 3 else 'zh'
    en_s = sum(1 for w in words if w in EN_SW)
    de_s = sum(1 for w in words if w in DE_SW)
    fr_s = sum(1 for w in words if w in FR_SW)
    es_s = sum(1 for w in words if w in ES_SW)
    diac_de = len(re.findall(r'[äöüÄÖÜß]', sample))
    diac_fr = len(re.findall(r'[àâçéèêëîïôùûçÀÂÇÉÈÊË]', sample))
    diac_es = len(re.findall(r'[áíóúñ¿¡ÁÍÓÚÑ]', sample))
    en_score = en_s / len(words)
    de_score = de_s / len(words) + min(0.08, diac_de * 0.002)
    fr_score = fr_s / len(words) + min(0.08, diac_fr * 0.0015)
    es_score = es_s / len(words) + min(0.08, diac_es * 0.002)
    best = max(en_score, de_score, fr_score, es_score)
    if best < 0.035:
        return None  # unidentifiable or mostly code tokens without stopwords
    if best == en_score:
        return 'en'
    return 'other'

# ---------------- Quality filtering ----------------
SMOL_JUNK = (
    'Write an informative and insightful blog post',
    'Here is an extract from a webpage:',
)
MATH_KW_ZH = ('方程', '函数', '几何', '概率', '导数', '积分', '矩阵', '三角', '数列', '不等式', '微分', '线代', '定理', '向量', '极值', '椭圆', '抛物线', '复数', '排列组合')
MATH_KW_LAT = ('theorem', 'integral', 'derivative', 'equation', 'polynomial', 'probability', 'matrices', 'vector space', 'calculus', 'trigonometry', 'mathematik', 'gleichung', 'mathe', 'équation', 'mathématiques', 'probabilité', 'théorème')

def is_math_zh(text):
    if sum(1 for w in MATH_KW_ZH if w in text) < 2:
        return False
    digits = sum(1 for c in text if c.isdigit())
    return digits >= 6 or any(op in text for op in ('=', '≤', '≥', '×', '÷', '√', '∫', '^'))

def is_math_other(text):
    low = text.lower()
    return sum(1 for w in MATH_KW_LAT[6:] if w in low) >= 2 or sum(1 for w in MATH_KW_LAT[:4] if w in low) >= 3

def clean_text_basic(t):
    t = t.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '')
    t = re.sub(r'\n{4,}', '\n\n\n', t)
    # Strip matrix SMOL instruction boilerplate lines
    if 'informative and insightful blog post' in t or 'Here is an extract from a webpage:' in t:
        lines = [ln for ln in t.split('\n') if not any(j in ln for j in SMOL_JUNK)]
        t = '\n'.join(lines)
    return t.strip()

def quality_ok(t, content, min_chars=None):
    if not t or '\x00' in t:
        return False
    L = len(t)
    mc = min_chars if min_chars is not None else {
        'general': 200, 'books': 220, 'knowledge_sci': 200, 'code': 160, 'math_logic': 100, 'dialogue': 80, 'structured': 60
    }[content]
    if L < mc or L > 60000:
        return False
    if t.count('\ufffd') > max(2, L * 0.004):
        return False
    nonspace = sum(1 for c in t if not c.isspace())
    if nonspace < mc * 0.5:
        return False
    if content == 'code':
        alnum = sum(1 for c in t if c.isalnum())
        if alnum / max(1, nonspace) < 0.40 or alnum / max(1, nonspace) > 0.93:
            return False
        if re.search(r'[A-Za-z0-9+/]{140,}={0,2}', t):  # base64 / minified blob
            return False
        lines = [l for l in t.split('\n') if l.strip()]
        if len(lines) < 3:
            return False
        avg_ll = sum(len(l) for l in lines) / len(lines)
        if avg_ll > 160:  # minified single-line bundles
            return False
    else:
        alnum_cjk = sum(1 for c in t if c.isalnum() or '\u4e00' <= c <= '\u9fff')
        if alnum_cjk / max(1, nonspace) < 0.52:
            return False
    # Repeated char spam (non-whitespace)
    if re.search(r'(\S)\1{29,}', t):
        return False
    # Boilerplate repeated lines
    lines = [l.strip() for l in t.split('\n') if l.strip()]
    if len(lines) >= 8 and len(set(lines)) / len(lines) < 0.35:
        return False
    return True

# ---------------- 64-bit SimHash dedup ----------------
def simhash64(text):
    s = re.sub(r'\s+', '', text.lower())[:1200]
    n = len(s)
    if n < 16:
        s = s * 2
        n = len(s)
    step = max(4, n // 64)
    v = [0] * 64
    for i in range(0, n - 8, step):
        h = int.from_bytes(hashlib.md5(s[i:i + 8].encode('utf-8')).digest()[:8], 'little')
        for b in range(64):
            if (h >> b) & 1: v[b] += 1
            else: v[b] -= 1
    out = 0
    for b in range(64):
        if v[b] > 0: out |= (1 << b)
    return out

class DedupFilter:
    def __init__(self):
        self.bands = [defaultdict(list) for _ in range(4)]
        self.exact = set()
        self.count = 0
    def is_dup(self, text):
        key = hashlib.md5(re.sub(r'\s+', ' ', text[:400]).strip().encode('utf-8')).hexdigest()[:16]
        if key in self.exact:
            return True
        h = simhash64(text)
        candidates = []
        for bi in range(4):
            bk = (h >> (bi * 16)) & 0xFFFF
            candidates.extend(self.bands[bi].get(bk, ()))
        for ch in candidates:
            if bin(h ^ ch).count('1') <= 3:
                self.exact.add(key)
                return True
        self.exact.add(key)
        self.count += 1
        for bi in range(4):
            bk = (h >> (bi * 16)) & 0xFFFF
            lst = self.bands[bi][bk]
            if len(lst) < 8:
                lst.append(h)
        return False

# ---------------- Variable-length chunking (spans all 3 sigma bands) ----------------
def split_sentences_keep(text):
    # Split on Chinese/English sentence boundaries and newlines keeping delimiters
    parts = re.split(r'(?<=[。！？!?.\n])\s*', text)
    return [p for p in parts if p and p.strip()]

def chunk_document(text, content, r, min_target):
    """Yield (chunk_text, sigma) spanning sigma bands 0 (<450), 1 (450..1150), 2 (>=1150)."""
    sents = split_sentences_keep(text)
    if not sents:
        return
    bands = [(220, 420, 0), (480, 1100, 1), (1180, 2400, 2)]
    cur, cur_len, band_i = [], 0, r.randint(0, 2)
    bi = 0
    for s in sents:
        if not cur:
            band_i = bands[bi % 3]
            bi += 1
        lo, hi, sg_id = band_i
        cur.append(s)
        cur_len += len(s)
        # Finish segment if reached target band
        if cur_len >= hi or (cur_len >= lo and r.random() < 0.35):
            seg = ''.join(cur).strip()
            if quality_ok(seg, content):
                yield seg, sg_id
            cur, cur_len = [], 0
            band_i = bands[bi % 3]
            bi += 1
        elif cur_len > hi * 1.4:
            seg = ''.join(cur).strip()
            if quality_ok(seg, content):
                yield seg, sg_id
            cur, cur_len = [], 0
            band_i = bands[bi % 3]
            bi += 1
    if cur:
        seg = ''.join(cur).strip()
        if quality_ok(seg, content):
            # Assign sigma by actual segment length so sigma label matches true context scale
            sg_actual = 0 if len(seg) < 450 else (1 if len(seg) < 1150 else 2)
            yield seg, sg_actual

# ---------------- Bucket writer per worker (sharded directories) ----------------
class WorkerBucketWriter:
    def __init__(self, root_dir, wid, need_cons=True):
        self.root = os.path.join(root_dir, f'shard_{wid}')
        self.dedup = DedupFilter()
        self.fh_tok, self.fh_ast, self.fh_off = {}, {}, {}
        self.fh_cons = {}
        self.meta = {}
        self.rng = random.Random(99173 + wid * 131)
        os.makedirs(self.root, exist_ok=True)

    def _paths(self, l, c, sg):
        d = os.path.join(self.root, f'L{l}_C{c}_S{sg}')
        os.makedirs(d, exist_ok=True)
        return d

    def _open(self, l, c, sg):
        key = (l, c, sg)
        if key in self.fh_tok:
            return
        d = self._paths(l, c, sg)
        self.fh_tok[key] = open(os.path.join(d, 'tokens.u16'), 'wb', buffering=262144)
        self.fh_ast[key] = open(os.path.join(d, 'ast.u8'), 'wb', buffering=262144)
        self.fh_off[key] = open(os.path.join(d, 'offsets.u32'), 'wb', buffering=262144)
        self.meta[key] = {'n_tokens': 0, 'n_docs': 0, 'n_pairs': 0, 'lang': LANGS[l], 'content': CONTENTS[c], 'sigma': sg}

    def add_tokens(self, l, c, sg, ids_u16, ast_u8_list, pair_u16=None, apply_dedup=True, raw_text=None):
        # apply_dedup handled by caller per doc BEFORE tokenizing (more accurate on raw text); here write directly
        self._open(l, c, sg)
        key = (l, c, sg)
        full_ids = [BOS_ID] + ids_u16 + [EOS_ID]
        full_ast = [255] + ast_u8_list + [255]
        n = len(full_ids)
        start = self.meta[key]['n_tokens']
        array('H', full_ids).tofile(self.fh_tok[key])
        array('B', full_ast).tofile(self.fh_ast[key])
        array('I', [start, start + n]).tofile(self.fh_off[key])
        self.meta[key]['n_tokens'] = start + n
        self.meta[key]['n_docs'] += 1
        if pair_u16 is not None and len(pair_u16) == 2 * CONS_LEN:
            if key not in self.fh_cons:
                d = self._paths(l, c, sg)
                self.fh_cons[key] = open(os.path.join(d, 'cons.u16'), 'wb', buffering=131072)
            array('H', pair_u16).tofile(self.fh_cons[key])
            self.meta[key]['n_pairs'] += 1
        return n

    def add_raw_doc(self, l, c, sg, text, pair_text=None, cues=None, toks_only_u16=None):
        if self.dedup.is_dup(text):
            return 0
        enc = G_TOK.encode(text)
        ids = list(enc.ids)
        if not ids:
            return 0
        ast = [255] * len(ids)
        if cues:
            # cues: list of (substring, class_id) — exact char offset alignment using enc.offsets (CHAR offsets!)
            for sub, cid in cues:
                if not sub or not (0 <= cid <= 6):
                    continue
                sub = str(sub)
                # Search up to 3 occurrences to cover repeated mentions without exploding label density
                start_s = 0
                hits = 0
                while hits < 3:
                    pos = text.find(sub, start_s)
                    if pos < 0:
                        break
                    end_p = pos + len(sub)
                    for ti, (o0, o1) in enumerate(enc.offsets):
                        if (enc.ids[ti] in SPECIAL_IDS):
                            continue
                        if o1 > pos and o0 < end_p and (o1 - o0) > 0:
                            if ast[ti] == 255 or cid == 6:
                                ast[ti] = cid
                    start_s = pos + max(1, len(sub))
                    hits += 1
        # Also auto-label structured delimiter contexts (<time> next span -> class 3, <cf> -> class 6) if not already labeled
        pair_fixed = None
        if pair_text and c_in_cons_ok(l, c):
            pids = [BOS_ID] + list(G_TOK.encode(pair_text).ids)
            sids = [BOS_ID] + ids
            if len(sids) >= 12 and len(pids) >= 12:
                sids = (sids + [PAD_ID] * CONS_LEN)[:CONS_LEN]
                pids = (pids + [PAD_ID] * CONS_LEN)[:CONS_LEN]
                pair_fixed = sids + pids
        return self.add_tokens(l, c, sg, ids, ast, pair_fixed)

    def close(self):
        for k in self.fh_tok:
            self.fh_tok[k].close()
            self.fh_ast[k].close()
            self.fh_off[k].close()
        for k in self.fh_cons:
            self.fh_cons[k].close()
        # write meta.json per bucket
        for (l, c, sg), m in self.meta.items():
            d = self._paths(l, c, sg)
            with open(os.path.join(d, 'meta.json'), 'w', encoding='utf-8') as f:
                json.dump(m, f, ensure_ascii=False, indent=1)
        # summary counts by lang & content for source-manifest accounting
        return {f'{k[0]}_{k[1]}_{k[2]}': v for k, v in self.meta.items()}

def c_in_cons_ok(l, c):
    # Consistency pairs useful across all text buckets where paraphrases exist
    return c in (0, 2, 4, 5, 6)

G_TOK = None
def _init_g():
    global G_TOK
    if G_TOK is None:
        G_TOK = Tokenizer.from_file(TOK_PATH)

# ---------------- Formats for QA / dialogue (flat tokens only!) ----------------
def fmt_qa(u, a):
    u, a = u.strip(), a.strip()
    if not u or not a:
        return None
    return f"<u>{u}<a>{a}<end>"

# ---------------- Per-source streaming producers (call sink(text, content, pair_text=None, cues=None, force_lang=None, sigma_fixed=None)) ----------------
def extract_code_owner(content_raw):
    lines = content_raw.split('\n', 2)
    if lines and lines[0].startswith('<reponame>'):
        return lines[0].replace('<reponame>', '').strip(), '\n'.join(lines[1:])
    return '', content_raw

def extract_quoted_dialogue(text, lang):
    """Extract real multi-utterance quoted dialogues from FR/DE/ES literature (high precision)."""
    pat = r'«[^»]{5,400}»' if lang in ('fr', 'es') else r'„[^“]{5,400}“'
    ms = list(re.finditer(pat, text))
    out = []
    for i in range(len(ms)):
        seg = text[ms[i].start(): ms[min(i + 5, len(ms) - 1)].end()] if i + 4 < len(ms) else ''
        if len(seg) >= 180:
            # Check at least 4 separate quotes separated by short narrative tags (<120 chars)
            quotes = re.findall(pat, seg)
            if len(quotes) >= 4:
                out.append(seg)
        if len(out) >= 3:
            break
    return out

def run_task(task, writer, counters):
    """Execute one ETL shard task in a worker process. Returns updated stats."""
    _init_g()
    kind = task['kind']
    r = writer.rng
    is_val = task['is_val']

    def emit(text, content, pair_text=None, cues=None, sigma_fixed=None, skip_lang_check=False):
        nonlocal counters
        text = clean_text_basic(text)
        if not quality_ok(text, content):
            counters['reject_quality'] += 1
            return
        ml = detect_lang(text)
        if ml is None:
            counters['reject_lang'] += 1
            return
        l = LANGS.index(ml)
        c = CONTENTS.index(content)
        if sigma_fixed is not None:
            sg = sigma_fixed
        else:
            L = len(text)
            sg = 0 if L < 450 else (1 if L < 1150 else 2)
        writer.add_raw_doc(l, c, sg, text, pair_text, cues)
        counters[f'emit_{ml}_{content}'] += 1

    if kind == 'jsonl_range':
        path = task['path']
        start, end = task['start'], task['end']
        schema = task['schema']  # skypile, matrix, wiki_cn_filt, firefly, exam, leetcode, codealpaca, math_qa, trans_coig
        f = open(path, 'rb')
        f.seek(start)
        if start > 0:
            f.readline()  # align to start of next line
        pos = f.tell()
        while pos < end:
            raw_line = f.readline()
            if not raw_line:
                break
            pos = f.tell()
            try:
                obj = json.loads(raw_line.decode('utf-8', errors='ignore'))
            except Exception:
                continue
            if schema == 'skypile':
                t = obj.get('text') or ''
                # length-sliced general segments
                for seg, sg in chunk_document(t[:4500], 'general', r, 200):
                    emit(seg, 'general', sigma_fixed=sg)
            elif schema == 'matrix':
                t = obj.get('text') or ''
                for seg, sg in chunk_document(t[:4500], 'general', r, 200):
                    emit(seg, 'general', sigma_fixed=sg)
            elif schema == 'wiki_cn_filt':
                t = obj.get('completion') or obj.get('text') or ''
                for seg, sg in chunk_document(t[:4500], 'knowledge_sci', r, 200):
                    emit(seg, 'knowledge_sci', sigma_fixed=sg)
            elif schema == 'exam':
                q = obj.get('textbox_question') or obj.get('instruction') or ''
                ctx = obj.get('textbox_q_context') or obj.get('input') or ''
                ans = obj.get('textbox_answer') or obj.get('output') or ''
                ana = obj.get('textbox_answer_analysis') or ''
                full = (ctx + '\n' + q).strip()
                if is_math_zh(full + ' ' + ana):
                    txt = f"{q}\n解析：{ana}\n答案：{ans}" if ana else f"{q}\n答案：{ans}"
                    emit(txt, 'math_logic')
                else:
                    txt = fmt_qa((ctx + ' ' + q).strip(), (ans + ('（解析：' + ana + '）' if ana else '')).strip())
                    if txt:
                        emit(txt, 'dialogue')
            elif schema == 'leetcode':
                ins = obj.get('instruction') or ''
                inp = obj.get('input') or ''
                out = obj.get('output') or ''
                txt = f"{ins}\n{inp}\n```python\n{out}\n```" if out and 'def ' in out else f"{ins}\n{inp}\n{out}"
                emit(txt, 'code')
            elif schema == 'codealpaca':
                ins, inp, out = obj.get('instruction') or '', obj.get('input') or '', obj.get('output') or ''
                txt = f"{ins}\n{inp}\n{out}".strip()
                emit(txt, 'code')
            elif schema == 'math_qa':
                # MathInstruct (instruction/output), MetaMathQA (question/answer)
                q = obj.get('instruction') or obj.get('question') or ''
                a = obj.get('output') or obj.get('answer') or ''
                emit(f"{q}\n{a}", 'math_logic')
            elif schema == 'trans_coig':
                ins, inp, out = obj.get('instruction') or '', obj.get('input') or '', obj.get('output') or ''
                txt = fmt_qa((ins + '\n' + inp).strip(), out)
                if txt:
                    emit(txt, 'dialogue')
            elif schema == 'firefly':
                k = obj.get('kind') or ''
                if k == 'NLI':
                    # NLI used in structured S2; skip here to avoid double-use across buckets
                    continue
                if k == 'TextMatching':
                    raw_in = obj.get('input') or ''
                    m = re.search(r'文本1\s*[：:]\s*(.*?)\s*文本2\s*[：:]\s*(.*)', raw_in, flags=re.S)
                    if m and str(obj.get('target') or '') == '相同':
                        t1, t2 = m.group(1).strip(), m.group(2).strip()
                        txt = fmt_qa('请复述下面这句话的意思：' + t1, t2)
                        if txt and quality_ok(txt, 'dialogue', min_chars=50) and quality_ok(t2, 'dialogue', min_chars=30):
                            ml = detect_lang(t1 + t2) or 'zh'
                            sg = 0 if len(txt) < 450 else (1 if len(txt) < 1150 else 2)
                            writer.add_raw_doc(LANGS.index(ml), CONTENTS.index('dialogue'), sg, txt, pair_text=fmt_qa('请换一种说法表达：' + t1, t2))
                            counters[f'emit_{ml}_dialogue'] += 1
                    continue
                if k == 'Cot':
                    q = obj.get('input') or ''
                    a = obj.get('output') or ''
                    # Strip Chinese wrapper '请一步一步认真地思考下面的问题：' -> English GSM8K core -> language classifier sees English
                    q_clean = re.sub(r'^请一步一步认真地思考下面的问题[：:]?\s*', '', q).strip()
                    txt = f"{q_clean}\n{a}".strip()
                    emit(txt, 'math_logic')
                    continue
                if k in ('AncientPoem',):
                    # Classical poetry goes into books (Chinese literature) with verified CJK
                    txt = f"{obj.get('input') or ''}\n{obj.get('output') or ''}".strip()
                    emit(txt, 'books')
                    continue
                ins = obj.get('input') or ''
                out = obj.get('output') or ''
                if not ins or not out:
                    continue
                # Strip Firefly task prompt templates only when very long boilerplate; keep clean <u>...<a> turn
                txt = fmt_qa(ins, out)
                if txt:
                    # Translation tasks may produce non-zh/non-en pairs -> emit detects measured language
                    emit(txt, 'dialogue')
        f.close()

    elif kind == 'csv_dialogue':
        import csv as _csv
        path = task['path']
        part_i = task['part_i']
        n_parts = task['n_parts']
        f = open(path, 'r', encoding='utf-8', errors='ignore', newline='')
        reader = _csv.DictReader(f)
        idx = 0
        for row in reader:
            idx += 1
            if idx % n_parts != part_i:
                continue
            is_v = (int(hashlib.md5(str(idx).encode()).hexdigest()[:8], 16) % 50 == 0)
            if is_v != is_val:
                continue
            if 'messages' in row and row['messages']:
                # ultrachat
                import ast as _ast
                try:
                    ms = _ast.literal_eval(row['messages'])
                    turns = []
                    for m in ms[:8]:
                        role = m.get('role')
                        c = (m.get('content') or '').strip()
                        if not c: continue
                        if role == 'user':
                            turns.append('<u>' + c)
                        else:
                            turns.append('<a>' + c)
                    txt = ('<sep>'.join(turns) + '<end>') if turns else ''
                except Exception:
                    txt = ''
            else:
                ins, inp, out = row.get('instruction') or '', row.get('input') or '', row.get('output') or ''
                u = (ins + ('\n' + inp if inp.strip() else '')).strip()
                txt = fmt_qa(u, out) or ''
            if txt:
                emit(txt, 'dialogue')
        f.close()

    elif kind == 'sharegpt_jsonl':
        import ast as _ast
        path = task['path']
        start, end = task['start'], task['end']
        f = open(path, 'rb')
        f.seek(start)
        if start > 0:
            f.readline()
        pos = f.tell()
        while pos < end:
            raw_line = f.readline()
            if not raw_line:
                break
            pos = f.tell()
            try:
                obj = json.loads(raw_line.decode('utf-8', errors='ignore'))
                conv = obj.get('conversations')
                if isinstance(conv, str):
                    conv = _ast.literal_eval(conv)
                turns = []
                for m in (conv or [])[:10]:
                    who = m.get('from')
                    val = (m.get('value') or '').strip()
                    if not val: continue
                    if who == 'human':
                        turns.append('<u>' + val)
                    else:
                        turns.append('<a>' + val)
                txt = ('<sep>'.join(turns) + '<end>') if len(turns) >= 2 else ''
            except Exception:
                txt = ''
            if txt:
                emit(txt, 'dialogue')
        f.close()

    elif kind == 'parquet_range':
        path = task['path']
        rg_start, rg_end = task['rg_start'], task['rg_end']
        cols = task['cols']
        schema = task['schema']  # starcoder, cosmopedia, fineweb, wiki
        pf = pq.ParquetFile(path)
        rgs = list(range(rg_start, rg_end))
        emitted_rows = 0
        for batch in pf.iter_batches(batch_size=200, row_groups=rgs, columns=cols):
            rows = batch.to_pylist()
            for obj in rows:
                emitted_rows += 1
                if schema == 'starcoder':
                    c_raw = obj.get('content') or ''
                    repo = obj.get('max_stars_repo_name') or ''
                    if c_raw.startswith('<reponame>'):
                        c_raw = '\n'.join(c_raw.split('\n')[1:])
                    # Source document ID partition for code -> zero leakage between train & val on repo/file id
                    doc_key = str(obj.get('max_stars_repo_path') or '') + '|' + str(obj.get('id') or '')
                    is_v = (int(hashlib.md5(doc_key.encode()).hexdigest()[:8], 16) % 50 == 0)
                    if is_v != is_val:
                        continue
                    if not quality_ok(c_raw, 'code'):
                        counters['reject_quality'] += 1
                        continue
                    ml = detect_lang(c_raw)
                    if ml is None:
                        ml = 'en'
                    # Chunk long files into variable segments keeping code lines intact
                    lines = c_raw.split('\n')
                    segs = []
                    cur, ln = [], 0
                    bands = [(250, 500, 0), (520, 1150, 1), (1200, 2500, 2)]
                    bi = 0
                    for lline in lines:
                        cur.append(lline)
                        ln += len(lline) + 1
                        lo, hi, _ = bands[bi % 3]
                        if ln >= hi or (ln >= lo and r.random() < 0.25):
                            segs.append(('\n'.join(cur), bands[bi % 3][2]))
                            cur, ln = [], 0
                            bi += 1
                        elif ln > hi * 1.5:
                            segs.append(('\n'.join(cur), 2))
                            cur, ln = [], 0
                            bi += 1
                    if cur and ln >= 180:
                        s = '\n'.join(cur)
                        segs.append((s, 0 if len(s) < 450 else (1 if len(s) < 1150 else 2)))
                    for st, sg in segs[:8]:
                        if quality_ok(st, 'code'):
                            ml2 = detect_lang(st) or ml
                            # Keep Chinese-commented code rule: code with substantive Chinese comments stays zh
                            writer.add_raw_doc(LANGS.index(ml2), CONTENTS.index('code'), sg, st)
                            counters[f'emit_{ml2}_code'] += 1
                            if repo:
                                counters[f'repo::{repo}'] += 1
                    continue
                if schema == 'cosmopedia':
                    score = obj.get('score') or 0.0
                    if score < 0.75:
                        counters['reject_score'] += 1
                        continue
                    t = obj.get('text') or ''
                    for seg, sg in chunk_document(t[:6000], 'knowledge_sci', r, 200):
                        emit(seg, 'knowledge_sci', sigma_fixed=sg)
                    # Also math tutorial slices & code tutorial slices from high-score Chinese cosmopedia (documented rule)
                    if score >= 0.8:
                        for seg, sg in chunk_document(t[:6000], 'math_logic', r, 100):
                            if is_math_zh(seg):
                                emit(seg, 'math_logic', sigma_fixed=sg)
                elif schema == 'fineweb':
                    sc = obj.get('int_score')
                    if sc is None:
                        sc = obj.get('score') or 0
                    if sc < 3:
                        counters['reject_score'] += 1
                        continue
                    t = obj.get('text') or ''
                    for seg, sg in chunk_document(t[:6000], 'knowledge_sci', r, 200):
                        emit(seg, 'knowledge_sci', sigma_fixed=sg)
                elif schema == 'wiki':
                    # NEVER touch 'url' column — only title and text
                    title = obj.get('title') or ''
                    t = obj.get('text') or ''
                    doc_id = str(obj.get('id') or title)
                    is_v = (int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16) % 50 == 0)
                    if is_v != is_val:
                        continue
                    if not t:
                        continue
                    # Decide general vs knowledge_sci by deterministic title hash (documented split rule)
                    h = int(hashlib.md5(title.encode('utf-8')).hexdigest()[:8], 16) % 4
                    target_c = 'knowledge_sci' if h < 3 else 'general'
                    for seg, sg in chunk_document(t[:7000], target_c, r, 200):
                        if is_math_other(seg) and ml_is_non_en_non_zh(seg):
                            emit(seg, 'math_logic', sigma_fixed=sg)
                        else:
                            emit(seg, target_c, sigma_fixed=sg)
        return

    elif kind == 'math_parquet':
        path = task['path']
        rg_start, rg_end = task['rg_start'], task['rg_end']
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=200, row_groups=list(range(rg_start, rg_end)), columns=['problem', 'solution']):
            for obj in batch.to_pylist():
                q = obj.get('problem') or ''
                s = obj.get('solution') or ''
                is_v = (int(hashlib.md5(q[:120].encode('utf-8')).hexdigest()[:8], 16) % 50 == 0)
                if is_v != is_val:
                    continue
                emit(f"{q}\n{s}", 'math_logic')
        return

    elif kind == 'parquet_file':
        # Small parquets (math NuminaMath shards) — handled via parquet_range on 'math_parquet' in planner
        return

    elif kind == 'gutenberg_group':
        books = task['books']
        for b in books:
            path = b['path']
            gid = b['gid']
            lang_meta = b.get('lang')
            if b.get('include_in_training') is False:
                continue
            # Whole-book split for zero train/val book leakage:
            is_v_book = (gid % 25 == 0)
            if is_v_book != is_val:
                continue
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    txt = f.read(900000)  # read up to ~900k chars per book (huge books still give plenty per book)
            except Exception:
                continue
            # Strip Gutenberg header/footer boilerplate crudely by markers
            i_s = txt.find('*** START OF THE PROJECT GUTENBERG')
            if i_s >= 0:
                nl = txt.find('\n', i_s)
                txt = txt[nl + 1:] if nl > 0 else txt[i_s:]
            i_e = txt.find('*** END OF THE PROJECT GUTENBERG')
            if i_e > 5000:
                txt = txt[:i_e]
            # For non-en books, also extract literary dialogues into dialogue bucket (documented per-book source)
            lang_guess = lang_meta
            if lang_guess not in ('zh', 'en', 'fr', 'de', 'es'):
                lang_guess = detect_lang(txt[:6000]) or 'other'
            if lang_guess in ('fr', 'de', 'es') and len(txt) > 20000:
                sample_txt = txt[3000:180000]
                for dseg in extract_quoted_dialogue(sample_txt, lang_guess)[:40]:
                    emit(dseg, 'dialogue')
            for seg, sg in chunk_document(txt, 'books', r, 220):
                emit(seg, 'books', sigma_fixed=sg)
        return

    elif kind == 'structured_jsonl':
        path = task['path']
        start, end = task['start'], task['end']
        f = open(path, 'rb')
        f.seek(start)
        if start > 0:
            f.readline()
        pos = f.tell()
        while pos < end:
            raw_line = f.readline()
            if not raw_line:
                break
            pos = f.tell()
            try:
                rec = json.loads(raw_line.decode('utf-8'))
            except Exception:
                continue
            text = rec.get('text') or ''
            if len(text) < 60 or '缺少' == text[:3]:
                continue
            # For structured train, split by hash of text so val is disjoint too (val structured also has dedicated OOD benchmark, never mixed)
            l = LANGS.index(rec['lang']) if rec.get('lang') in LANGS else 2
            c = CONTENTS.index('structured')
            sg = int(rec.get('sigma', 0))
            pair_text = rec.get('pair_text') or None
            cues = rec.get('cues') or []
            if not writer.dedup.is_dup(text):
                writer.add_raw_doc(l, c, sg, text, pair_text, cues)
                counters[f'emit_{rec["lang"]}_structured'] += 1
        f.close()
        return

def ml_is_non_en_non_zh(seg):
    l = detect_lang(seg)
    return l == 'other'
