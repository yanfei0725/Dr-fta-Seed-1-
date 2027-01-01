"""
Train ByteLevel BPE tokenizer (V=24000) with HuggingFace `tokenizers` on diverse multilingual corpus slices.
Exports:
  K:\\SXPL4D\\tokenizer\\tokenizer.json   (standard HF format for Python tools)
  K:\\SXPL4D\\tokenizer\\sxpl_bpe.txt    (plain text vocab + tab-separated merges + specials for zero-dep C++)
  K:\\SXPL4D\\include\\language\\unicode_cats.h (exact Unicode general category intervals from unicodedata)
"""
import sys, os, json, glob, random, unicodedata, csv
from pathlib import Path

sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, AddedToken

OUT_DIR = Path(r'K:\SXPL4D\tokenizer')
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW = Path(r'K:\SXPL4D\data\raw')

# Special tokens fixed at IDs 0..15
SPECIALS = [
    '<unk>', '<pad>', '<s>', '</s>', '<mask>',
    '<u>', '<a>', '<sep>', '<rel>', '<time>', '<cf>', '<ans>',
    '<kg>', '<ast>', '<end>', '<nl>',
]
# Explicit ID assignment in trainer ensures 0..15
SPECIAL_MAP = {t: i for i, t in enumerate(SPECIALS)}

def sample_texts():
    rng = random.Random(20270101)
    texts = []
    # 1) JSON / JSONL / CSV / Parquet samples from ModelScope files
    files_by_bucket = {}
    for bucket in ('general', 'books', 'knowledge_sci', 'code', 'math_logic', 'dialogue'):
        files = sorted([p for p in (RAW / bucket).rglob('*') if p.is_file() and p.suffix.lower() in ('.jsonl', '.json', '.csv', '.txt', '.parquet')])
        files_by_bucket[bucket] = files

    def clean_piece(s):
        s = s.replace('\r\n', '\n').strip()
        if len(s) < 40:
            return ''
        # avoid extremely long single docs dominating: cap at 12000 chars
        return s[:12000]

    def read_jsonl_sample(p, max_lines=1500):
        out = []
        try:
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                for i, line in enumerate(f):
                    if i >= max_lines:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        for k in ('text', 'content', 'instruction', 'input', 'output', 'query', 'response', 'question', 'answer'):
                            v = obj.get(k)
                            if isinstance(v, str):
                                t = clean_piece(v)
                                if t:
                                    out.append(t)
                            elif isinstance(v, list):
                                for it in v[:3]:
                                    if isinstance(it, dict):
                                        s2 = clean_piece(str(it.get('value') or it.get('text') or ''))
                                        if s2:
                                            out.append(s2)
                    elif isinstance(obj, list):
                        for it in obj[:6]:
                            if isinstance(it, dict):
                                s2 = clean_piece(str(it.get('value') or it.get('text') or ''))
                                if s2:
                                    out.append(s2)
                    if len(out) > 4000:
                        break
        except Exception:
            pass
        return out

    def read_csv_sample(p, max_rows=4000):
        out = []
        try:
            with open(p, 'r', encoding='utf-8', errors='ignore', newline='') as f:
                rd = csv.DictReader(f)
                for i, row in enumerate(rd):
                    if i >= max_rows:
                        break
                    for v in row.values():
                        if isinstance(v, str) and len(v) > 40:
                            out.append(clean_piece(v))
                    if len(out) > 8000:
                        break
        except Exception:
            pass
        return out

    def read_parquet_sample(p, max_rows=30000):
        out = []
        try:
            sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(str(p))
            rem = max_rows
            for batch in pf.iter_batches(batch_size=4000):
                d = batch.to_pylist()
                for row in d:
                    for v in row.values():
                        if isinstance(v, str) and len(v) > 40:
                            t = clean_piece(v)
                            if t:
                                out.append(t)
                    rem -= 1
                    if rem <= 0 or len(out) > 30000:
                        break
                if rem <= 0 or len(out) > 30000:
                    break
        except Exception:
            pass
        return out

    for bucket, files in files_by_bucket.items():
        # Shuffle file list so we don't only pick alphabetic first repo
        fs = files[:]
        rng.shuffle(fs)
        # Take diverse subset of files across subdirectories
        sub_seen = {}
        chosen = []
        for p in fs:
            sub = str(p.parent.relative_to(RAW))
            if sub_seen.get(sub, 0) >= 4:
                continue
            sub_seen[sub] = sub_seen.get(sub, 0) + 1
            chosen.append(p)
            if len(chosen) >= 40:
                break
        for p in chosen:
            suf = p.suffix.lower()
            if suf == '.txt':
                try:
                    txt = p.read_text(encoding='utf-8', errors='ignore')
                    # split into paragraphs
                    paras = [clean_piece(x) for x in txt.split('\n\n') if len(x) > 80]
                    texts.extend(paras[:1200])
                except Exception:
                    pass
            elif suf == '.jsonl' or suf == '.json':
                texts.extend(read_jsonl_sample(p))
            elif suf == '.csv':
                texts.extend(read_csv_sample(p))
            elif suf == '.parquet':
                texts.extend(read_parquet_sample(p, max_rows=12000))

    # Language balance sample: prioritize zh & en & 5% fr/de/es via simple script heuristic
    def lang_guess(s):
        zh_cnt = sum(1 for c in s[:600] if '\u4e00' <= c <= '\u9fff')
        if zh_cnt >= 8:
            return 'zh'
        # crude other-european detect by common function words
        low = s[:800].lower()
        fr_hits = sum(low.count(w) for w in (' le ', ' la ', ' les ', ' des ', ' une ', ' est ', ' dans ', ' pour '))
        de_hits = sum(low.count(w) for w in (' der ', ' die ', ' das ', ' und ', ' ist ', ' nicht ', ' mit ', ' von '))
        es_hits = sum(low.count(w) for w in (' el ', ' los ', ' las ', ' una ', ' que ', ' por ', ' para ', ' está '))
        if max(fr_hits, de_hits, es_hits) >= 6:
            return 'other'
        return 'en'

    buckets_l = {'zh': [], 'en': [], 'other': []}
    for t in texts:
        lg = lang_guess(t)
        if len(buckets_l[lg]) < 450000:
            buckets_l[lg].append(t)
    print({k: (len(v), sum(len(x) for x in v) // 1000000) for k, v in buckets_l.items()}, flush=True)

    # Build weighted iterator respecting ~55/40/5 language mix during BPE training
    stream = []
    n_total = 900000  # max ~900k lines sample target (cap by available)
    avail_zh, avail_en, avail_o = len(buckets_l['zh']), len(buckets_l['en']), len(buckets_l['other'])
    n_zh = min(avail_zh, 495000)
    n_en = min(avail_en, 360000)
    n_o = min(avail_o, 45000)
    rng.shuffle(buckets_l['zh']); rng.shuffle(buckets_l['en']); rng.shuffle(buckets_l['other'])
    stream = buckets_l['zh'][:n_zh] + buckets_l['en'][:n_en] + buckets_l['other'][:n_o]
    rng.shuffle(stream)
    print(f'Training BPE on {len(stream)} documents', flush=True)
    return stream

if __name__ == '__main__':
    stream = sample_texts()
    tok = Tokenizer(models.BPE(unk_token='<unk>', fuse_unk=False, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=24000,
        special_tokens=SPECIALS,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        limit_alphabet=1200,
        continuing_subword_prefix='',
        end_of_word_suffix='',
        show_progress=True,
    )
    tok.train_from_iterator(stream, trainer)
    # Force special token IDs to exact 0..15 mapping if trainer assigned sequential 0..15 (it does in order)
    vocab = tok.get_vocab()
    print('Vocab size:', len(vocab), 'special ids:', {s: vocab.get(s) for s in SPECIALS}, flush=True)
    tok.save(str(OUT_DIR / 'tokenizer.json'), pretty=False)

    # Export C++ format:
    # Header lines:
    #   SXPLBPE1
    #   vocab_size <N>
    #   specials <count>  followed by lines "<id>\t<special_str>"
    #   vocab <vocab_count>  followed by lines "<id>\t<token_str>" sorted by id
    #   merges <merge_count> followed by lines "<left>\t<right>\t<new_token_str>"
    #   END
    bpe_model = tok.model
    vocab_dict = bpe_model.get_vocab()
    merges_list = bpe_model.get_merges()
    with open(OUT_DIR / 'sxpl_bpe.txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write('SXPLBPE1\n')
        f.write(f'vocab_size\t{len(vocab_dict)}\n')
        f.write(f'specials\t{len(SPECIALS)}\n')
        for s in SPECIALS:
            f.write(f"{vocab_dict[s]}\t{s}\n")
        f.write(f'vocab\t{len(vocab_dict)}\n')
        items = sorted(vocab_dict.items(), key=lambda kv: kv[1])
        for tok_s, tid in items:
            # tokens must not contain \t or \n (ByteLevel guarantees this; assert to be safe)
            assert '\t' not in tok_s and '\n' not in tok_s, f'Bad token char: {repr(tok_s)}'
            f.write(f"{tid}\t{tok_s}\n")
        f.write(f'merges\t{len(merges_list)}\n')
        for m in merges_list:
            if isinstance(m, tuple) or isinstance(m, list):
                a, b = m[0], m[1]
            else:
                parts = m.split(' ')
                a, b = parts[0], parts[1]
            merged = a + b
            if merged in vocab_dict:
                f.write(f"{a}\t{b}\t{merged}\n")
            else:
                # tokenizers may store merged string directly in merges list (v2 str)
                f.write(f"{a}\t{b}\t{merged}\n")
        f.write('END\n')
    print(f'Exported sxpl_bpe.txt with {len(vocab_dict)} vocab tokens and {len(merges_list)} merges', flush=True)

    # Save special map for C++ / Python configs
    with open(OUT_DIR / 'special_tokens.json', 'w', encoding='utf-8') as f:
        json.dump({s: vocab_dict[s] for s in SPECIALS}, f, ensure_ascii=False, indent=2)

    # Generate exact Unicode general category interval table from unicodedata
    # Categories: L=1 (letter), N=2 (number), S=3 (space/separator + whitespace control handled separately), C=4 (apostrophe etc not needed)
    intervals = []
    prev_cat = None
    start_cp = 0
    MAX_CP = 0x110000
    for cp in range(MAX_CP):
        if cp in (9, 10, 11, 12, 13, 32, 0x85, 0xA0) or unicodedata.category(chr(cp)).startswith('Z'):
            cat = 1  # whitespace
        else:
            ucat = unicodedata.category(chr(cp))
            if ucat.startswith('L'):
                cat = 2  # letter
            elif ucat.startswith('N'):
                cat = 3  # number
            else:
                cat = 0  # other
        if cat != prev_cat:
            if prev_cat is not None:
                intervals.append((start_cp, cp - 1, prev_cat))
            start_cp = cp
            prev_cat = cat
    intervals.append((start_cp, MAX_CP - 1, prev_cat))

    hdr_path = Path(r'K:\SXPL4D\include\language\unicode_cats.h')
    hdr_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hdr_path, 'w', encoding='utf-8') as f:
        f.write('// Auto-generated from Python unicodedata (exact Unicode category intervals: 0=other, 1=whitespace, 2=letter, 3=number)\n')
        f.write('#pragma once\n#include <cstdint>\nnamespace sxpl {\n')
        f.write('struct UniCatRange { uint32_t lo, hi; uint8_t cat; };\n')
        f.write(f'inline constexpr UniCatRange kUniCatRanges[{len(intervals)}] = {{\n')
        for i in range(0, len(intervals), 6):
            row = ', '.join(f'{{{lo}u,{hi}u,{c}}}' for lo, hi, c in intervals[i:i+6])
            f.write('  ' + row + (',\n' if i + 6 < len(intervals) else '\n'))
        f.write('};\n')
        f.write('inline uint8_t unicode_cat(uint32_t cp) {\n')
        f.write(f'  int lo = 0, hi = {len(intervals)} - 1;\n')
        f.write('  while (lo <= hi) { int m = (lo + hi) >> 1; if (cp < kUniCatRanges[m].lo) hi = m - 1; else if (cp > kUniCatRanges[m].hi) lo = m + 1; else return kUniCatRanges[m].cat; }\n')
        f.write('  return 0;\n}\n} // namespace sxpl\n')
    print(f'Generated unicode_cats.h with {len(intervals)} intervals', flush=True)
    print('TOKENIZER TRAIN DONE', flush=True)
