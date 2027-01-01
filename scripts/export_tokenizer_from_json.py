import json, unicodedata
from pathlib import Path

TDIR = Path(r'K:\SXPL4D\tokenizer')
with open(TDIR / 'tokenizer.json', 'r', encoding='utf-8') as f:
    j = json.load(f)

SPECIALS = [
    '<unk>', '<pad>', '<s>', '</s>', '<mask>',
    '<u>', '<a>', '<sep>', '<rel>', '<time>', '<cf>', '<ans>',
    '<kg>', '<ast>', '<end>', '<nl>',
]
model = j['model']
vocab_dict = model['vocab']
merges_raw = model['merges']

with open(TDIR / 'sxpl_bpe.txt', 'w', encoding='utf-8', newline='\n') as f:
    f.write('SXPLBPE1\n')
    f.write(f'vocab_size\t{len(vocab_dict)}\n')
    f.write(f'specials\t{len(SPECIALS)}\n')
    for s in SPECIALS:
        f.write(f"{vocab_dict[s]}\t{s}\n")
    f.write(f'vocab\t{len(vocab_dict)}\n')
    for tok_s, tid in sorted(vocab_dict.items(), key=lambda kv: kv[1]):
        assert '\t' not in tok_s and '\n' not in tok_s, repr(tok_s)
        f.write(f"{tid}\t{tok_s}\n")
    f.write(f'merges\t{len(merges_raw)}\n')
    for m in merges_raw:
        if isinstance(m, (list, tuple)):
            a, b = m[0], m[1]
        else:
            idx = m.rfind(' ')
            a, b = m[:idx], m[idx+1:]
        f.write(f"{a}\t{b}\n")
    f.write('END\n')

with open(TDIR / 'special_tokens.json', 'w', encoding='utf-8') as f:
    json.dump({s: vocab_dict[s] for s in SPECIALS}, f, ensure_ascii=False, indent=2)

# Verify vocab size and special ids
assert len(vocab_dict) == 24000, len(vocab_dict)
print('Exported sxpl_bpe.txt OK: vocab', len(vocab_dict), 'merges', len(merges_raw))

# Unicode category intervals for C++ GPT-2 pre-tokenizer
intervals = []
prev_cat = None
start_cp = 0
MAX_CP = 0x110000
for cp in range(MAX_CP):
    if unicodedata.category(chr(cp)).startswith('Z') or cp in (9, 10, 11, 12, 13, 0x85):
        cat = 1
    else:
        uc = unicodedata.category(chr(cp))
        cat = 2 if uc.startswith('L') else (3 if uc.startswith('N') else 0)
    if cat != prev_cat:
        if prev_cat is not None:
            intervals.append((start_cp, cp - 1, prev_cat))
        start_cp = cp
        prev_cat = cat
intervals.append((start_cp, MAX_CP - 1, prev_cat))

hdr_path = Path(r'K:\SXPL4D\include\language\unicode_cats.h')
hdr_path.parent.mkdir(parents=True, exist_ok=True)
with open(hdr_path, 'w', encoding='utf-8') as f:
    f.write('// Auto-generated from Python unicodedata (0=other, 1=whitespace, 2=letter, 3=number)\n')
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
print('Generated unicode_cats.h with', len(intervals), 'intervals')
