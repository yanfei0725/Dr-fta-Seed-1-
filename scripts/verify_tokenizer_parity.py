import sys, random, json
from pathlib import Path
from tokenizers import Tokenizer

TDIR = Path(r'K:\SXPL4D\tokenizer')
tok = Tokenizer.from_file(str(TDIR / 'tokenizer.json'))

samples = [
    "Hello, world! How are you doing today? I'm testing don't we'll they're I'd we'd.",
    "   Leading and   trailing spaces \n and\ttabs\n\n\n end ",
    "今天天气很好，我们一起去北京大学学习人工智能和自然语言处理。",
    "结构化关系数据：李明住在深圳，2023年他在腾讯担任工程师；2025年李华接替了他。",
    "矛盾检测：事实A说王强住在北京，事实B说王强住在上海，这两条事实互相矛盾吗？尚不能确定。",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n    return quicksort([x for x in arr if x < pivot])\n",
    "#include <vector>\nint main() { std::vector<int> a = {1,2,3}; for (auto x : a) printf(\"%d\\n\", x); return 0; }",
    "The integral of f(x) = x^2 + 3x - 5 from 0 to 10 is [x^3/3 + 3x^2/2 - 5x]_0^10 = 333.333...",
    "Le chat noir mange du poisson dans la cuisine. Où est la bibliothèque de la université?",
    "Der Hund läuft schnell durch den Wald, weil es schönes Wetter ist und die Sonne scheint.",
    "El gato negro corre rápidamente por la calle de Madrid hacia la plaza mayor.",
    "🚀 AI model training with BLAPO optimizer — 100% native C++20! α, β, γ, δ, σ, λ ∈ (0, 1) ⊂ ℝ.",
    "User: 请解释一下 Transformer 与流形状态空间的区别。\nAssistant: Transformer 依赖自注意力与 KV cache，而 SXPL-4D 使用流形状态演化。",
    "SELECT id, name FROM users WHERE age >= 18 ORDER BY name DESC LIMIT 10; -- comment 'test'",
    "a\t\tb   c    d\te",
    "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'REVE 12345 678 你好世界123 ABCdef ＡＢＣ",
    "<s> User: 你好 <mask> 是什么？ </s> <ast> entity relation",
]

# Add real lines from raw data
raw_files = list(Path(r'K:\SXPL4D\data\raw\books\gutenberg').glob('pg*.txt'))[:20]
for p in raw_files:
    try:
        txt = p.read_text(encoding='utf-8', errors='ignore')
        for line in txt.split('\n')[:80]:
            if 10 <= len(line) <= 400:
                samples.append(line)
    except Exception:
        pass

# Read external extra test file if present
extra = Path(r'K:\SXPL4D\runs\tok_test_lines.txt')
extra.write_text('\n'.join(s.replace('\n', '\\n') for s in samples), encoding='utf-8')

# Replace literal newlines in samples for line-by-line testing cleanly (also test multi-line via encode on whole blocks separately below)
clean_lines = []
for s in samples:
    for part in s.replace('\\n', '\n').split('\n'):
        part = part.strip('\r')
        if part:
            clean_lines.append(part)
extra.write_text('\n'.join(clean_lines), encoding='utf-8')

import subprocess
subprocess.run([r'K:\SXPL4D\build\sxpl_tok.exe', 'verify', str(TDIR / 'sxpl_bpe.txt'), str(extra),
                r'K:\SXPL4D\runs\tok_cpp_ids.txt'], check=True)

cpp_lines = Path(r'K:\SXPL4D\runs\tok_cpp_ids.txt').read_text(encoding='utf-8').splitlines()
assert len(cpp_lines) == len(clean_lines), (len(cpp_lines), len(clean_lines))

exact = 0
mismatches = []
total_tok_py, total_tok_cpp = 0, 0
for s, cline in zip(clean_lines, cpp_lines):
    py_ids = tok.encode(s).ids
    cpp_ids = [int(x) for x in cline.split()] if cline.strip() else []
    total_tok_py += len(py_ids); total_tok_cpp += len(cpp_ids)
    if py_ids == cpp_ids:
        exact += 1
    elif len(mismatches) < 15:
        # decode both to check equivalence of bytes
        dec_eq = tok.decode(py_ids) == tok.decode(cpp_ids)
        mismatches.append({'text': s[:140], 'py': py_ids[:40], 'cpp': cpp_ids[:40], 'decode_equal': dec_eq})

print(f'Lines tested: {len(clean_lines)}, exact match: {exact} ({100.0*exact/len(clean_lines):.2f}%)')
print(f'Total tokens: py={total_tok_py}, cpp={total_tok_cpp}')
for m in mismatches[:8]:
    print('MISMATCH:', json.dumps(m, ensure_ascii=False))

# Also test multi-line full-text encoding on 10 whole chunks (concatenate lines with newlines, encoded via temp file `enc` mode)
multi_txt = '\n'.join(clean_lines[:200])
tmp_in = Path(r'K:\SXPL4D\runs\tok_multi_in.txt')
tmp_bin = Path(r'K:\SXPL4D\runs\tok_multi_out.u16')
tmp_in.write_text(multi_txt, encoding='utf-8')
subprocess.run([r'K:\SXPL4D\build\sxpl_tok.exe', 'enc', str(TDIR / 'sxpl_bpe.txt'), str(tmp_in), str(tmp_bin)], check=True)
import struct
b = tmp_bin.read_bytes()
cpp_multi = list(struct.unpack(f'<{len(b)//2}H', b))
py_multi = tok.encode(multi_txt).ids
print('Multi-line exact match:', cpp_multi == py_multi, 'py len', len(py_multi), 'cpp len', len(cpp_multi))
if cpp_multi != py_multi:
    for i, (a, c) in enumerate(zip(py_multi, cpp_multi)):
        if a != c:
            print('First diff at idx', i, 'py', a, tok.decode([a]), 'cpp', c, tok.decode([c]))
            print('py window:', [tok.decode([x]) for x in py_multi[max(0,i-5):i+5]])
            print('cpp window:', [tok.decode([x]) for x in cpp_multi[max(0,i-5):i+5]])
            break

# Save results JSON
res = {'lines': len(clean_lines), 'exact_lines': exact, 'exact_line_rate': exact / len(clean_lines),
       'multiline_exact': cpp_multi == py_multi, 'py_tokens': len(py_multi), 'cpp_tokens': len(cpp_multi),
       'mismatch_samples': mismatches[:8]}
with open(r'K:\SXPL4D\runs\tok_parity_results.json', 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
