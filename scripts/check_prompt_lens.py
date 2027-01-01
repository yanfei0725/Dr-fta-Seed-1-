import json, sys
sys.path.insert(0, r'K:\SXPL4D\third_party\pydeps')
from tokenizers import Tokenizer

tok = Tokenizer.from_file(r'K:\SXPL4D\tokenizer\tokenizer.json')
vocab = tok.get_vocab()
print("tokenizer.json vocab size:", len(vocab))
for sp in ['<pad>', '<end>', '<mask>', '<bos>', '<eos>', '<unk>']:
    if sp in vocab:
        print(f"  {sp} -> id {vocab[sp]}")

for name, path in [
    ("ood_fixed", r"K:\SXPL4D\data\structured_gen\ood_eval_prompts_fixed.jsonl"),
    ("needle_2k", r"K:\SXPL4D\data\structured_gen\needle_2k_prompts.jsonl"),
]:
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    lens = [len(tok.encode(r['prompt']).ids) for r in rows]
    mnew = max(r.get('max_new', 40) for r in rows)
    print(f"{name}: n={len(rows)} min_len={min(lens)} max_len={max(lens)} max_new={mnew} max_total={max(lens)+mnew} (baseline max_seq=2048)")
