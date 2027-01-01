import time
from tokenizers import Tokenizer
t = Tokenizer.from_file(r'K:\SXPL4D\tokenizer\tokenizer.json')
s = "<s><u>李白出生在哪个城市？</u><kg>Paris <sep> France <time> 2020 <cf> A <rel> B <ans> cannot be determined <u> unknown <end></s>"
enc = t.encode(s)
print("ids:", enc.ids)
print("tokens:", enc.tokens)
print("decoded:", t.decode(enc.ids, skip_special_tokens=False))
# Check special token ids mapping via token_to_id
for st in ["<unk>","<pad>","<s>","</s>","<mask>","<u>","<a>","<sep>","<rel>","<time>","<cf>","<ans>","<kg>","<ast>","<end>","<nl>"]:
    print(st, t.token_to_id(st))

# Throughput test
texts = ["In 1998, the company was founded in Berlin by Anna Weber. Five years later, it moved to Munich, where it developed the first prototype of its optical engine." * 3] * 4000
t0 = time.time()
total_toks = 0
for i in range(0, len(texts), 500):
    encs = t.encode_batch(texts[i:i+500])
    total_toks += sum(len(e.ids) for e in encs)
dt = time.time() - t0
print(f"Encoded {len(texts)} texts = {total_toks} tokens in {dt:.3f}s -> {total_toks/dt/1e6:.2f} M tok/s single-thread")
