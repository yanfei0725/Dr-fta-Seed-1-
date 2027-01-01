import array
import json
import math
from collections import Counter
from pathlib import Path

V = 24000
M64 = (1 << 64) - 1


class MT19937_64:
    def __init__(self, seed):
        self.mt = [0] * 312
        self.mt[0] = seed & M64
        for i in range(1, 312):
            self.mt[i] = (6364136223846793005 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 62)) + i) & M64
        self.mti = 312

    def next_u64(self):
        if self.mti >= 312:
            for i in range(312):
                x = (self.mt[i] & 0xFFFFFFFF80000000) + (self.mt[(i + 1) % 312] & 0x7FFFFFFF)
                xa = x >> 1
                if x & 1:
                    xa ^= 0xB5026F5AA96619E9
                self.mt[i] = self.mt[(i + 156) % 312] ^ xa
            self.mti = 0
        y = self.mt[self.mti]
        self.mti += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y >> 43)
        y ^= (y >> 32) & 0x00000000FFFFFFFF  # harmless? NO keep exact below


# Re-implement exact MT19937_64 cleanly (do not override last line!)
class MT19937Exact:
    def __init__(self, seed):
        self.mt = [0] * 312
        self.mt[0] = seed & M64
        for i in range(1, 312):
            self.mt[i] = (6364136223846793005 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 62)) + i) & M64
        self.mti = 312

    def next_u64(self):
        if self.mti >= 312:
            for i in range(312):
                x = (self.mt[i] & 0xFFFFFFFF80000000) + (self.mt[(i + 1) % 312] & 0x7FFFFFFF)
                xa = x >> 1
                if x & 1:
                    xa ^= 0xB5026F5AA96619E9
                self.mt[i] = self.mt[(i + 156) % 312] ^ xa
            self.mti = 0
        y = self.mt[self.mti]
        self.mti += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y >> 43)
        return y & M64


def read_u16(path, max_n=None):
    a = array.array('H')
    with open(path, 'rb') as f:
        b = f.read() if max_n is None else f.read(max_n * 2)
    a.frombytes(b)
    import sys
    if sys.byteorder != 'little':
        a.byteswap()
    return a


tr_lines = [l for l in Path(r'K:\SXPL4D\data\schedule_train.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.lstrip().startswith('#')]
uni_counts = Counter()
bi_counts = Counter()
for l in tr_lines:
    p = l.split()
    fp = Path(p[3].replace('\\', '/')) / 'tokens.u16'
    arr = read_u16(fp, 250000)
    for i in range(len(arr) - 1):
        uni_counts[arr[i]] += 1
        bi_counts[(arr[i], arr[i + 1])] += 1
N_tr_uni = sum(uni_counts.values())
print('train unigram count total =', N_tr_uni, flush=True)

val_lines = [l for l in Path(r'K:\SXPL4D\data\schedule_val.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.lstrip().startswith('#')]
alpha_u = 0.1
k = 2.0

# precompute pu lookup for seen target ids
pu_cache = {}


def get_pu(t):
    v = pu_cache.get(t)
    if v is None:
        v = (uni_counts[t] + alpha_u) / (N_tr_uni + alpha_u * V)
        pu_cache[t] = v
    return v


per_bucket = []
for vb, l in enumerate(val_lines):
    p = l.split()
    lid, cid, p_marg = int(p[0]), int(p[1]), float(p[4])
    arr = read_u16(Path(p[3].replace('\\', '/')) / 'tokens.u16')
    L_seq = 512
    max_start = len(arr) - L_seq - 1
    rng = MT19937Exact(20261214 + vb * 7919)
    uni_ce_sum, bi_ce_sum, n_tok = 0.0, 0.0, 0
    for br in range(16):
        st = rng.next_u64() % max_start if max_start > 1 else 0
        for s in range(st, st + L_seq):
            pt, t = arr[s], arr[s + 1]
            pu = get_pu(t)
            ctx_tot = uni_counts[pt]
            pb = (bi_counts[(pt, t)] + k * pu) / (ctx_tot + k)
            uni_ce_sum -= math.log(pu)
            bi_ce_sum -= math.log(pb)
            n_tok += 1
    per_bucket.append({'vb': vb, 'l': lid, 'c': cid, 'p': p_marg, 'n_tok': n_tok,
                       'unigram_ce': uni_ce_sum / n_tok, 'bigram_ce': bi_ce_sum / n_tok})
    print(f"bucket {vb:2d} L={lid} C={cid} p={p_marg:.4f} uni={uni_ce_sum/n_tok:.4f} bigram={bi_ce_sum/n_tok:.4f}", flush=True)

n = len(per_bucket)
sum_p = sum(x['p'] for x in per_bucket)
macro_u = sum(x['unigram_ce'] for x in per_bucket) / n
macro_b = sum(x['bigram_ce'] for x in per_bucket) / n
w_u = sum(x['p'] * x['unigram_ce'] for x in per_bucket) / sum_p
w_b = sum(x['p'] * x['bigram_ce'] for x in per_bucket) / sum_p
by_lang = {}
for lid, name in [(0, 'zh'), (1, 'en'), (2, 'other')]:
    sub = [x for x in per_bucket if x['l'] == lid]
    by_lang[name] = {
        'unigram_ce': sum(x['unigram_ce'] for x in sub) / len(sub),
        'bigram_ce': sum(x['bigram_ce'] for x in sub) / len(sub),
        'n_buckets': len(sub),
    }

out = {
    'note': 'Exact C++ run_val windows (20 buckets x 16 seq x 512 tok = 163,840 targets per draw), train-estimated unigram+bigram with k=2.0 backoff, identical to compute_ngram_baselines.py smoothing.',
    'uniform_ce': math.log(V),
    'macro20_unigram_ce': macro_u, 'macro20_bigram_ce': macro_b,
    'w_train_p_unigram_ce': w_u, 'w_train_p_bigram_ce': w_b,
    'by_lang': by_lang,
    'per_bucket': per_bucket,
}
Path(r'K:\SXPL4D\runs\bigram_exact_runval_parity.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print('SUMMARY:', json.dumps({k: v for k, v in out.items() if k != 'per_bucket'}, indent=2, ensure_ascii=False))
