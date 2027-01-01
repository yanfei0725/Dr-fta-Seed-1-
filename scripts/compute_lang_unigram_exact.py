import json
import math
from collections import Counter
from pathlib import Path
import array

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
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= (y >> 43)
        return y & M64


def read_u16(path):
    a = array.array('H')
    with open(path, 'rb') as f:
        a.frombytes(f.read())
    return a


# Train unigram from training buckets weighted by schedule p (approx target marginal prior)
tr_uni = Counter()
n_tr = 0
for l in Path(r'K:\SXPL4D\data\schedule_train.tsv').read_text(encoding='utf-8').splitlines():
    if not l.strip() or l.startswith('#'):
        continue
    p = l.split()
    arr = read_u16(Path(p[3].replace('\\', '/')) / 'tokens.u16')
    # deterministic subsample every 4th token for speed, up to 150k
    sub = arr[:150000]
    tr_uni.update(sub)
    n_tr += len(sub)

val_entries = []
for l in Path(r'K:\SXPL4D\data\schedule_val.tsv').read_text(encoding='utf-8').splitlines():
    if not l.strip() or l.startswith('#'):
        continue
    p = l.split()
    arr = read_u16(Path(p[3].replace('\\', '/')) / 'tokens.u16')
    val_entries.append((int(p[0]), int(p[1]), float(p[4]), arr))

lang_tok = {0: Counter(), 1: Counter(), 2: Counter()}
lang_n = {0: 0, 1: 0, 2: 0}
marg_tok = Counter()
marg_n = 0.0
# Also track weights for marginal weighting by e.p
wmarg_ce_num = 0.0
wsum_p = 0.0

per_bucket_targets = []
for vb, (lid, cid, p, arr) in enumerate(val_entries):
    L_seq = 512
    max_start = len(arr) - L_seq - 1
    rng = MT19937_64(20261214 + vb * 7919)
    b_tok = Counter()
    b_n = 0
    for br in range(16):
        st = rng.next_u64() % max_start if max_start > 1 else 0
        sp = arr[st:st + L_seq + 1]
        for s in range(L_seq):
            b_tok[sp[s + 1]] += 1
            b_n += 1
    per_bucket_targets.append((lid, cid, p, b_tok, b_n))
    lang_tok[lid].update(b_tok)
    lang_n[lid] += b_n

alpha = 0.1


def ce_of(counter, n):
    s = 0.0
    for t, c in counter.items():
        pu = (tr_uni[t] + alpha) / (n_tr + alpha * V)
        s -= c * math.log(pu)
    return s / n


lang_unigram_ce = {k: round(ce_of(lang_tok[k], lang_n[k]), 5) for k in (0, 1, 2)}
# exact macro-unigram over the 20 batches (each batch equal 1/20 -> weight each language by its batch share)
b_shares = {k: lang_n[k] / sum(lang_n.values()) for k in (0, 1, 2)}
# compute unigram CE on each bucket and average equally over 20 buckets (exact val_lm_ce macro analog)
b_ce_list = [ce_of(bt, bn) for (_, _, _, bt, bn) in per_bucket_targets]
macro_unigram = sum(b_ce_list) / len(b_ce_list)
# marginal p-weighted unigram
w_u_sum = sum(p * ce_of(bt, bn) for (_, _, p, bt, bn) in per_bucket_targets)
w_u_den = sum(p for (_, _, p, _, _) in per_bucket_targets)

out = {
    'unigram_ce_zh': lang_unigram_ce[0],
    'unigram_ce_en': lang_unigram_ce[1],
    'unigram_ce_other': lang_unigram_ce[2],
    'unigram_ce_macro20': round(macro_unigram, 5),
    'unigram_ce_w_train_p': round(w_u_sum / w_u_den, 5),
    'p_shares_in_val': {k: round(v, 4) for k, v in b_shares.items()},
    'note': '与 run_val(val_batches=20, seed=20261214) 完全相同的 20×16×512 目标 token 上的 unigram 交叉熵；train unigram 从训练桶前 15 万 token 估计（Laplace alpha=0.1）',
}
Path(r'K:\SXPL4D\runs\unigram_by_lang_exact.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(out, indent=2, ensure_ascii=False))
