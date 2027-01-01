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
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= (y >> 43)
        return y & M64


def read_u16_slice(path, max_n=None):
    with open(path, 'rb') as f:
        b = f.read() if max_n is None else f.read(max_n * 2)
    import array
    a = array.array('H')
    a.frombytes(b)
    if __import__('sys').byteorder != 'little':
        a.byteswap()
    return a


val_lines = [l for l in Path(r'K:\SXPL4D\data\schedule_val.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
val_entries = []
for l in val_lines:
    p = l.split()
    d = p[3].replace('\\', '/')
    fp = Path(d) / 'tokens.u16'
    arr = read_u16_slice(fp)
    val_entries.append((int(p[0]), int(p[1]), int(p[2]), arr))
print(f'val entries loaded: {len(val_entries)}')

# Build exact validation windows matching C++ run_val(val_batches=20, train_seed=20261214)
val_pairs = []  # (input_id, target_id) -> we evaluate target distribution p(target | prefix)
val_targets = Counter()
all_val_ctx_targets = []  # list of (prev_tok, target_tok)
for vb, (l, c, sg, arr) in enumerate(val_entries):
    L_seq = 512
    max_start = len(arr) - L_seq - 1
    rng = MT19937_64(20261214 + vb * 7919)
    bucket_toks = 0
    for br in range(16):
        st = rng.next_u64() % max_start if max_start > 1 else 0
        sp = arr[st:st + L_seq + 1]
        for s in range(L_seq):
            val_targets[sp[s + 1]] += 1
            all_val_ctx_targets.append((sp[s], sp[s + 1]))
            bucket_toks += 1

N_val_tok = sum(val_targets.values())
uniform_ce = math.log(V)
print(f'exact val target tokens = {N_val_tok}, uniform CE = {uniform_ce:.4f} nats (PPL={math.exp(uniform_ce):.1f})')

# Estimate train unigram & bigram counts from first 250k tokens of each training bucket
tr_lines = [l for l in Path(r'K:\SXPL4D\data\schedule_train.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
uni_counts = Counter()
bi_counts = Counter()
seen_lcs = set()
for l in tr_lines:
    p = l.split()
    l_id, c_id, sg = int(p[0]), int(p[1]), int(p[2])
    # include sigma=1 buckets primarily for same-distribution unigram/bigram stats, plus all if needed
    fp = Path(p[3].replace('\\', '/')) / 'tokens.u16'
    arr = read_u16_slice(fp, 250000)
    for i in range(len(arr) - 1):
        uni_counts[arr[i]] += 1
        uni_counts[arr[i + 1]] += (1 if i == 0 else 0)
        bi_counts[(arr[i], arr[i + 1])] += 1

N_tr_uni = sum(uni_counts.values())
# Kneser-like simple add-alpha unigram with alpha=0.1
alpha_u = 0.1
uni_ce = 0.0
alpha_b = 0.05
bi_ce = 0.0
inter_ce = 0.0
for (pt, t), cnt in Counter(all_val_ctx_targets).items():
    pass

# Faster aggregation over unique (prev,target) pairs from val
pair_counts = Counter(all_val_ctx_targets)
uni_ce = 0.0
bi_ce = 0.0
interp_ce = 0.0
for (pt, t), cnt in pair_counts.items():
    pu = (uni_counts[t] + alpha_u) / (N_tr_uni + alpha_u * V)
    # interpolated bigram: lambda=0.5 fixed or context-count-based backoff
    ctx_tot = uni_counts[pt]
    lam = ctx_tot / (ctx_tot + 50.0)
    pb = (bi_counts[(pt, t)] + alpha_b * pu * V * 0.01) / (ctx_tot + alpha_b * 100.0) if False else 0.0
    # proper interpolated bigram with add-k backoff to unigram:
    k = 2.0
    pb_smooth = (bi_counts[(pt, t)] + k * pu) / (ctx_tot + k)
    uni_ce -= cnt * math.log(pu)
    interp_ce -= cnt * math.log(pb_smooth)

uni_ce /= N_val_tok
interp_ce /= N_val_tok
out = {
    'val_tokens_evaluated': N_val_tok,
    'uniform_ce_nats': uniform_ce,
    'uniform_ppl': math.exp(uniform_ce),
    'unigram_ce_nats_from_train_est': uni_ce,
    'unigram_ppl': math.exp(uni_ce),
    'bigram_interp_ce_nats_from_train_est': interp_ce,
    'bigram_interp_ppl': math.exp(interp_ce),
}
Path(r'K:\SXPL4D\runs\ngram_baselines_val.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(out, indent=2, ensure_ascii=False))
