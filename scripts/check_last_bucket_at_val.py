from pathlib import Path

lines = [l.split() for l in Path(r'K:\SXPL4D\data\schedule_train.tsv').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
print('n_entries =', len(lines))
p = [float(x[4]) for x in lines]
c = [int(x[1]) for x in lines]
l = [int(x[0]) for x in lines]
sg = [int(x[2]) for x in lines]
print('sum p =', sum(p))
sp = sum(p)
p = [x / sp for x in p]

deficit = [0.0] * len(p)
seq = []
# simulate 3100 micro-step bucket calls for bp=1 (SXPL); for Baseline bp=4 each bucket held 4 micro-steps
for i in range(3100):
    best = 0
    bv = -1e100
    for j in range(len(p)):
        deficit[j] += p[j]
        if deficit[j] > bv:
            bv = deficit[j]
            best = j
    deficit[best] -= 1.0
    seq.append(best)

print('SXPL bp=1 (bucket index 0..19 at step st-1 = last micro-step before val):')
for st in range(150, 1801, 150):
    idx = seq[st - 1]
    print(f's={st:4d} st%20={st%20:2d} last_bucket_entry={idx:2d} (L={l[idx]} C={c[idx]} S={sg[idx]})')

deficit = [0.0] * len(p)
# Baseline bp=4: 1 pick per 4 micro-steps
seq_b = []
for i in range(3100 // 4 + 10):
    best = 0
    bv = -1e100
    for j in range(len(p)):
        deficit[j] += p[j]
        if deficit[j] > bv:
            bv = deficit[j]
            best = j
    deficit[best] -= 1.0
    seq_b.append(best)
print('\nBaseline bp=4 (bucket at opt step st = seq_b[st-1]):')
for st in range(150, 1801, 150):
    idx = seq_b[st - 1]
    print(f's={st:4d} st%20={st%20:2d} last_bucket_entry={idx:2d} (L={l[idx]} C={c[idx]} S={sg[idx]})')

