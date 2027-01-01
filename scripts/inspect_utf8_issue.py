data = open(r'K:\SXPL4D\runs\RegMix_struct2pct\eval\ood_pred_RegMix_struct2pct.jsonl', 'rb').read()
for pos in (2275,):
    seg = data[max(0, pos - 20):pos + 20]
    print(f'bytes at {pos}:', seg.hex(' '))
    print('context repr (errors=replace):', repr(data[max(0, pos - 120):pos + 120].decode('utf-8', errors='replace')))

# Find all invalid UTF-8 spots and see pattern (count & examples of surrounding JSON keys)
bad = []
i = 0
n = len(data)
while i < n:
    b = data[i]
    if b < 0x80:
        i += 1
        continue
    if 0xC2 <= b <= 0xDF and i + 1 < n and 0x80 <= data[i + 1] <= 0xBF:
        i += 2
    elif 0xE0 <= b <= 0xEF and i + 2 < n and all(0x80 <= x <= 0xBF for x in data[i + 1:i + 3]):
        i += 3
    elif 0xF0 <= b <= 0xF4 and i + 3 < n and all(0x80 <= x <= 0xBF for x in data[i + 1:i + 4]):
        i += 4
    else:
        bad.append(i)
        i += 1
print('total invalid-byte occurrences:', len(bad), 'first 10 positions:', bad[:10])
for p in bad[:5]:
    print('--- pos', p, '---')
    print('hex:', data[max(0, p - 8):p + 8].hex(' '))
    print('text around:', repr(data[max(0, p - 160):min(n, p + 80)].decode('utf-8', errors='replace')))
