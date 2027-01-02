"""P4-GRADIENT-ATTRIBUTION: deterministic probe builder.
Categories: 0=fact_entity, 1=answer_content, 2=punctuation, 3=fixed_template, 4=plain_context.
Tokens are encoded by the native sxpl_tok verify binary and explicitly joined with token 214 (newline)
so no BPE boundary merging can drop newline tokens.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "scratch_lt" / "p4_grad_attr"
OUT.mkdir(parents=True, exist_ok=True)
TOK = ROOT / "build" / "sxpl_tok.exe"
BPE = ROOT / "tokenizer" / "sxpl_bpe.txt"
CATS = ["fact_entity", "answer_content", "punctuation", "fixed_template", "plain_context"]
NL = 214
SPECIAL = {"<u>": 5, "<a>": 6, "<ans>": 11, "<end>": 14, "<sep>": 7, "<rel>": 8, "<time>": 9}

_cache = {}


def enc(text):
    if text in _cache:
        return _cache[text]
    if not text:
        return []
    # one line only; no newline inside text
    assert "\n" not in text, text
    ip = OUT / "_tok_in.txt"
    op = OUT / "_tok_out.txt"
    ip.write_text(text + "\n", encoding="utf-8")
    subprocess.run([str(TOK), "verify", str(BPE), str(ip), str(op)],
                   check=True, stdout=subprocess.DEVNULL)
    ids = [int(x) for x in op.read_text(encoding="utf-8").strip().split()]
    _cache[text] = ids
    return ids


def segs_to_tokens(segs):
    """segs: list of (cat, text_or_int_or_list_of_ints)."""
    toks, cats = [], []
    for cat, item in segs:
        if isinstance(item, int):
            ids = [item]
        elif isinstance(item, list):
            ids = item
        else:
            ids = enc(item)
        toks.extend(ids)
        cats.extend([cat] * len(ids))
    return toks, cats


probes = []


def add(id, tag, segs):
    toks, cats = segs_to_tokens(segs)
    # answer first-token position is the last supervised position (predicts last token)
    ans_pos = len(toks) - 2
    probes.append({"id": id, "tag": tag, "tokens": toks, "cats": cats, "ans_pos": ans_pos})


U, A, ANS, END = 5, 6, 11, 14
# FACT probes (minimal single-fact substitution)
add("FACT_A_short", "fact", [(3, U), (0, "小明住在北京。"), (2, NL), (4, "问：小明住在哪里？"), (3, [A, ANS]), (1, "北京")])
add("FACT_B_short", "fact", [(3, U), (0, "小明住在上海。"), (2, NL), (4, "问：小明住在哪里？"), (3, [A, ANS]), (1, "上海")])
add("FACT_C_short", "fact", [(3, U), (0, "小明住在北京。小红住在上海。"), (2, NL), (4, "问：小红住在哪里？"), (3, [A, ANS]), (1, "上海")])
FILLER = "背景资料：本次记录用于说明城市与人员的居住信息，以下条目按顺序排列，每条均包含姓名、时间与地点三个字段，供后续核对使用。"
for suffix, fact, q, ans in [
    ("A_long", "小明住在北京。", "问：小明住在哪里？", "北京"),
    ("B_long", "小明住在上海。", "问：小明住在哪里？", "上海"),
    ("C_long", "小明住在北京。小红住在上海。", "问：小红住在哪里？", "上海"),
]:
    segs = [(3, U)]
    for _ in range(4):
        segs += [(4, FILLER), (2, NL)]
    segs += [(0, fact), (2, NL), (4, q), (3, [A, ANS]), (1, ans)]
    add("FACT_" + suffix, "fact_long", segs)
add("FACT_A_plain", "fact_plain", [(0, "小明住在北京。"), (4, "小红住在上海。"), (4, "问：小明住在哪里？"), (3, "答案："), (1, "北京")])
add("FACT_B_plain", "fact_plain", [(0, "小明住在上海。"), (4, "小红住在北京。"), (4, "问：小明住在哪里？"), (3, "答案："), (1, "上海")])
# MATH probes
add("MATH_A_short", "math", [(3, U), (4, "2 + 3 = ?"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, "5")])
add("MATH_B_short", "math", [(3, U), (4, "4 + 5 = ?"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, "9")])
segs = [(3, U)]
for _ in range(4):
    segs += [(4, FILLER), (2, NL)]
segs += [(4, "2 + 3 = ?"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, "5")]
add("MATH_A_long", "math_long", segs)
# MCQ probes
add("MCQ_A", "mcq", [(3, U), (4, "题目：2+3等于多少？"), (2, NL), (3, "A. "), (0, "5"), (2, NL),
                     (3, "B. "), (0, "4"), (2, NL), (3, "C. "), (0, "6"), (2, NL), (3, "D. "), (0, "7"), (2, NL),
                     (3, "请从四个选项中选择一个。"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, "A")])
add("MCQ_C", "mcq", [(3, U), (4, "题目：2+3等于多少？"), (2, NL), (3, "A. "), (0, "4"), (2, NL),
                     (3, "B. "), (0, "6"), (2, NL), (3, "C. "), (0, "5"), (2, NL), (3, "D. "), (0, "7"), (2, NL),
                     (3, "请从四个选项中选择一个。"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, "C")])
for suffix, oa, ob, oc, ans in [("A_long", "5", "4", "6", "A"), ("C_long", "4", "6", "5", "C")]:
    segs = [(3, U)]
    for _ in range(4):
        segs += [(4, FILLER), (2, NL)]
    segs += [(4, "题目：2+3等于多少？"), (2, NL), (3, "A. "), (0, oa), (2, NL),
             (3, "B. "), (0, ob), (2, NL), (3, "C. "), (0, oc), (2, NL), (3, "D. "), (0, "7"), (2, NL),
             (3, "请从四个选项中选择一个。"), (2, NL), (4, "答案："), (3, [A, ANS]), (1, ans)]
    add("MCQ_" + suffix, "mcq_long", segs)
# Plain natural language probes
add("NL_CHEM", "nl", [(4, "水的化学式是什么？"), (3, "答案："), (1, "H2O")])
add("NL_DAYNIGHT", "nl", [(4, "地球为什么有昼夜？"), (3, "答案："), (1, "地球自转")])
add("NL_SPEED", "nl", [(4, "速度的定义是什么？"), (3, "答案："), (1, "位移与时间的比值")])


# Real training bucket samples (deterministic slice, seed=20261214)
import struct
PUNCT = {214, 29, 356, 867, 287, 1245, 16142, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41}
TEMPL = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
MCQ_IDS = {48, 49, 50, 51}


def bucket_sample(dirname, tag, start):
    p = ROOT / "data" / "buckets_train" / dirname / "tokens.u16"
    raw = p.read_bytes()
    n = len(raw) // 2
    L = 512
    st = start % max(1, n - L - 1)
    vals = struct.unpack_from("<" + "H" * L, raw, st * 2)
    cats = []
    for v in vals:
        if v in TEMPL:
            cats.append(3)
        elif v in PUNCT:
            cats.append(2)
        elif v in MCQ_IDS or v in {5433, 7020}:
            cats.append(1)
        else:
            cats.append(4)
    probes.append({"id": "BUCKET_" + tag, "tag": "bucket_" + tag, "tokens": list(vals),
                   "cats": cats, "ans_pos": L - 2})


bucket_sample("L0_C6_S0", "C6", 20261214)
bucket_sample("L0_C0_S1", "L0", 20261214)
bucket_sample("L0_C5_S0", "C5", 20261214)

# Choose grad positions: answer position + up to 2 per category (deterministic order)
for pr in probes:
    toks, cats, ans_pos = pr["tokens"], pr["cats"], pr["ans_pos"]
    picked = [ans_pos]
    per_cat = {c: 0 for c in range(5)}
    # sweep from end backwards so recent context and answer-related positions get coverage
    for i in range(len(toks) - 2, -1, -1):
        c = cats[i]
        if per_cat.get(c, 0) < 2 and i not in picked and (i == ans_pos or abs(i - ans_pos) <= 160 or pr["tag"].startswith("bucket")):
            picked.append(i)
            per_cat[c] = per_cat.get(c, 0) + 1
    if pr["tag"].startswith("bucket"):
        picked = sorted(set(picked + [64, 128, 192, 256, 320, 384, 448]))
    # 7-chunk (207-token) probes hit an HIP fault in the train_step backward path;
    # keep full-position forward CE/p/gp diagnostics but skip full-parameter backward for those two probes.
    if ((len(toks) + 31) // 32) == 7:
        picked = []
    pr["grad_pos"] = sorted(set(picked))
    assert all(0 <= i < len(toks) - 1 for i in pr["grad_pos"])

lines = []
for pr in probes:
    lines.append("|".join([
        pr["id"], pr["tag"],
        ",".join(map(str, pr["tokens"])),
        ",".join(map(str, pr["grad_pos"])),
        ",".join(map(str, pr["cats"])),
    ]))
(OUT / "probes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "probes_meta.json").write_text(json.dumps(
    {"categories": CATS, "probes": [{k: pr[k] for k in ("id", "tag", "ans_pos", "grad_pos")} for pr in probes]},
    ensure_ascii=False, indent=1), encoding="utf-8")
print("PROBES", len(probes), "GRAD_POS", sum(len(p["grad_pos"]) for p in probes),
      "TOKENS", sum(len(p["tokens"]) for p in probes))
