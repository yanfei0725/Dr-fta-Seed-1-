"""P1-ANS-MICRO + P2-INSTRUCT: 生成两套独立训练桶（MCQ / 自然语言问答）与隔离验证集。
与 DRAFTA-200 A/B 卷严格隔离；换行用真实 token 214。
"""
import json
import random
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(r"K:\SXPL4D")
OUT = ROOT / "data" / "p1_ans_micro"
MCQ_B = OUT / "mcq_bucket"
QA_B = OUT / "qa_bucket_v2"
HOLD = OUT / "holdout"
for d in [MCQ_B, QA_B, HOLD]:
    d.mkdir(parents=True, exist_ok=True)
Q200 = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
banned = [json.loads(l)["question"] for l in Q200.read_text(encoding="utf-8").splitlines() if l.strip()]


def too_similar(q):
    s = "".join(ch for ch in q if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    for b in banned:
        t = "".join(ch for ch in b if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
        if not s or not t:
            continue
        if s in t or t in s:
            return True
        cs, ct = set(s), set(t)
        if len(cs & ct) / max(1, len(cs | ct)) > 0.72:
            return True
    return False


def gen_base_items(rng, n):
    items = []
    elements = [("H", "氢"), ("He", "氦"), ("C", "碳"), ("N", "氮"), ("O", "氧"),
                ("Na", "钠"), ("Mg", "镁"), ("Al", "铝"), ("Si", "硅"), ("S", "硫"),
                ("Cl", "氯"), ("K", "钾"), ("Ca", "钙"), ("Fe", "铁"), ("Cu", "铜"),
                ("Zn", "锌"), ("Ag", "银"), ("Au", "金"), ("Ba", "钡"), ("Br", "溴")]
    units = [("米", "m"), ("秒", "s"), ("千克", "kg"), ("安培", "A"), ("伏特", "V"),
             ("欧姆", "Ω"), ("焦耳", "J"), ("瓦特", "W"), ("牛顿", "N"), ("帕斯卡", "Pa"),
             ("赫兹", "Hz"), ("开尔文", "K"), ("库仑", "C"), ("特斯拉", "T")]
    planets = ["水星", "金星", "地球", "火星", "木星", "土星", "天王星", "海王星"]
    cn_ants = [("大", "小"), ("高", "低"), ("快", "慢"), ("早", "晚"), ("亮", "暗"),
               ("重", "轻"), ("热", "冷"), ("长", "短"), ("宽", "窄"), ("深", "浅"),
               ("开", "关"), ("前", "后"), ("左", "右"), ("上", "下"), ("明", "暗"),
               ("加", "减"), ("乘", "除"), ("增", "减"), ("胜", "败"), ("进", "退")]
    while len(items) < n:
        fam = rng.randrange(8)
        if fam == 0:
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            op = rng.choice(["+", "-", "×"])
            if op == "+":
                q, c = f"{a} + {b} 等于多少？", a + b
            elif op == "-":
                hi, lo = max(a, b), min(a, b)
                q, c = f"{hi} - {lo} 等于多少？", hi - lo
            else:
                a, b = rng.randint(2, 19), rng.randint(2, 19)
                q, c = f"{a} × {b} 等于多少？", a * b
            ds = set()
            while len(ds) < 3:
                d = c + rng.choice([-3, -2, -1, 1, 2, 3, 5, -5, 10, -10])
                if d != c and d >= 0:
                    ds.add(d)
            correct, wrong = str(c), [str(x) for x in ds]
        elif fam == 1:
            b, c = rng.randint(2, 19), rng.randint(2, 39)
            a = b * c
            q = f"{a} ÷ {b} 等于多少？"
            ds = set()
            while len(ds) < 3:
                d = c + rng.choice([-3, -2, -1, 1, 2, 3, 4])
                if d > 0 and d != c:
                    ds.add(d)
            correct, wrong = str(c), [str(x) for x in ds]
        elif fam == 2:
            kind = rng.randrange(3)
            if kind == 0:
                m, acc = rng.randint(2, 20), rng.randint(2, 12)
                q, c = f"质量为 {m} kg 的物体受到 {m*acc} N 的合力，加速度是多少 m/s²？", acc
                unit = "m/s²"
            elif kind == 1:
                v, t = rng.randint(3, 30), rng.randint(2, 15)
                q, c = f"一辆车以 {v} m/s 匀速行驶 {t} 秒，行驶距离是多少米？", v * t
                unit = "米"
            else:
                m, v = rng.randint(2, 30), rng.randint(2, 15)
                q, c = f"质量 {m*v} kg、体积 {v} m³ 的物体密度是多少 kg/m³？", m
                unit = "kg/m³"
            ds = set()
            while len(ds) < 3:
                d = c + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, c])
                if d > 0 and d != c:
                    ds.add(d)
            correct, wrong = f"{c} {unit}", [f"{x} {unit}" for x in ds]
        elif fam == 3:
            kind = rng.randrange(2)
            if kind == 0:
                a, b = rng.randint(2, 25), rng.randint(2, 25)
                q, c = f"长为 {a} cm、宽为 {b} cm 的长方形面积是多少平方厘米？", a * b
                unit = "平方厘米"
            else:
                a = rng.randint(3, 30)
                q, c = f"边长为 {a} cm 的正方形周长是多少厘米？", 4 * a
                unit = "厘米"
            ds = set()
            while len(ds) < 3:
                d = c + rng.choice([-6, -4, -2, -1, 1, 2, 4, 6])
                if d > 0 and d != c:
                    ds.add(d)
            correct, wrong = f"{c} {unit}", [f"{x} {unit}" for x in ds]
        elif fam == 4:
            sym, name = rng.choice(elements)
            others = rng.sample([e for e in elements if e[0] != sym], 3)
            q = f"化学元素符号 {sym} 对应的中文名称是什么？"
            correct, wrong = name, [o[1] for o in others]
        elif fam == 5:
            cn, sym = rng.choice(units)
            others = rng.sample([u for u in units if u[1] != sym], 3)
            q = f"国际单位制中，{cn}的标准符号是什么？"
            correct, wrong = sym, [o[1] for o in others]
        elif fam == 6:
            kind = rng.randrange(2)
            if kind == 0:
                st = rng.randint(1, 20); d = rng.randint(2, 9)
                seq = [st + d * i for i in range(4)]
                q, c = f"数列 {', '.join(map(str, seq))}, ? 的下一项是多少？", seq[-1] + d
                ds = set()
                while len(ds) < 3:
                    x = c + rng.choice([-3, -2, -1, 1, 2, 3, d])
                    if x != c and x > 0:
                        ds.add(x)
                correct, wrong = str(c), [str(x) for x in ds]
            else:
                nums = rng.sample(range(10, 999), 4)
                q, c = "以下四个数中，哪一个最大？", max(nums)
                correct, wrong = str(c), [str(x) for x in nums if x != c]
        else:
            if rng.random() < 0.5:
                a, b = rng.choice(cn_ants)
                others = rng.sample([x for x in cn_ants if x[0] != a and x[1] != b], 3)
                q = f"「{a}」的反义词是以下哪一个？"
                correct, wrong = b, [o[1] for o in others]
            else:
                order = planets
                i = rng.randrange(1, len(order) - 1)
                q = f"太阳系八大行星按距太阳由近到远排列，{order[i]} 的前一颗行星是哪一颗？"
                correct = order[i - 1]
                wrong = rng.sample([p for p in order if p != correct and p != order[i]], 3)
        if too_similar(q):
            continue
        items.append((q, correct, wrong))
    return items


rng = random.Random(20270102)
seen = {}
for it in gen_base_items(rng, 4000):
    if it[0] not in seen:
        seen[it[0]] = it
    if len(seen) >= 1100:
        break
train_base = list(seen.values())[:1000]
train_qs = {q for q, _, _ in train_base}
hold_base = [it for it in list(seen.values())[1000:] if it[0] not in train_qs][:100]
assert len(hold_base) == 100, len(hold_base)

# 批量 tokenize 所有文本行
concepts = [
    ("水的化学式是什么？", "水的化学式是 H₂O，每个水分子由两个氢原子和一个氧原子组成。"),
    ("什么是牛顿第二定律？", "牛顿第二定律说明物体的加速度与所受合力成正比、与质量成反比，公式是 F = ma。"),
    ("速度的定义是什么？", "速度表示单位时间内物体位置变化的快慢，计算公式是速度等于路程除以时间。"),
    ("什么是密度？", "密度是单位体积物质的质量，公式为 ρ = m / V，常用单位是 kg/m³。"),
    ("太阳系有哪些行星？", "太阳系有八颗行星，按离太阳由近到远依次是水星、金星、地球、火星、木星、土星、天王星和海王星。"),
    ("地球为什么会有昼夜交替？", "地球绕自转轴自转，使不同地区轮流朝向太阳，因此产生昼夜交替。"),
    ("什么是化学反应？", "化学反应是物质之间发生原子重新组合、生成新物质的过程，反应前后元素种类守恒。"),
    ("为什么物体受到合力会产生加速度？", "根据牛顿第二定律，合力改变物体的运动状态，使物体获得与合力同方向的加速度。"),
    ("什么是加速度？", "加速度是速度随时间的变化率，单位是 m/s²，方向与速度变化量方向相同。"),
    ("氧气在空气中的体积占比大约是多少？", "干燥空气中氧气约占 21%，氮气约占 78%，其余为稀有气体和二氧化碳等。"),
    ("什么是质量守恒定律？", "在封闭系统中，化学反应前后各物质的总质量保持不变，因为原子没有被创造或消灭。"),
    ("正方形面积如何计算？", "正方形面积等于边长的平方，即 S = a × a，其中 a 是边长。"),
    ("长方形面积如何计算？", "长方形面积等于长乘以宽，即 S = a × b。"),
    ("圆的面积公式是什么？", "圆的面积等于圆周率乘以半径的平方，即 S = πr²。"),
    ("什么是功率？", "功率表示单位时间内完成的功，公式是 P = W / t，单位是瓦特（W）。"),
    ("什么是功？", "力使物体沿力的方向移动时所做的功等于力乘以位移，即 W = F × s，单位是焦耳。"),
    ("为什么冬天呼出的气体会形成白雾？", "呼出的温暖水蒸气遇到冷空气后液化成微小水滴，形成可见的白雾。"),
    ("什么是惯性？", "惯性是物体保持原有运动状态不变的性质，质量越大惯性越大。"),
    ("电流的单位是什么？", "电流的国际单位是安培，符号 A；电压单位是伏特 V，电阻单位是欧姆 Ω。"),
    ("植物为什么需要光合作用？", "植物通过光合作用把二氧化碳和水转化为有机物并释放氧气，从中获得生长所需的能量。"),
]

all_lines = set()
for q, c, w in train_base + hold_base:
    all_lines.add(q)
    all_lines.update([c] + w)
    all_lines.add("题目：" + q)
    for v in [c] + w:
        for k in "ABCD":
            all_lines.add(f"{k}. {v}")
for q, a in concepts:
    for prefix in ["", "请解释一下：", "简单回答："]:
        all_lines.add(prefix + q)
    all_lines.add(a)
    all_lines.add(a + "此外，理解这个概念时需要注意单位和适用条件。")
all_lines.update(["请从四个选项中选择一个。", "答案："])
NL = 214
ip = OUT / "enc_in.txt"
op = OUT / "enc_out.txt"
uniq = sorted(all_lines)
ip.write_text("\n".join(uniq) + "\n", encoding="utf-8")
subprocess.run([str(ROOT / "build" / "sxpl_tok.exe"), "verify",
                str(ROOT / "tokenizer" / "sxpl_bpe.txt"), str(ip), str(op)],
               check=True, stdout=subprocess.DEVNULL)
EM = {}
for u, o in zip(uniq, op.read_text(encoding="utf-8").splitlines()):
    EM[u] = [int(x) for x in o.split()] if o.strip() else []


def lines_toks(*ls):
    out = []
    for i, l in enumerate(ls):
        if i:
            out.append(NL)
        out.extend(EM[l])
    return out


def mcq_example(q, c, w, gold_pos):
    vals = w[:]
    vals.insert(gold_pos, c)
    body = lines_toks("题目：" + q, *[f"{k}. {vals[i]}" for i, k in enumerate("ABCD")],
                      "请从四个选项中选择一个。", "答案：")
    return [2, 5] + body + [6, 11, 48 + gold_pos, 14], "ABCD"[gold_pos]


def write_bucket(d, seqs, meta_extra=None):
    flat = []
    for t in seqs:
        flat.extend(t)
    arr = np.array(flat, dtype=np.uint16)
    arr.tofile(d / "tokens.u16")
    np.full(len(arr), 255, dtype=np.uint8).tofile(d / "ast.u8")
    np.array([0, len(arr)], dtype=np.uint32).tofile(d / "offsets.u32")
    (d / "cons.u16").write_bytes(b"")
    meta = {"n_tokens": len(arr), "n_docs": 1, "n_pairs": 0, "lang": "zh", "lang_idx": 0,
            "content": "mcq_micro" if d == MCQ_B else "instruct_qa", "content_idx": 7, "sigma": 0,
            "is_validation": False, "path": str(d)}
    if meta_extra:
        meta.update(meta_extra)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(arr)


# ---- Stage 1: MCQ 训练桶 + 隔离验证集 ----
tr = []
for q, c, w in train_base:
    for gp in range(4):
        t, _ = mcq_example(q, c, w, gp)
        tr.append(t)
rng.shuffle(tr)
n_mcq = write_bucket(MCQ_B, tr)

ho = []
up = OUT / "enc_hold.txt"
up_ids = OUT / "enc_hold.ids"
hold_prompts = []
for q, c, w in hold_base:
    for gp in range(4):
        vals = w[:]
        vals.insert(gp, c)
        prompt = "题目：" + q + "\n" + "\n".join(f"{k}. {vals[i]}" for i, k in enumerate("ABCD")) \
                 + "\n请从四个选项中选择一个。\n答案："
        hold_prompts.append((prompt, "ABCD"[gp]))


def verify_lines(texts):
    ip2 = OUT / "v_in.txt"; op2 = OUT / "v_out.txt"
    ip2.write_text("\n".join(texts) + "\n", encoding="utf-8")
    subprocess.run([str(ROOT / "build" / "sxpl_tok.exe"), "verify",
                    str(ROOT / "tokenizer" / "sxpl_bpe.txt"), str(ip2), str(op2)],
                   check=True, stdout=subprocess.DEVNULL)
    return [[int(x) for x in l.split()] for l in op2.read_text(encoding="utf-8").splitlines()]


hp_ids = [lines_toks(*p.split("\n")) for p, _ in hold_prompts]
_chk = [(b, i % 4, hp_ids[i]) for i, b in enumerate([b for b in hold_base for _ in range(4)])]
_bad = [i for i, (b, gp, ids) in enumerate(_chk) if [2, 5] + ids + [6, 11] != mcq_example(b[0], b[1], b[2], gp)[0][:-2]]
assert not _bad, f"holdout mismatch {len(_bad)} first={_bad[0]} got={hp_ids[_bad[0]][:30]} want={mcq_example(_chk[_bad[0]][0][0],_chk[_bad[0]][0][1],_chk[_bad[0]][0][2],_chk[_bad[0]][1])[0][2:32]}"

with (HOLD / "input.jsonl").open("w", encoding="utf-8") as f:
    for i, (p, g) in enumerate(hold_prompts):
        f.write(json.dumps({"id": f"HOLD_{i:04d}", "prompt": "<u>" + p + "<a><ans>",
                            "max_new": 8, "temp": 0, "top_k": 1, "gold": g}, ensure_ascii=False) + "\n")

# ---- Stage 2: 自然语言问答训练桶（与 MCQ 分开） ----
qa_seqs = []
# 概念问答（多种提问措辞，短/长回答）
qa_pairs = []
for q, a in concepts:
    if too_similar(q):
        continue
    for prefix in ["", "请解释一下：", "简单回答："]:
        qa_pairs.append((prefix + q, a))
    qa_pairs.append((q, a + "此外，理解这个概念时需要注意单位和适用条件。"))

# 数学推导问答（分步骤，覆盖加减乘除、方程、几何、物理）
math_lines = set()
def add_math_seq(q_text, a_text):
    math_lines.add(q_text); math_lines.add(a_text)

qa_extra = []
for _ in range(2500):
    kind = rng.randrange(6)
    if kind == 0:
        a, b = rng.randint(2, 200), rng.randint(2, 200)
        q = f"计算 {a} + {b} 的结果，并写出计算过程。"
        ans = f"把两个数相加：{a} + {b} = {a+b}。所以结果是 {a+b}。"
    elif kind == 1:
        hi, lo = rng.randint(20, 300), rng.randint(2, 19)
        q = f"计算 {hi} - {lo}，并说明步骤。"
        ans = f"从 {hi} 中减去 {lo}：{hi} - {lo} = {hi-lo}。因此答案是 {hi-lo}。"
    elif kind == 2:
        a, b = rng.randint(3, 29), rng.randint(3, 29)
        q = f"{a} 乘以 {b} 等于多少？请写出推导。"
        ans = f"乘法可以看成 {b} 个 {a} 相加：{a} × {b} = {a*b}。答案是 {a*b}。"
    elif kind == 3:
        b, c = rng.randint(2, 19), rng.randint(2, 39)
        a = b * c
        q = f"求 {a} ÷ {b} 的值，并写出验算。"
        ans = f"因为 {b} × {c} = {a}，所以 {a} ÷ {b} = {c}。验算：{c} × {b} = {a}，正确。"
    elif kind == 4:
        a = rng.randint(3, 30)
        q = f"边长为 {a} cm 的正方形，周长和面积分别是多少？"
        ans = f"正方形周长等于 4 倍边长：4 × {a} = {4*a} cm；面积等于边长平方：{a} × {a} = {a*a} 平方厘米。"
    else:
        m, acc = rng.randint(2, 20), rng.randint(2, 12)
        q = f"质量 {m} kg 的物体受到 {m*acc} N 的合力，求加速度。"
        ans = f"根据牛顿第二定律 F = ma，加速度 a = F / m = {m*acc} / {m} = {acc} m/s²。"
    qa_extra.append((q, ans))

# 阅读理解问答（短段落 + 问题）
names = ["小林", "小周", "小陈", "小吴", "小郑", "小孙", "小赵", "小钱", "小冯", "小蒋", "小沈", "小韩", "小杨", "小朱", "小秦", "小尤", "小许", "小何", "小吕", "小施", "小张", "小孔", "小曹", "小严", "小华", "小金", "小魏", "小陶", "小姜", "小戚"]
cities = ["杭州", "成都", "青岛", "西安", "南京", "苏州", "武汉", "天津", "重庆", "长沙", "郑州", "济南", "合肥", "福州", "厦门", "昆明", "贵阳", "沈阳", "大连", "哈尔滨", "长春", "石家庄", "太原", "兰州", "南昌", "南宁", "海口", "宁波", "无锡", "洛阳"]
for _ in range(400):
    nm = rng.choice(names)
    c1 = rng.choice(cities)
    y1 = rng.randint(1990, 2005)
    y2 = y1 + rng.randint(3, 10)
    c2 = rng.choice([x for x in cities if x != c1])
    passage = f"{nm}在 {y1} 年至 {y2} 年住在{c1}，之后搬到{c2}。"
    if rng.random() < 0.5:
        q = f"阅读上文：{nm}在 {y1+1} 年住在哪座城市？"
        ans = f"根据段落，{y1+1} 年落在 {y1} 至 {y2} 年区间内，因此{nm}当时住在{c1}。"
    else:
        q = f"阅读上文：{nm}后来搬到了哪座城市？"
        ans = f"段落说明{nm}之后搬到了{c2}，所以后来居住的城市是{c2}。"
    qa_extra.append((q, ans))

all_qa = qa_pairs + qa_extra
rq = verify_lines([x for pair in all_qa for x in pair])
for i, (q, a) in enumerate(all_qa):
    qids, aids = rq[2*i], rq[2*i+1]
    qa_seqs.append([2, 5] + qids + [6] + aids + [14])

# replay 由 schedule TSV 统一提供，桶内不放随机切片

rng.shuffle(qa_seqs)
n_qa = write_bucket(QA_B, qa_seqs)
print("MCQ train:", len(tr), "examples,", n_mcq, "tokens; holdout:", len(hold_prompts))
print("QA train:", len(qa_seqs), "docs,", n_qa, "tokens")
print("MCQ sample:", [EM.get("题目：", [])[:3]], "newline tokens:", sum(t.count(NL) for t in tr[:100]))
