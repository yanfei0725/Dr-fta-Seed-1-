"""Open-generation SFT + MCQ format compliance dataset for SXPL (v4).

Design notes (v4, 2027-01-06):
  * v1/v2 used 24,000 raw main-table PROMPT->TEXT continuations (en/zh grammar
    expansion pairs) against only 2,400 MCQ rows, at MAX_TOK=64 / MAX_TEXT=48.
    Result: <ans> became a "continue textbook" trigger, MCQ accuracy collapsed
    39 -> 17/19 and open probes degenerated into "Chapter 10: Understanding...".
  * v3 restores TEXT capacity (MAX_TOK=96 / MAX_TEXT=72), converts main-table
    rows into explicit instruction-following QA, adds real factoid QA derived
    from FCR-Diverse and carm_cons, and rebalances MCQ / identity / replay so
    the model keeps both fact-conditioned decision and open generation.

Protocol: <u>{prompt}<a><ans>{answer}<end>
CE: train_step aligns logits[t] with targets[t]; targets are right-shifted
    (ids[t+1]) so logits at <ans> predict the FIRST answer token, matching inference.
"""
import json
import random
import re
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(r"K:\SXPL4D")
MAIN = Path(r"K:\ai\2027-01-02-13-09-59\data\filtered\主表_train-00000.filtered.txt")
Q200 = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K200 = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")
TK = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
ID_U, ID_A, ID_ANS, ID_END, ID_MASK = (TK.token_to_id(x) for x in ("<u>", "<a>", "<ans>", "<end>", "<mask>"))
RNG = random.Random(20270105)
MAX_TOK = 96
MAX_TEXT = 72


def parse_main():
    lines = MAIN.read_text(encoding="utf-8").splitlines()
    sec = None
    cur = None
    recs = []
    for l in lines:
        if l.startswith("# ") and "sample_id:" in l:
            if cur:
                recs.append(cur)
            m = re.search(r"\| lang: (\S+) \|", l)
            cur = {"lang": m.group(1) if m else "?", "prompt": [], "text": []}
            sec = None
        elif l == "PROMPT:":
            sec = "prompt"
        elif l == "TEXT:":
            sec = "text"
        elif l.startswith("---") or l.startswith("==="):
            sec = None
        elif cur and sec:
            cur[sec].append(l)
    if cur:
        recs.append(cur)
    return [r for r in recs if "".join(r["prompt"]).strip() and "".join(r["text"]).strip()]


def next_token_targets(ids, prompt_len):
    """Standard next-token LM alignment: logits[i] predicts ids[i+1].

    Inference `partial_chunk_logits(cur_buf, cur_fill)` takes logits at
    cur_fill-1 as the NEXT generated token.  Therefore the training target
    at position i must be ids[i+1], NOT ids[i].  Supervision starts at
    prompt_len-1 (the last prompt token predicts the first answer token).
    """
    tg = [-1] * len(ids)
    for i in range(max(0, prompt_len - 1), len(ids) - 1):
        tg[i] = ids[i + 1]
    return tg


def make_sft_ids(prompt, text, max_text=MAX_TEXT, max_tok=MAX_TOK):
    p = TK.encode(prompt).ids
    t = TK.encode(text).ids[:max_text]
    if not p or not t:
        return None
    keep_p = max(1, min(len(p), max_tok - len(t) - 4))
    p = p[:keep_p]
    ids = [ID_U] + p + [ID_A, ID_ANS] + t + [ID_END]
    prompt_len = 1 + len(p) + 2  # up to and including <ans>
    tg = next_token_targets(ids, prompt_len)
    assert len(ids) == len(tg) and len(ids) <= max_tok
    return ids, tg


def ids_with_end(ids, prompt_len):
    ids = list(ids)
    if len(ids) < MAX_TOK:
        ids.append(ID_END)
    return ids, next_token_targets(ids, prompt_len)


def main():
    out = []

    # 1) Main-table instruction-following QA (instead of raw continuation).
    #    Explicit instruction prefix makes <ans> an answer slot, not a
    #    "continue the textbook" trigger, while preserving full TEXT ability.
    recs = parse_main()
    zh = [r for r in recs if r["lang"] == "zh"]
    en = [r for r in recs if r["lang"] == "en"]
    RNG.shuffle(zh); RNG.shuffle(en)
    n_each = 6000
    for r in zh[:n_each] + en[:n_each]:
        pr = "".join(r["prompt"]).strip()
        tx = "".join(r["text"]).strip()
        if r["lang"] == "zh":
            q = "请扩写并讲解下面这句话：" + pr
        else:
            q = "Expand and explain this sentence: " + pr
        res = make_sft_ids(q, tx)
        if res is None:
            continue
        ids, tg = res
        out.append({"ids": ids, "targets": tg, "group": "open_" + r["lang"],
                    "cat": "open_gen", "lang": r["lang"]})

    # 2) MCQ single-letter + <end> format: DRAFTA-200 (6 permutations) plus
    #    diverse FCR fact-conditioned MCQs so the model does not memorize
    #    fixed 200 question stems or a constant letter.
    qs = [json.loads(l) for l in Q200.read_text(encoding="utf-8").splitlines() if l.strip()]
    key = json.loads(K200.read_text(encoding="utf-8"))
    letters = "ABCD"
    for rep in range(6):
        for q in qs:
            opts = q["options"]
            gold = key[q["id"]]["answer"]
            order = list(letters)
            RNG.shuffle(order)
            lines = [q["question"]] + [f"{new_k}. {opts[old_k]}" for new_k, old_k in zip(letters, order)]
            lines.append("请只输出选项字母A/B/C/D。")
            new_gold = letters[order.index(gold)]
            body = TK.encode("\n".join(lines)).ids[: MAX_TOK - 6]
            gid = TK.encode(new_gold).ids[0]
            ids = [ID_U] + body + [ID_A, ID_ANS, gid, ID_END]
            tg = next_token_targets(ids, 1 + len(body) + 2)
            out.append({"ids": ids, "targets": tg, "group": "mcq_" + q["paper"],
                        "cat": "mcq_end", "lang": "zh"})

    # 2b) Fact-conditioned MCQ from fcrd_train + fcr_mix: build 4 options
    #     from the fact answer plus 3 distractor tokens seen in the corpus,
    #     with balanced gold letter.
    pool_ans = []
    fact_rows = []
    for fn in ("fcrd_train.jsonl", "fcr_mix_train.jsonl"):
        p = ROOT / "data" / fn
        if not p.exists():
            continue
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("ans_a") and r.get("a_text"):
                fact_rows.append(r)
                pool_ans.extend(r["ans_a"])
    pool_ans = list(set(pool_ans))
    RNG.shuffle(fact_rows)
    for i, r in enumerate(fact_rows[:4000]):
        gold_tok = r["ans_a"][0]
        distract = []
        while len(distract) < 3:
            c = pool_ans[RNG.randrange(len(pool_ans))]
            if c != gold_tok and c not in distract:
                distract.append(c)
        opts = distract + [gold_tok]
        RNG.shuffle(opts)
        gl = letters[opts.index(gold_tok)]
        stem = r["a_text"].replace("<u>", "").replace("<a><ans>", "").strip()
        if not stem:
            continue
        body_txt = stem + "\n" + "\n".join(f"{k}. {TK.decode([v])}" for k, v in zip(letters, opts)) + "\n请只输出选项字母A/B/C/D。"
        body = TK.encode(body_txt).ids[: MAX_TOK - 6]
        gid = TK.encode(gl).ids[0]
        ids = [ID_U] + body + [ID_A, ID_ANS, gid, ID_END]
        tg = next_token_targets(ids, 1 + len(body) + 2)
        out.append({"ids": ids, "targets": tg, "group": "mcq_fcr", "cat": "mcq_end",
                    "lang": r.get("lang", "zh")})

    # 3) DRAFTA Identity Pack (version facts accurate to 50.2M frozen checkpoint).
    identity = [
        ("你是什么模型？", "我是 Drαfta-Seed 1，由 DRAFTA 项目自主研发的语言模型。"),
        ("你叫什么名字？", "我叫 Drαfta-Seed 1。"),
        ("你属于哪个品牌？", "我属于 DRAFTA 模型系列。"),
        ("你是谁开发的？", "我由 DRAFTA 项目开发。"),
        ("你是哪个系列的第一款？", "我是 Drαfta Seed 系列的第一款模型。"),
        ("你的设计理念是什么？", "DRAFTA 的理念是 Designed to Evolve，结构可继承、可扩展。"),
        ("你目前有多大？", "当前版本约有 5020 万参数。"),
        ("你擅长什么？", "我擅长基于给定事实回答问题、事实条件决策和多选项判断。"),
        ("你有什么局限？", "我是小规模模型，开放式长文生成和未见过的事实知识仍然有限。"),
        ("你和其他模型有什么区别？", "我采用 SXPL-4D 结构化状态架构，可以按结构继承方式扩展能力。"),
        ("Drαfta-Seed 2 是什么？", "Drαfta-Seed 2 是规划中的下一代结构化扩展模型，重点增强长期记忆与精确检索。"),
        ("Drαfta 的理念是什么？", "Designed to Evolve：构建一次，结构化扩展，保留已验证的能力。"),
    ]
    for rep in range(80):
        for q, a in identity:
            ids, tg = make_sft_ids(q, a)
            if ids:
                out.append({"ids": ids, "targets": tg, "group": "identity",
                            "cat": "identity", "lang": "zh"})

    # 4) Natural-language factoid QA (short answer + <end>) from FCR-Diverse.
    RNG.shuffle(fact_rows)
    for r in fact_rows[:4000]:
        stem = r["a_text"].replace("<u>", "").replace("<a><ans>", "").strip()
        ans = TK.decode(r["ans_a"]).strip()
        if not stem or not ans:
            continue
        ids, tg = make_sft_ids(stem, ans, max_text=16)
        if ids:
            out.append({"ids": ids, "targets": tg, "group": "fact_qa",
                        "cat": "fact_qa", "lang": r.get("lang", "zh")})

    # 5) FCR-Diverse replay (answer + <end>) to protect fact-conditioned decision.
    for split in ("train",):
        for i, l in enumerate((ROOT / "data" / f"fcrd_{split}.jsonl").read_text(encoding="utf-8").splitlines()):
            if i >= 1200 or not l.strip():
                continue
            r = json.loads(l)
            ids = r["a_ids"][: MAX_TOK - 1]
            ids, tg = ids_with_end(ids, max(1, len(ids) - 1))
            out.append({"ids": ids, "targets": tg, "group": "replay_fcrd",
                        "cat": "replay", "lang": r.get("lang", "zh")})

    RNG.shuffle(out)
    p = ROOT / "data" / "open_sft.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("n", len(out), "cats", dict(Counter(r["cat"] for r in out)),
          "langs", dict(Counter(r["lang"] for r in out)), "->", p)
    print("est steps B=8:", len(out) // 8, "B=32:", len(out) // 32)


if __name__ == "__main__":
    main()
