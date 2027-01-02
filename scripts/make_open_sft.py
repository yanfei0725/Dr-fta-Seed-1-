"""Open-generation SFT + MCQ format compliance dataset for SXPL.

Sources:
  1. Main table: K:/ai/2027-01-02-13-09-59/data/filtered/主表_train-00000.filtered.txt
     (442515 PROMPT/TEXT pairs, ~279M est tokens; 382K en / 60K zh)
     -> sampled 1:1 zh/en, TEXT truncated to <=96 tokens, protocol:
        <u>{prompt}<a><ans>{text}<end>
  2. DRAFTA-200 questions (A/B papers, 200 items) -> MCQ single-letter + <end> format,
     with option-order permutation for augmentation.
  3. FCR-Diverse replay (small) to protect fact-conditioned decision ability.

Output: data/open_sft.jsonl with fields:
  ids: list[int32], targets: list[int32] (-1 for prompt tokens, token id for answer tokens),
  group, cat, lang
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
MAX_TOK = 64
MAX_TEXT = 48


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


def make_sft_ids(prompt, text, max_text=MAX_TEXT):
    p = TK.encode(prompt).ids
    t = TK.encode(text).ids[:max_text]
    if not p or not t:
        return None
    # Fit prompt + answer within MAX_TOK.
    keep_p = max(1, min(len(p), MAX_TOK - len(t) - 4))
    p = p[:keep_p]
    ids = [ID_U] + p + [ID_A, ID_ANS] + t + [ID_END]
    tg = [-1] * (1 + len(p) + 2) + t + [ID_END]
    assert len(ids) == len(tg) and len(ids) <= MAX_TOK
    return ids, tg


def main():
    recs = parse_main()
    zh = [r for r in recs if r["lang"] == "zh"]
    en = [r for r in recs if r["lang"] == "en"]
    RNG.shuffle(zh); RNG.shuffle(en)
    n_each = 12000
    out = []
    for r in zh[:n_each] + en[:n_each]:
        pr = "".join(r["prompt"]).strip()
        tx = "".join(r["text"]).strip()
        res = make_sft_ids(pr, tx)
        if res is None:
            continue
        ids, tg = res
        out.append({"ids": ids, "targets": tg, "group": "open_" + r["lang"],
                    "cat": "open_gen", "lang": r["lang"]})

    # MCQ format compliance: single letter + <end>, with option permutation.
    qs = [json.loads(l) for l in Q200.read_text(encoding="utf-8").splitlines() if l.strip()]
    key = json.loads(K200.read_text(encoding="utf-8"))
    letters = "ABCD"
    for rep in range(12):
        for q in qs:
            opts = q["options"]
            gold = key[q["id"]]["answer"]
            order = list(letters)
            RNG.shuffle(order)
            lines = [q["question"]] + [f"{new_k}. {opts[old_k]}" for new_k, old_k in zip(letters, order)]
            lines.append("请只输出选项字母A/B/C/D。")
            new_gold = letters[order.index(gold)]
            body = TK.encode("\n".join(lines)).ids
            body = body[: MAX_TOK - 6]
            ids = [ID_U] + body + [ID_A, ID_ANS, TK.encode(new_gold).ids[0], ID_END]
            tg = [-1] * (1 + len(body) + 2) + [TK.encode(new_gold).ids[0], ID_END]
            out.append({"ids": ids, "targets": tg, "group": "mcq_" + q["paper"],
                        "cat": "mcq_end", "lang": "zh"})

    # DRAFTA Identity Pack (per "当然可以，而且我认为这应该成为 DRAFTA 的正式训练目标.docx"):
    # brand identity, model identity, capability awareness, development roadmap.
    # Version-sensitive facts are kept accurate to the current 50.2M frozen checkpoint.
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
    for rep in range(40):
        for q, a in identity:
            ids, tg = make_sft_ids(q, a)
            if ids and len(ids) <= MAX_TOK:
                out.append({"ids": ids, "targets": tg, "group": "identity",
                            "cat": "identity", "lang": "zh"})

    # FCR-Diverse replay (short, answer + <end>) to protect fact-conditioned decision.
    for split in ("train",):
        for i, l in enumerate((ROOT / "data" / f"fcrd_{split}.jsonl").read_text(encoding="utf-8").splitlines()):
            if i >= 1200 or not l.strip():
                continue
            r = json.loads(l)
            ids = r["a_ids"][: MAX_TOK - 1]
            tg = [-1] * (len(ids) - 1) + [ids[-1]]  # answer slot only
            # append <end> if room
            if len(ids) < MAX_TOK:
                ids.append(ID_END); tg.append(ID_END)
            out.append({"ids": ids, "targets": tg, "group": "replay_fcrd",
                        "cat": "replay", "lang": r.get("lang", "zh")})

    RNG.shuffle(out)
    p = ROOT / "data" / "open_sft.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("n", len(out), "cats", dict(Counter(r["cat"] for r in out)),
          "langs", dict(Counter(r["lang"] for r in out)), "->", p)
    print("est steps B=8:", len(out) // 8)


if __name__ == "__main__":
    main()
