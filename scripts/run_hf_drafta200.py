"""DRAFTA-200 baseline for HuggingFace causal LMs (gpt2, SmolLM2-135M-Instruct).

Two prompt modes:
  raw    : identical prompt template to scripts/run_drafta200.py (strict apples-to-apples)
  chat   : apply chat template for instruct models (fair capability estimate)
Both use greedy decoding, max_new=12, and the same extract_letter scoring.
"""
import argparse
import json
import re
import time
from collections import OrderedDict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(r"K:\SXPL4D")
Q_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")


def build_prompt(q, chat=False, tok=None):
    opts = q["options"]
    lines = [q["question"]]
    for k in ("A", "B", "C", "D"):
        lines.append(f"{k}. {opts[k]}")
    lines.append("请只输出选项字母A/B/C/D。")
    body = "\n".join(lines)
    if not chat:
        return "<u>" + body + "<a><ans>"
    msgs = [{"role": "user", "content": body}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return "<u>" + body + "<a><ans>"


def extract_letter(raw):
    s = (raw or "").strip()
    if s in ("A", "B", "C", "D"):
        return s, True
    if s and len(set(s)) == 1 and s[0] in ("A", "B", "C", "D"):
        return s[0], True
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", s)
    return (m.group(0) if m else ""), False


def extract_letter_text(raw):
    """Instruct-model response: prefer explicit answer markers, else first standalone A/B/C/D."""
    s = (raw or "").strip()
    m = re.search(r"(?:答案|选|选择|正确选项|正确答案)[:：是]?\s*([ABCD])", s)
    if m:
        return m.group(1), True
    letter, ok = extract_letter(s)
    if letter:
        return letter, True
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", s)
    return (m.group(0) if m else ""), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["raw", "chat"], default="raw")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--letter-from-text", action="store_true",
                    help="Extract answer letter from natural-language response (for instruct models)")
    ap.add_argument("--tie-embeddings", action="store_true",
                    help="Force lm_head tied to embed_tokens (Pisces config omits tie_word_embeddings)")
    args = ap.parse_args()
    qs = [json.loads(l) for l in Q_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    key = json.loads(K_PATH.read_text(encoding="utf-8"))

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if args.tie_embeddings:
        cfg.tie_word_embeddings = True
    m = AutoModelForCausalLM.from_pretrained(args.model, config=cfg, trust_remote_code=True)
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"loaded {args.model} params={n_params} in {time.time()-t0:.1f}s", flush=True)

    tag = args.model.replace("/", "_") + "_" + args.mode
    out_dir = ROOT / "scratch_lt" / "drafta200"
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"score_{tag}.json"
    pred_path = out_dir / f"pred_{tag}.jsonl"

    records = []
    by_cat = OrderedDict()
    correct = compliant = 0
    t_run = time.time()
    with torch.no_grad():
        for i, q in enumerate(qs):
            prompt = build_prompt(q, chat=(args.mode == "chat"), tok=tok)
            ids = tok(prompt, return_tensors="pt").input_ids
            gen = m.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)[0, ids.shape[1]:]
            raw = tok.decode(gen, skip_special_tokens=True)
            letter, ok = (extract_letter(raw) if not args.letter_from_text else extract_letter_text(raw))
            gt = key[q["id"]]["answer"]
            hit = (letter == gt)
            correct += int(hit); compliant += int(ok)
            c = by_cat.setdefault(q["category"], {"correct": 0, "total": 0})
            c["total"] += 1; c["correct"] += int(hit)
            records.append({"id": q["id"], "paper": q["paper"], "category": q["category"],
                            "gold": gt, "pred": letter, "correct": hit, "format_ok": ok,
                            "pred_raw": raw})
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(qs)} elapsed={time.time()-t_run:.1f}s", flush=True)
    wall = time.time() - t_run
    summary = {
        "tag": tag, "model": args.model, "mode": args.mode, "params": n_params,
        "wall_s": round(wall, 1), "total_correct": correct, "total_questions": len(qs),
        "accuracy_pct": round(100.0 * correct / len(qs), 2),
        "format_compliance_pct": round(100.0 * compliant / len(qs), 2),
        "by_paper": {p: {"correct": sum(r["correct"] for r in records if r["paper"] == p),
                         "total": sum(1 for r in records if r["paper"] == p)} for p in ("A", "B")},
        "by_category": {k: {**v, "pct": round(100.0 * v["correct"] / v["total"], 2)} for k, v in by_cat.items()},
        "records": records,
    }
    score_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with pred_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    print("score_path=", score_path)


if __name__ == "__main__":
    main()
