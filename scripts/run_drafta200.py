"""DRAFTA-200 通用能力测试：按 DRAFTA-200-SPEC.md 生成输入、调用 sxpl_infer.exe、按 ANSWER-KEY 评分。"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
Q_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")


def build_prompt(q):
    opts = q["options"]
    lines = [q["question"]]
    for k in ("A", "B", "C", "D"):
        lines.append(f"{k}. {opts[k]}")
    lines.append("请只输出选项字母A/B/C/D。")
    # 与项目现有 OOD 评测一致的回答标记：<u>...<a><ans>
    return "<u>" + "\n".join(lines) + "<a><ans>"


def extract_letter(raw):
    """首个独立选项字母；合规 = 单字母或同一字母重复（模型未在首字符后发 <end>）。"""
    s = (raw or "").strip()
    # 语义等价的三种合规输出：单字母、同一字母重复、字母后紧跟 <end>
    s = re.sub(r"<end>\s*$", "", s).strip()
    if s in ("A", "B", "C", "D"):
        return s, True
    if s and len(set(s)) == 1 and s[0] in ("A", "B", "C", "D"):
        return s[0], True
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", s)
    return (m.group(0) if m else ""), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="A", choices=["A", "B"])
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "v03_round5_b3_dlg25" / "ckpt" / "latest.sxw"))
    ap.add_argument("--tag", default="drafta200_A_latest")
    ap.add_argument("--max_new", type=int, default=12)
    ap.add_argument("--stop_tok", type=int, default=14)
    ap.add_argument("--skip_infer", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "scratch_lt" / "drafta200"
    out_dir.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(l) for l in Q_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if q["paper"] == args.paper]
    key = json.loads(K_PATH.read_text(encoding="utf-8"))
    assert len(qs) == 100, f"expected 100 questions in paper {args.paper}, got {len(qs)}"

    in_path = out_dir / f"input_{args.paper}.jsonl"
    out_path = out_dir / f"pred_{args.tag}.jsonl"
    score_path = out_dir / f"score_{args.tag}.json"

    with in_path.open("w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps({
                "id": q["id"],
                "prompt": build_prompt(q),
                "max_new": args.max_new,
                "temp": 0.0,
                "top_k": 1,
            }, ensure_ascii=False) + "\n")

    if not args.skip_infer:
        env = os.environ.copy()
        env.setdefault("SXPL_HIP_DEVICE", "1")
        env["PATH"] = r"C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")
        cmd = [
            str(ROOT / "build" / "sxpl_infer.exe"),
            "model_kind=sxpl", "mode=batch_jsonl", f"ckpt={args.ckpt}",
            f"input_jsonl={in_path}", f"out_jsonl={out_path}",
            f"max_new={args.max_new}", "temp=0", "top_k=1", f"stop_tok={args.stop_tok}",
            "seed=20261214",
        ]
        print("CMD:", " ".join(cmd), flush=True)
        log_path = out_dir / f"infer_{args.tag}.log"
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as lf:
            lf.write("CMD: " + " ".join(cmd) + "\n")
            lf.flush()
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f"infer rc={rc} wall={time.time()-t0:.1f}s log={log_path}", flush=True)
        if rc != 0:
            print(log_path.read_text(encoding="utf-8", errors="ignore")[-3000:])
            sys.exit(rc)

    preds = {}
    for l in out_path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            preds[r["id"]] = r

    by_cat = OrderedDict()
    records = []
    correct = 0
    compliant = 0
    invalid = 0
    for q in qs:
        p = preds.get(q["id"], {})
        raw = p.get("pred_raw", "")
        letter, ok = extract_letter(raw)
        gt = key[q["id"]]["answer"]
        hit = (letter == gt)
        correct += int(hit)
        compliant += int(ok)
        invalid += int(not letter)
        cat = q["category"]
        c = by_cat.setdefault(cat, {"correct": 0, "total": 0})
        c["total"] += 1
        c["correct"] += int(hit)
        records.append({
            "id": q["id"], "category": cat, "gold": gt, "pred": letter,
            "correct": hit, "format_ok": ok, "pred_raw": raw,
        })

    summary = {
        "tag": args.tag,
        "paper": args.paper,
        "ckpt": args.ckpt,
        "prompt_template": "<u>{question}\\nA. {A}\\nB. {B}\\nC. {C}\\nD. {D}\\n请只输出选项字母A/B/C/D。<a><ans>",
        "decode": {"temp": 0, "top_k": 1, "max_new": args.max_new, "stop_tok": args.stop_tok},
        "total_correct": correct,
        "total_questions": len(qs),
        "accuracy_pct": round(100.0 * correct / len(qs), 2),
        "format_compliance_pct": round(100.0 * compliant / len(qs), 2),
        "invalid_outputs": invalid,
        "by_category": {k: {**v, "pct": round(100.0 * v["correct"] / v["total"], 2)} for k, v in by_cat.items()},
        "records": records,
    }
    score_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    print("score_path=", score_path)


if __name__ == "__main__":
    main()
