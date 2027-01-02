#!/usr/bin/env python3
"""R5-CSMPS: option-order permutation / answer-position robustness probe on DRAFTA-200 A paper."""
import argparse, json, os, re, subprocess
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
Q_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-QUESTIONS.jsonl")
K_PATH = Path(r"C:\Users\Administrator\Documents\xwechat_files\wxid_0wnjxv8kvrj722_438b\msg\file\2027-01\DRAFTA-200-ANSWER-KEY.json")


def build_prompt(q):
    opts = q["options"]
    lines = [q["question"]] + [f"{k}. {opts[k]}" for k in ("A", "B", "C", "D")] + ["请只输出选项字母A/B/C/D。"]
    return "<u>" + "\n".join(lines) + "<a><ans>"


def extract_letter(raw):
    s = (raw or "").strip()
    if s in ("A", "B", "C", "D"): return s, True
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", s)
    return (m.group(0) if m else ""), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="r5_rewrite")
    args = ap.parse_args()
    qs = [json.loads(l) for l in Q_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q for q in qs if q["paper"] == "A"][:40]
    key = json.loads(K_PATH.read_text(encoding="utf-8"))
    perm = {"A": "C", "B": "D", "C": "A", "D": "B"}
    out_dir = ROOT / "scratch_lt" / "drafta200"
    out_dir.mkdir(parents=True, exist_ok=True)
    in_path = out_dir / f"input_{args.tag}.jsonl"
    out_path = out_dir / f"pred_{args.tag}.jsonl"
    with in_path.open("w", encoding="utf-8") as f:
        for q in qs:
            q2 = dict(q)
            q2["options"] = {perm[k]: q["options"][k] for k in ("A", "B", "C", "D")}
            f.write(json.dumps({"id": q["id"] + "_perm", "prompt": build_prompt(q2),
                                "max_new": 12, "temp": 0.0, "top_k": 1}, ensure_ascii=False) + "\n")
    env = os.environ.copy()
    env["PATH"] = r"C:\Program Files\AMD\ROCm\7.2\bin;" + env.get("PATH", "")
    cmd = [str(ROOT / "build" / "sxpl_infer.exe"), "model_kind=sxpl", "mode=batch_jsonl",
           f"ckpt={args.ckpt}", f"input_jsonl={in_path}", f"out_jsonl={out_path}",
           "max_new=12", "temp=0", "top_k=1", "stop_tok=14", "seed=20261214"]
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    if rc != 0: raise RuntimeError(f"infer rc={rc}")
    preds = {r["id"]: r for r in (json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip())}
    from collections import Counter
    letters = Counter()
    correct = compliant = 0
    for q in qs:
        p = preds.get(q["id"] + "_perm", {})
        letter, ok = extract_letter(p.get("pred_raw", ""))
        letters[letter or "<empty>"] += 1
        compliant += ok
        correct += (letter == perm[key[q["id"]]["answer"]])
    res = {"ckpt": args.ckpt, "n": len(qs), "correct_permuted": correct,
           "compliant": compliant, "letter_dist": dict(letters)}
    (ROOT / "scratch_lt" / f"{args.tag}_score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
