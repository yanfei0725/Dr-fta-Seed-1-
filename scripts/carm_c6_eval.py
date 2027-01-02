"""CARM-X C6 长程评测：1/2/4/8 chunk、事实替换 Flip、多实体绑定、多属性检索。
用法：python scripts/carm_c6_eval.py --ckpt <sxw> --tag <name>
输出：reports/carm_c6_<tag>.json
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
EXE = ROOT / "build" / "r8_multichunk_eval.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="c6")
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args()

    env_lines = [
        "SXPL_CARM_READ_ROUTER=1",
        "SXPL_CARM_MEM=1",
        "SXPL_R8_DUAL_READOUT=1",
        "SXPL_R7_CAUSAL_ATTN=1",
    ]
    cmd = [
        str(EXE),
        f"ckpt={args.ckpt}",
        f"train={ROOT / 'data' / 'r8_multichunk_train.jsonl'}",
        f"holdout={ROOT / 'data' / 'r8_multichunk_holdout.jsonl'}",
        f"steps={args.steps}",
        "log_every=50",
    ]
    print("C6 CMD:", " ".join(env_lines), " ".join(cmd))
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       env={**__import__("os").environ, **dict(x.split("=", 1) for x in env_lines)})
    out = p.stdout + "\n" + p.stderr
    print(out[-3000:])
    rec = {"tag": args.tag, "ckpt": args.ckpt, "steps": args.steps, "exit": p.returncode, "log_tail": out[-6000:]}
    dst = ROOT / "reports" / f"carm_c6_{args.tag}.json"
    dst.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", dst)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
