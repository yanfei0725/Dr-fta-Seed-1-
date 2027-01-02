"""CARM-X C6 长程评测：1/2/4/8 chunk、事实替换 Flip、多实体绑定、多属性检索。
用法：python scripts/carm_c6_eval.py --ckpt <sxw> --tag <name> [--ugd 1] [--geom 1] [--twolevel 1] [--hgmx 1]
输出：reports/carm_c6_<tag>.json
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
EXE = ROOT / "build" / "r8_multichunk_eval.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="c6")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--ugd", type=int, default=0)
    ap.add_argument("--geom", type=int, default=0)
    ap.add_argument("--twolevel", type=int, default=0)
    ap.add_argument("--hgmx", type=int, default=0)
    ap.add_argument("--top-regions", type=int, default=2)
    args = ap.parse_args()

    env_lines = [
        "SXPL_HIP_DEVICE=1",
        "SXPL_CARM_READ_ROUTER=1",
        "SXPL_CARM_MEM=1",
        "SXPL_R8_DUAL_READOUT=1",
        "SXPL_R7_CAUSAL_ATTN=1",
        f"SXPL_UGD={args.ugd}",
        f"SXPL_UGD_GEOM_DIST={args.geom}",
        f"SXPL_UGD_TWOLEVEL={args.twolevel}",
        f"SXPL_UGD_TOP_REGIONS={args.top_regions}",
        f"SXPL_HGMX_STATE_DIFF={args.hgmx}",
    ]
    cmd = [
        str(EXE),
        f"ckpt={args.ckpt}",
        f"train={ROOT / 'data' / 'carm_c6_train.jsonl'}",
        f"holdout={ROOT / 'data' / 'carm_c6_holdout.jsonl'}",
        f"steps={args.steps}",
        "log_every=50",
    ]
    print("C6 CMD:", " ".join(env_lines), " ".join(cmd))
    env = dict(os.environ)
    for x in env_lines:
        k, v = x.split("=", 1)
        env[k] = v
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr
    print(out[-3000:])
    rec = {"tag": args.tag, "ckpt": args.ckpt, "steps": args.steps,
           "env": env_lines, "exit": p.returncode, "log_tail": out[-6000:]}
    dst = ROOT / "reports" / f"carm_c6_{args.tag}.json"
    dst.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", dst)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
