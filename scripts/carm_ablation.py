"""CARM-X C6 单变量消融：原版 / A 独立Read Router / B Episodic Memory / C 两者 / D C+关系检索。

严格使用同一权重、同一硬件、同一 C6 数据，逐档记录 flip、okA/okB、both_prior。
用法：python scripts/carm_ablation.py --ckpt <sxw>
输出：reports/carm_ablation_<tag>.json
"""
import argparse, json, os, subprocess
from pathlib import Path

ROOT = Path(r"K:\SXPL4D")
EXE = ROOT / "build" / "r8_multichunk_eval.exe"

ARM = {
    "orig":    {"SXPL_CARM_READ_ROUTER": "0", "SXPL_CARM_MEM": "0"},
    "A_router":{"SXPL_CARM_READ_ROUTER": "1", "SXPL_CARM_MEM": "0"},
    "B_mem":   {"SXPL_CARM_READ_ROUTER": "0", "SXPL_CARM_MEM": "1"},
    "C_both":  {"SXPL_CARM_READ_ROUTER": "1", "SXPL_CARM_MEM": "1"},
    "D_rel":   {"SXPL_CARM_READ_ROUTER": "1", "SXPL_CARM_MEM": "1",
                "SXPL_UGD": "1", "SXPL_UGD_GEOM_DIST": "1", "SXPL_CARM_SURPRISE": "1"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="c6")
    ap.add_argument("--data", default=str(ROOT / "data" / "carm_c6_holdout.jsonl"))
    args = ap.parse_args()
    results = {}
    for name, env in ARM.items():
        e = os.environ.copy()
        e.update({"SXPL_HIP_DEVICE": "1", "SXPL_R8_DUAL_READOUT": "1",
                  "SXPL_R7_CAUSAL_ATTN": "1", "PATH": r"C:\rocm\bin;" + e.get("PATH", "")})
        e.update(env)
        cmd = [str(EXE), f"ckpt={args.ckpt}", f"train={args.data}", f"holdout={args.data}", "steps=0"]
        p = subprocess.run(cmd, env=e, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if "[r8] step0" in l), "")
        results[name] = {"rc": p.returncode, "line": line.strip(), "env": env}
        print(f"[{name}] rc={p.returncode} {line.strip()}")
    out = ROOT / "reports" / f"carm_ablation_{args.tag}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
