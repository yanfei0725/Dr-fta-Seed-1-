import json, os

runs = [
    "S6_sxpl_rr1_joint_lr001",
    "S7_sxpl_rr1_warm_lr001",
    "S3b_sxpl_persist20_joint",
    "S4b_sxpl_persist20_warm",
    "B6_base_rr1_joint_lr001",
    "B3_base_persist20_joint_lr001",
]
for r in runs:
    d = os.path.join(r"K:\SXPL4D\runs", r)
    tlp = os.path.join(d, "train_log.jsonl")
    vlp = os.path.join(d, "val_log.jsonl")
    tl = [json.loads(l) for l in open(tlp, encoding="utf-8") if l.strip()] if os.path.exists(tlp) else []
    vl = [json.loads(l) for l in open(vlp, encoding="utf-8") if l.strip()] if os.path.exists(vlp) else []
    uniq_tl = {x["step"]: x for x in tl}
    tl = [uniq_tl[k] for k in sorted(uniq_tl)]
    print(f"=== {r} ({len(tl)} unique steps) ===")
    for x in tl[:3] + tl[-3:]:
        print(f"  step {x['step']:3d} loss_lm_win={x.get('loss_lm_win',0):.4f} ast={x.get('loss_ast',0):.4f} cons={x.get('loss_cons',0):.4f} "
              f"top1={x.get('top1_lm',0):.4f} wall={x.get('wall_tokens_per_s',0):.0f} bwd={x.get('bwd_ms',0):.0f} fwd={x.get('fwd_ms',0):.0f} vram={x.get('vram_used_gb',0):.2f} bms={x.get('blapo_ms',0):.2f}")
    seen = set()
    for x in vl:
        if x["step"] in seen:
            continue
        seen.add(x["step"])
        print(f"  VAL step {x['step']:3d} val_ce={x['val_lm_ce']:.4f} ppl={x['val_ppl']:.0f} top1={x['val_top1']:.4f} ast_top1={x.get('struct_val_ast_top1',0):.4f}")
