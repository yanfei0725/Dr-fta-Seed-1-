param(
    [string]$CkptSxw = "K:/SXPL4D/runs/v03_train5B/ckpt/final.sxw",
    [string]$CkptBlapo = "K:/SXPL4D/runs/v03_train5B/ckpt/final.blapo",
    [int]$StartStep = 15260,
    [long]$TokensOffset = 500006912,
    [int]$MaxSteps = 16760,
    [string]$OutDir = "K:/SXPL4D/runs/v03_round5_b3",
    [int]$SegChunks = 2,
    [string]$ExtraEnv = ""
)
# v0.5 Round-5 B3 continuation: seg2 inner window + packed bank-only cross-chunk tape
# (SXPL_BANK_BPTT=1, SXPL_BANK_G2=0 -> G2 grads come from the 2-chunk inner window, G3 from the bank tape),
# G3 Fast/Slow on (a_decay_slow init -6), G1 fused curvature on, AST blocked SpMM default on.
$root = "K:/SXPL4D"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:PATH = "C:/rocm/bin;C:/Program Files/AMD/ROCm/7.2/bin;$env:PATH"
foreach ($k in @("SXPL_FAST_SLOW","SXPL_DELTA_GATE","SXPL_CURV_AST","SXPL_CURV_FUSE","SXPL_FFE_RPU","SXPL_FFE_DELTA","SXPL_FFE_BATCH_EV","SXPL_A_DECAY_SLOW_INIT","SXPL_AST_FP","SXPL_GEMM_SOL","SXPL_BANK_BPTT","SXPL_BANK_G2","SXPL_AST_BLOCKED")) {
    Remove-Item -Path "Env:$k" -ErrorAction SilentlyContinue
}
$env:SXPL_A_DECAY_SLOW_INIT = "-6"
$env:SXPL_FAST_SLOW = "1"
$env:SXPL_CURV_FUSE = "1"
$env:SXPL_BANK_BPTT = "1"
$env:SXPL_BANK_G2 = "0"
foreach ($kv in ($ExtraEnv -split ';')) {
    $t = $kv.Trim(); if (-not $t) { continue }
    $p = $t.Split('=', 2); Set-Item -Path "Env:$($p[0])" -Value $p[1]
}
$exe = Join-Path $root "build\sxpl_train.exe"
$argList = @(
    "mode=train",
    "out_dir=$OutDir",
    "ckpt_dir=$OutDir\ckpt",
    "log_jsonl=$OutDir\train_log.jsonl",
    "sched_tsv=$root\data\schedule_train.tsv",
    "val_tsv=$root\data\schedule_val.tsv",
    "init_sxw=$CkptSxw",
    "init_blapo_state=$CkptBlapo",
    "start_step=$StartStep",
    "tokens_offset=$TokensOffset",
    "B=64", "a=1", "seg_chunks=$SegChunks", "bucket_persist=1", "n_chunks=16",
    "stage_lw=joint", "lr=0.003", "lr_ast=0.01", "min_lr_ratio=0.2", "decay=cosine", "warmup_steps=10",
    "seed=20261214", "val_batches=20", "log_every=50",
    "max_steps=$MaxSteps", "val_every=2000", "ckpt_every=500",
    "allow_cons=1", "cons_rows=16", "ast_every=8",
    "run_tag=v03_round5_b3", "ref_tok_s=26000"
)
$p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $root `
    -RedirectStandardOutput "$OutDir\train.log" -RedirectStandardError "$OutDir\train.log.err" `
    -WindowStyle Hidden -PassThru
"started pid=$($p.Id) out=$OutDir seg_chunks=$SegChunks start_step=$StartStep max_steps=$MaxSteps init=$CkptSxw"
