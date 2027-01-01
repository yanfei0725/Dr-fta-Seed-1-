param(
    [int]$MaxSteps = 16760,
    [string]$OutDir = "K:\SXPL4D\runs\v03_round5",
    [int]$SegChunks = 4,
    [string]$ExtraEnv = ""
)
# v0.3 Round 5 continuation: seg_chunks=4 + G3 Fast/Slow + G1 fused curvature,
# a_decay_slow init -6 (SXPL_A_DECAY_SLOW_INIT), hot-start from v03_train5B final.sxw/.blapo.
# Gate results (P0 25/25, model_test exit 0, G2/G3 loss diff 4.6e-4) are in reports/V03_ROUND5.md.
$root = "K:\SXPL4D"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;$env:PATH"
foreach ($k in @("SXPL_FAST_SLOW","SXPL_DELTA_GATE","SXPL_CURV_AST","SXPL_CURV_FUSE","SXPL_FFE_RPU","SXPL_FFE_DELTA","SXPL_FFE_BATCH_EV","SXPL_A_DECAY_SLOW_INIT","SXPL_AST_FP","SXPL_GEMM_SOL")) {
    Remove-Item -Path "Env:$k" -ErrorAction SilentlyContinue
}
$env:SXPL_A_DECAY_SLOW_INIT = "-6"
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
    "init_sxw=$root\runs\v03_train5B\ckpt\final.sxw",
    "init_blapo_state=$root\runs\v03_train5B\ckpt\final.blapo",
    "start_step=15260",
    "tokens_offset=500006912",
    "B=64", "a=1", "seg_chunks=$SegChunks", "bucket_persist=1", "n_chunks=16",
    "stage_lw=joint", "lr=0.003", "lr_ast=0.01", "min_lr_ratio=0.2", "decay=cosine", "warmup_steps=10",
    "seed=20261214", "val_batches=20", "log_every=50",
    "max_steps=$MaxSteps", "val_every=2000", "ckpt_every=4000",
    "allow_cons=1", "cons_rows=16", "ast_every=8",
    "run_tag=v03_round5", "ref_tok_s=26000"
)
$p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $root `
    -RedirectStandardOutput "$OutDir\train.log" -RedirectStandardError "$OutDir\train.log.err" `
    -WindowStyle Hidden -PassThru
"started pid=$($p.Id) out=$OutDir seg_chunks=$SegChunks max_steps=$MaxSteps start_step=15260"
