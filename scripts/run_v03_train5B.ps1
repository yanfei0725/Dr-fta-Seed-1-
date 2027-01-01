param(
    [string]$CkptSxw = "K:\SXPL4D\runs\v03_train1B_run2\ckpt\ckpt_step4000.sxw",
    [string]$CkptBlapo = "K:\SXPL4D\runs\v03_train1B_run2\ckpt\ckpt_step4000.blapo",
    [int]$StartStep = 4001,
    [long]$TokensOffset = 131072000,
    [int]$MaxSteps = 15259,
    [string]$OutDir = "K:\SXPL4D\runs\v03_train5B",
    [string]$ExtraEnv = ""
)
# v0.3 run3: resume 1B-run2 weights at step 4000 and continue the schedule to a 5.0B-token horizon.
# Includes: G2 Delta gate (warm-started, on), G1 curvature-aware AST (w_curv=0 warm start, on),
#           hipBLASLt GEMM backend (auto), val via eval_loss, rational_bwd parallel fix.
$root = "K:\SXPL4D"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;$env:PATH"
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
    "B=64", "a=1", "seg_chunks=1", "bucket_persist=1", "n_chunks=16",
    "stage_lw=joint", "lr=0.003", "lr_ast=0.01", "min_lr_ratio=0.2", "decay=cosine", "warmup_steps=10",
    "seed=20261214", "val_batches=20", "log_every=50",
    "max_steps=$MaxSteps", "val_every=2000", "ckpt_every=4000",
    "allow_cons=1", "cons_rows=16", "ast_every=8",
    "run_tag=v03_train5B", "ref_tok_s=26000"
)
$p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $root `
    -RedirectStandardOutput "$OutDir\train.log" -RedirectStandardError "$OutDir\train.log.err" `
    -WindowStyle Hidden -PassThru
"started pid=$($p.Id) out=$OutDir max_steps=$MaxSteps start_step=$StartStep"

