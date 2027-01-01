$ErrorActionPreference = "Continue"
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + $env:PATH
$train = "K:\SXPL4D\build\sxpl_train.exe"
$statusFile = "K:\SXPL4D\runs\diag_queue_status.txt"

function Run-Job($name, $argList, $timeoutSec = 900) {
    $logPath = "K:\SXPL4D\runs\$name.console.log"
    $outDir = "K:\SXPL4D\runs\$name"
    Set-Content -Path $statusFile -Value ("RUNNING {0} started {1}" -f $name, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $train @argList *> $logPath
    $code = $LASTEXITCODE
    $sw.Stop()
    Add-Content -Path $statusFile -Value ("DONE {0} exit={1} sec={2:N1} end {3}" -f $name, $code, $sw.Elapsed.TotalSeconds, (Get-Date -Format 'HH:mm:ss')) -Encoding UTF8
}

# Q1: seg_chunks throughput check at B=64 and B=128 (15 steps each, no_val)
foreach ($seg in @(1, 4, 8, 16)) {
    Run-Job "qtp_sxpl_B64_seg$seg" @("train","model_kind=sxpl","B=64","a=1","n_chunks=16","seg_chunks=$seg","lr=0.01","stage_lw=warmup","max_steps=15","warmup_steps=1","no_val=1","log_every=5","ckpt_every=1000","out_dir=K:/SXPL4D/runs/qtp_sxpl_B64_seg$seg")
}
foreach ($seg in @(1, 4, 8)) {
    Run-Job "qtp_sxpl_B128_seg$seg" @("train","model_kind=sxpl","B=128","a=1","n_chunks=16","seg_chunks=$seg","lr=0.01","stage_lw=warmup","max_steps=12","warmup_steps=1","no_val=1","log_every=4","ckpt_every=1000","out_dir=K:/SXPL4D/runs/qtp_sxpl_B128_seg$seg")
}

# Q2: Baseline on single English general bucket 22 (reference)
Run-Job "S2_base_fixB22" @("train","model_kind=baseline","fix_bucket=22","B=64","a=1","n_chunks=16","seg_chunks=16","lr=0.01","stage_lw=warmup","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S2_base_fixB22")

# Q3: SXPL bucket_persist=20 warmup (pure LM group-block training)
Run-Job "S3_sxpl_persist20_warm" @("train","bucket_persist=20","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=warmup","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S3_sxpl_persist20_warm")

# Q4: SXPL bucket_persist=20 joint
Run-Job "S4_sxpl_persist20_joint" @("train","bucket_persist=20","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=joint","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S4_sxpl_persist20_joint")

# Q5: SXPL bucket_persist=45 warmup (longer group dwell)
Run-Job "S5_sxpl_persist45_warm" @("train","bucket_persist=45","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=warmup","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S5_sxpl_persist45_warm")

Add-Content -Path $statusFile -Value ("ALL_QUEUE_DONE " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8
