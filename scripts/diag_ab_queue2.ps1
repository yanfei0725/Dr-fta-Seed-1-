$ErrorActionPreference = "Continue"
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + $env:PATH
$train = "K:\SXPL4D\build\sxpl_train.exe"
$statusFile = "K:\SXPL4D\runs\diag_queue2_status.txt"
Set-Content -Path $statusFile -Value ("QUEUE2_START " + (Get-Date -Format 'HH:mm:ss')) -Encoding UTF8

function Run-Job($name, $argList) {
    $logPath = "K:\SXPL4D\runs\$name.console.log"
    Add-Content -Path $statusFile -Value ("RUNNING {0} started {1}" -f $name, (Get-Date -Format 'HH:mm:ss')) -Encoding UTF8
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $train @argList *> $logPath
    $code = $LASTEXITCODE
    $sw.Stop()
    Add-Content -Path $statusFile -Value ("DONE {0} exit={1} sec={2:N1} end {3}" -f $name, $code, $sw.Elapsed.TotalSeconds, (Get-Date -Format 'HH:mm:ss')) -Encoding UTF8
}

# Control A: SXPL default deficit round-robin (bucket_persist=1), joint, lr=0.01, scale=1.0
Run-Job "S6_sxpl_rr1_joint_lr001" @("train","bucket_persist=1","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=joint","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S6_sxpl_rr1_joint_lr001")

# Control B: SXPL default deficit round-robin, warmup (pure LM), lr=0.01, scale=1.0
Run-Job "S7_sxpl_rr1_warm_lr001" @("train","bucket_persist=1","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=warmup","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S7_sxpl_rr1_warm_lr001")

# Group-persistent A: persist=20, joint, lr=0.01
Run-Job "S3b_sxpl_persist20_joint" @("train","bucket_persist=20","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=joint","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S3b_sxpl_persist20_joint")

# Group-persistent B: persist=20, warmup, lr=0.01
Run-Job "S4b_sxpl_persist20_warm" @("train","bucket_persist=20","B=64","a=1","n_chunks=16","seg_chunks=1","lr=0.01","stage_lw=warmup","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/S4b_sxpl_persist20_warm")

# Baseline same budget reference (B=16 a=4 -> 32768 tok/step), default rotation, joint & lr=0.01
Run-Job "B6_base_rr1_joint_lr001" @("train","model_kind=baseline","B=16","a=4","n_chunks=16","seg_chunks=16","lr=0.01","stage_lw=joint","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/B6_base_rr1_joint_lr001")

# Baseline persist=20 (micro-batches), same budget
Run-Job "B3_base_persist20_joint_lr001" @("train","model_kind=baseline","bucket_persist=20","B=16","a=4","n_chunks=16","seg_chunks=16","lr=0.01","stage_lw=joint","max_steps=180","warmup_steps=10","min_lr_ratio=1.0","val_every=90","val_batches=20","log_every=15","ckpt_every=1000","out_dir=K:/SXPL4D/runs/B3_base_persist20_joint_lr001")

Add-Content -Path $statusFile -Value ("ALL_QUEUE2_DONE " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -Encoding UTF8
