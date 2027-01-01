$ErrorActionPreference = "Continue"
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;" + $env:PATH
$status = "K:\SXPL4D\runs\lr_v2_status.txt"
New-Item -ItemType Directory -Force -Path "K:\SXPL4D\runs\lr_v2" | Out-Null
Add-Content -Path $status -Value ("SWEEP_V2_START " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -Encoding UTF8

function Run-Arm($name, $extraArgs) {
    $out = "K:\SXPL4D\runs\lr_v2\$name"
    Add-Content -Path $status -Value ("RUNNING $name started " + (Get-Date -Format "HH:mm:ss")) -Encoding UTF8
    $t0 = Get-Date
    $common = @("mode=train", "out_dir=$out", "run_tag=$name", "max_steps=300", "start_step=1",
                "warmup_steps=20", "val_every=100", "val_batches=20", "ckpt_every=1000", "log_every=25",
                "stage_lw=warmup", "allow_cons=0", "seed=20261214", "n_chunks=16")
    $all = $common + $extraArgs
    & "K:\SXPL4D\build\sxpl_train.exe" @all *> "K:\SXPL4D\runs\lr_v2\$name.console.log"
    $rc = $LASTEXITCODE
    $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    Add-Content -Path $status -Value ("DONE $name exit=$rc sec=$sec end " + (Get-Date -Format "HH:mm:ss")) -Encoding UTF8
}

# ---- Baseline arms: B=16 a=4 seg=16 bucket_persist=4 (grad averaging fix active since a=4 lw_scale=0.25) ----
Run-Arm "B_lr002_cos" @("model_kind=baseline", "B=16", "a=4", "seg_chunks=16", "bucket_persist=4", "lr=0.002", "decay=cosine", "min_lr_ratio=0.1")
Run-Arm "B_lr004_cos" @("model_kind=baseline", "B=16", "a=4", "seg_chunks=16", "bucket_persist=4", "lr=0.004", "decay=cosine", "min_lr_ratio=0.1")
Run-Arm "B_lr001_const" @("model_kind=baseline", "B=16", "a=4", "seg_chunks=16", "bucket_persist=4", "lr=0.001", "decay=cosine", "min_lr_ratio=1.0")
Run-Arm "B_lr008_cos005" @("model_kind=baseline", "B=16", "a=4", "seg_chunks=16", "bucket_persist=4", "lr=0.008", "decay=cosine", "min_lr_ratio=0.05")

# ---- SXPL arms: B=64 a=1 seg=1 bucket_persist=1 (same 64-row sequences per step as Baseline B=16 a=4 bp=4) ----
Run-Arm "S_lr003_cos" @("model_kind=sxpl", "B=64", "a=1", "seg_chunks=1", "bucket_persist=1", "lr=0.003", "decay=cosine", "min_lr_ratio=0.1")
Run-Arm "S_lr006_cos005" @("model_kind=sxpl", "B=64", "a=1", "seg_chunks=1", "bucket_persist=1", "lr=0.006", "decay=cosine", "min_lr_ratio=0.05")
Run-Arm "S_lr015_cos" @("model_kind=sxpl", "B=64", "a=1", "seg_chunks=1", "bucket_persist=1", "lr=0.015", "decay=cosine", "min_lr_ratio=0.1")

Add-Content -Path $status -Value ("ALL_SWEEP_V2_DONE " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")) -Encoding UTF8
