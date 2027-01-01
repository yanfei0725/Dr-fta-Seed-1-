# v0.3 micro-benchmarks: hipBLASLt vs rocBLAS, curvature-AST cost, gradient-accumulation (a) throughput.
# Run with the GPU idle (no concurrent training). Each probe trains 35 micro-steps from the same weights.
$ErrorActionPreference = "Stop"
$root = "K:\SXPL4D"
$env:PATH = "C:\rocm\bin;C:\Program Files\AMD\ROCm\7.2\bin;$env:PATH"
$exe = Join-Path $root "build\sxpl_train.exe"
$init = "K:\SXPL4D\runs\v03_train1B_run2\ckpt\ckpt_step4000.sxw"
if (-not (Test-Path $init)) { $init = "K:\SXPL4D\runs\v02\v02_candidate\ckpt\final.sxw" }
$configs = @(
    @{ name = "rocblas_a1";    gemm = "rocblas"; curv = "1"; acc = 1; steps = 35 },
    @{ name = "lt_a1";         gemm = "auto";    curv = "1"; acc = 1; steps = 35 },
    @{ name = "lt_a1_nocurv";  gemm = "auto";    curv = "0"; acc = 1; steps = 35 },
    @{ name = "lt_a2";         gemm = "auto";    curv = "1"; acc = 2; steps = 18 }
)
foreach ($c in $configs) {
    $od = Join-Path $root ("scratch_lt\probe_" + $c.name)
    if (Test-Path $od) { Remove-Item -LiteralPath $od -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $od | Out-Null
    $env:SXPL_GEMM = $c.gemm
    $env:SXPL_CURV_AST = $c.curv
    $args = @(
        "mode=train", "out_dir=$od", "ckpt_dir=$od\ckpt", "log_jsonl=$od\train_log.jsonl",
        "sched_tsv=$root\data\schedule_train.tsv", "init_sxw=$init",
        "B=64", "a=$($c.acc)", "seg_chunks=1", "n_chunks=16", "bucket_persist=1",
        "stage_lw=joint", "lr=0.003", "lr_ast=0.01", "seed=20261214",
        "no_val=1", "ckpt_every=0", "log_every=5", "max_steps=$($c.steps)", "run_tag=probe_$($c.name)"
    )
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $exe @args *> "$od\probe.log"
    $sw.Stop()
    "=== $($c.name) (gemm=$($c.gemm) curv=$($c.curv) a=$($c.acc)) wall=$([math]::Round($sw.Elapsed.TotalSeconds,1))s exit=$LASTEXITCODE"
    python -c "
import json,sys
rows=[json.loads(l) for l in open(r'$od\train_log.jsonl',encoding='utf-8',errors='replace') if l.strip()]
tail=rows[-5:]
m=lambda k: sum(r[k] for r in tail)/len(tail)
print('  steps',rows[-1]['step'],'| step_ms %.1f fwd %.1f bwd %.1f blapo %.2f | pure_tok/s %.0f wall_tok/s %.0f' % (m('step_ms'),m('fwd_ms'),m('bwd_ms'),m('blapo_ms'),m('pure_tokens_per_s'),m('wall_tokens_per_s')))
"
}
$env:SXPL_GEMM = $null; $env:SXPL_CURV_AST = $null
