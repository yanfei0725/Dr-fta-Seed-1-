param(
    [string]$Target = "backends",
    [switch]$Clean
)
# Unified Windows native build script for SXPL-4D (ROCm 7.2 HIP + MSVC STL via clang++).
# No cmd /c, pure PowerShell + Enter-VsDevShell.
$ErrorActionPreference = "Stop"
$root = "K:\SXPL4D"
$outDir = Join-Path $root "build"
$rocm = "C:\rocm"
$clang = Join-Path $rocm "bin\clang++.exe"

if ($Clean -and (Test-Path $outDir)) {
    Remove-Item -LiteralPath $outDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vsPath = "C:\Program Files\Microsoft Visual Studio\18\Community"
    Import-Module "$vsPath\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vsPath -Arch amd64 -HostArch amd64 | Out-Null
}
$env:PATH = "$rocm\bin;$env:PATH"
$env:HIP_PATH = $rocm

$hdrTimes = @()
foreach ($d in @("include", "kernels", "backends", "tools")) {
    $hdrTimes += Get-ChildItem -Path (Join-Path $root $d) -Recurse -Include *.hpp,*.h -ErrorAction SilentlyContinue | ForEach-Object { $_.LastWriteTime }
}
$script:allHeadersNewest = ($hdrTimes | Sort-Object -Descending | Select-Object -First 1)

function Build-HipObj {
    param([string]$Src, [string]$Obj)
    $srcTime = (Get-Item -LiteralPath $Src).LastWriteTime
    if ((Test-Path $Obj) -and (Get-Item $Obj).LastWriteTime -gt $srcTime -and $script:allHeadersNewest -and (Get-Item $Obj).LastWriteTime -gt $script:allHeadersNewest) {
        return
    }
    Write-Host "[HIP] $Src"
    & $clang -x hip --offload-arch=gfx1100 -D_CMATH_=1 -D_COMPLEX_=1 -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 `
        -fms-extensions -DNOMINMAX "--rocm-device-lib-path=$rocm\amdgcn\bitcode" `
        -O3 -g -gcodeview -std=c++20 -Wall -Wno-unused-value -I"$root\include" -I"$root" -I"$root\backends" -I"$rocm\include" -c $Src -o $Obj
    if ($LASTEXITCODE -ne 0) { throw "HIP compile failed: $Src" }
}

function Build-HostObj {
    param([string]$Src, [string]$Obj, [string[]]$ExtraDefines = @())
    $srcTime = (Get-Item -LiteralPath $Src).LastWriteTime
    if ((Test-Path $Obj) -and (Get-Item $Obj).LastWriteTime -gt $srcTime -and $script:allHeadersNewest -and (Get-Item $Obj).LastWriteTime -gt $script:allHeadersNewest) {
        return
    }
    Write-Host "[CPP] $Src"
    & $clang -O3 -g -gcodeview -std=c++20 -fms-extensions -D__HIP_PLATFORM_AMD__=1 -DNOMINMAX -Wall -Wno-unused-value -Wno-unused-variable `
        -I"$root\include" -I"$root" -I"$root\backends" -I"$rocm\include" @ExtraDefines -c $Src -o $Obj
    if ($LASTEXITCODE -ne 0) { throw "CPP compile failed: $Src" }
}

function Link-Exe {
    param([string[]]$Objs, [string]$OutExe, [string[]]$Libs = @())
    $libArgs = @("$rocm\lib\amdhip64.lib", "$rocm\lib\rocblas.lib", "$rocm\lib\hipblaslt.lib")
    if ($Libs) { $libArgs += $Libs }
    Write-Host "[LINK] $OutExe"
    & $clang @Objs -o $OutExe -g "-Wl,/debug" -L"$rocm\lib" @libArgs
    if ($LASTEXITCODE -ne 0) { throw "Link failed: $OutExe" }
}

# Common backend + core objects
$hipObjs = @(
    "$outDir\basic_kernels.obj",
    "$outDir\rational_kernels.obj",
    "$outDir\folding_kernels.obj",
    "$outDir\graph_kernels.obj",
    "$outDir\tilelang_gen_kernels.obj"
)
$hostCoreSrcs = @(
    "$root\src\optim\blapo.cpp",
    "$root\src\core\memory.cpp",
    "$root\src\core\backend_factory.cpp",
    "$root\backends\hip\hip_backend.cpp",
    "$root\backends\cpu\cpu_backend.cpp",
    "$root\backends\cuda\cuda_stub.cpp"
)
$hostCoreNames = @("blapo", "memory", "backend_factory", "hip_backend", "cpu_backend", "cuda_stub")

function Build-BackendsCore {
    Build-HipObj "$root\kernels\reduction\basic_kernels.hip" $hipObjs[0]
    Build-HipObj "$root\kernels\rational\rational_kernels.hip" $hipObjs[1]
    Build-HipObj "$root\kernels\folding\folding_kernels.hip" $hipObjs[2]
    Build-HipObj "$root\kernels\propagation\graph_kernels.hip" $hipObjs[3]
    Build-HipObj "$root\kernels\tilelang_gen\tilelang_gen_kernels.hip" $hipObjs[4]
    for ($i = 0; $i -lt $hostCoreSrcs.Count; $i++) {
        Build-HostObj $hostCoreSrcs[$i] "$outDir\$($hostCoreNames[$i]).obj"
    }
}
$script:coreObjs = $hipObjs + ($hostCoreNames | ForEach-Object { "$outDir\$_.obj" })

Push-Location $root
try {
    switch ($Target) {
        "blapo_test" {
            Build-HostObj "$root\src\optim\blapo.cpp" "$outDir\blapo.obj"
            Build-HostObj "$root\tests\optim\test_blapo_parity.cpp" "$outDir\test_blapo_parity.obj"
            Link-Exe @("$outDir\blapo.obj", "$outDir\test_blapo_parity.obj") "$outDir\test_blapo_parity.exe"
            & "$outDir\test_blapo_parity.exe"
            if ($LASTEXITCODE -ne 0) { throw "test_blapo_parity failed with exit $LASTEXITCODE" }
        }
        "backends" {
            Build-BackendsCore
            Write-Host "[OK] All backend & kernel objects built."
        }
        "p0" {
            Build-BackendsCore
            Build-HostObj "$root\tests\numerics\test_p0_primitives.cpp" "$outDir\test_p0.obj"
            Link-Exe ($script:coreObjs + @("$outDir\test_p0.obj")) "$outDir\test_p0.exe"
        }
        "model_test" {
            Build-BackendsCore
            $extraSrcs = @("$root\src\language\tokenizer.cpp", "$root\src\propagation\sxpl4d_model.cpp", "$root\src\training\loss.cpp", "$root\src\training\baselines.cpp")
            $extraObjs = @()
            for ($i = 0; $i -lt $extraSrcs.Count; $i++) {
                if (Test-Path $extraSrcs[$i]) {
                    $nm = [System.IO.Path]::GetFileNameWithoutExtension($extraSrcs[$i])
                    Build-HostObj $extraSrcs[$i] "$outDir\$nm.obj"
                    $extraObjs += "$outDir\$nm.obj"
                }
            }
            Build-HostObj "$root\tests\model\test_model_gates.cpp" "$outDir\test_model_gates.obj"
            Link-Exe ($script:coreObjs + $extraObjs + @("$outDir\test_model_gates.obj")) "$outDir\test_model_gates.exe"
        }
        "train" {
            Build-BackendsCore
            $extraSrcs = @("$root\src\language\tokenizer.cpp", "$root\src\propagation\sxpl4d_model.cpp", "$root\src\training\loss.cpp", "$root\src\training\baselines.cpp")
            $extraObjs = @()
            for ($i = 0; $i -lt $extraSrcs.Count; $i++) {
                if (Test-Path $extraSrcs[$i]) {
                    $nm = [System.IO.Path]::GetFileNameWithoutExtension($extraSrcs[$i])
                    Build-HostObj $extraSrcs[$i] "$outDir\$nm.obj"
                    $extraObjs += "$outDir\$nm.obj"
                }
            }
            Build-HostObj "$root\tools\model_train\model_train.cpp" "$outDir\model_train.obj"
            Link-Exe ($script:coreObjs + $extraObjs + @("$outDir\model_train.obj")) "$outDir\sxpl_train.exe"
        }
        "eval" {
            Build-BackendsCore
            $extraSrcs = @("$root\src\language\tokenizer.cpp", "$root\src\propagation\sxpl4d_model.cpp", "$root\src\training\loss.cpp", "$root\src\training\baselines.cpp")
            $extraObjs = @()
            for ($i = 0; $i -lt $extraSrcs.Count; $i++) {
                if (Test-Path $extraSrcs[$i]) {
                    $nm = [System.IO.Path]::GetFileNameWithoutExtension($extraSrcs[$i])
                    Build-HostObj $extraSrcs[$i] "$outDir\$nm.obj"
                    $extraObjs += "$outDir\$nm.obj"
                }
            }
            Build-HostObj "$root\tools\model_eval\model_eval.cpp" "$outDir\model_eval.obj"
            Build-HostObj "$root\tools\model_infer\model_infer.cpp" "$outDir\model_infer.obj"
            Link-Exe ($script:coreObjs + $extraObjs + @("$outDir\model_eval.obj")) "$outDir\sxpl_eval.exe"
            Link-Exe ($script:coreObjs + $extraObjs + @("$outDir\model_infer.obj")) "$outDir\sxpl_infer.exe"
        }
        default { throw "Unknown target: $Target" }
    }
}
finally {
    Pop-Location
}
