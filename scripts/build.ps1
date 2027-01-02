param(
    [string]$Target = "backends",
    [switch]$Clean,
    [switch]$Force,
    [string]$Arch = "",
    [string]$RocmPath = "",
    [string]$BlapoDll = ""
)
# Unified Windows native build script for SXPL-4D (ROCm 7.2 HIP + MSVC STL via clang++).
# N14: no hardcoded ROCm / VS / SDK / arch / DLL paths; per-object BuildHash fingerprint.
# Configurable via env: SXPL_ROOT, ROCM_PATH, SXPL_GFX_ARCH, SXPL_BLAPO_DLL, SXPL_VS_PATH, SXPL_WIN_SDK, SXPL_WIN_SDK_VER
$ErrorActionPreference = "Stop"

function Resolve-FirstExisting {
    param([string[]]$Candidates)
    foreach ($c in $Candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    return ""
}

$root = if ($env:SXPL_ROOT) { $env:SXPL_ROOT } else { Split-Path -Parent $PSScriptRoot }
$rocm = if ($RocmPath) { $RocmPath } elseif ($env:ROCM_PATH) { $env:ROCM_PATH } else {
    Resolve-FirstExisting @("C:\rocm", "C:\Program Files\AMD\ROCm\7.2", "C:\Program Files\AMD\ROCm\7.1", "C:\Program Files\AMD\ROCm\7.0")
}
if (-not $rocm) { throw "ROCm not found. Set ROCM_PATH or pass -RocmPath." }
# TheRock tarball layout (HIP SDK 7.14+): compiler under lib\llvm\bin, bitcode under lib\llvm\amdgcn\bitcode.
$clang = Join-Path $rocm "bin\clang++.exe"
$bitcodeDir = Join-Path $rocm "amdgcn\bitcode"
$hipInclude = Join-Path $rocm "include"
$hipLib = Join-Path $rocm "lib"
if (-not (Test-Path -LiteralPath $clang)) {
    $clang = Join-Path $rocm "lib\llvm\bin\clang++.exe"
    $bitcodeDir = Join-Path $rocm "lib\llvm\amdgcn\bitcode"
    $hipInclude = Join-Path $rocm "lib\llvm\lib\clang\23\include"
    $hipLib = Join-Path $rocm "bin"
}
if (-not (Test-Path -LiteralPath $clang)) { throw "clang++ not found at $clang" }
$outDir = if ($env:SXPL_BUILD_DIR) { $env:SXPL_BUILD_DIR } else { Join-Path $root "build" }
$hashDir = Join-Path $outDir ".hash"
$arch = if ($Arch) { $Arch } elseif ($env:SXPL_GFX_ARCH) { $env:SXPL_GFX_ARCH } else { "gfx1100" }
$blapoDll = if ($BlapoDll) { $BlapoDll } elseif ($env:SXPL_BLAPO_DLL) { $env:SXPL_BLAPO_DLL } else {
    Join-Path $root "third_party\snor_local\blapo_ffi.dll"
}
$blapoHash = ""
if (Test-Path -LiteralPath $blapoDll) {
    $blapoHash = (Get-FileHash -LiteralPath $blapoDll -Algorithm SHA256).Hash
}

# Resolve MSVC + Windows SDK without Enter-VsDevShell (no registry / interactive shell dependency).
$vsPath = if ($env:SXPL_VS_PATH) { $env:SXPL_VS_PATH } else {
    Resolve-FirstExisting @(
        "C:\Program Files\Microsoft Visual Studio\18\Community",
        "C:\Program Files\Microsoft Visual Studio\17\Community",
        "C:\Program Files\Microsoft Visual Studio\2022\Community"
    )
}
if (-not $vsPath) { throw "Visual Studio not found. Set SXPL_VS_PATH." }
$vcDir = if ($env:VCToolsInstallDir) { $env:VCToolsInstallDir.TrimEnd('\') } else {
    $cand = Get-ChildItem -Path (Join-Path $vsPath "VC\Tools\MSVC") -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if ($cand) { $cand.FullName } else { "" }
}
if (-not $vcDir) { throw "MSVC tools not found under $vsPath\VC\Tools\MSVC" }
$sdkRoot = if ($env:SXPL_WIN_SDK) { $env:SXPL_WIN_SDK } else { Resolve-FirstExisting @("C:\Program Files (x86)\Windows Kits\10", "C:\Program Files\Windows Kits\10") }
if (-not $sdkRoot) { throw "Windows SDK not found. Set SXPL_WIN_SDK." }
$sdkVer = if ($env:SXPL_WIN_SDK_VER) { $env:SXPL_WIN_SDK_VER } else {
    $cand = Get-ChildItem -Path (Join-Path $sdkRoot "Include") -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if ($cand) { $cand.Name } else { "" }
}
if (-not $sdkVer -or -not (Test-Path (Join-Path $sdkRoot "Include\$sdkVer\ucrt"))) { throw "Windows SDK headers not found under $sdkRoot" }

$env:PATH = "$rocm\bin;$vcDir\bin\Hostx64\x64;$env:PATH"
$env:INCLUDE = "$vcDir\include;$sdkRoot\Include\$sdkVer\ucrt;$sdkRoot\Include\$sdkVer\um;$sdkRoot\Include\$sdkVer\shared"
$env:LIB = "$vcDir\lib\x64;$sdkRoot\Lib\$sdkVer\ucrt\x64;$sdkRoot\Lib\$sdkVer\um\x64"
$env:HIP_PATH = $rocm

if ($Clean -and (Test-Path $outDir)) { Remove-Item -LiteralPath $outDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
New-Item -ItemType Directory -Force -Path $hashDir | Out-Null

# BuildHash = SHA256(source bytes, all header bytes, compiler path, arch, flags, ROCm version, DLL hash)
$hipFlags = @("-x", "hip", "--offload-arch=$arch", "-D_CMATH_=1", "-D_COMPLEX_=1", "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1",
    "-D_CRT_SECURE_NO_WARNINGS", "-fms-extensions", "-DNOMINMAX", "--rocm-device-lib-path=$bitcodeDir", "-O3", "-g", "-gcodeview", "-std=c++20",
    "-Wall", "-Wno-unused-value", "-I$root\include", "-I$root", "-I$root\backends", "-I$rocm\include", "-I$hipInclude")
$hostFlags = @("-O3", "-g", "-gcodeview", "-std=c++20", "-fms-extensions", "-D__HIP_PLATFORM_AMD__=1", "-DNOMINMAX",
    "-D_CRT_SECURE_NO_WARNINGS", "-Wall", "-Wno-unused-value", "-Wno-unused-variable", "-I$root\include", "-I$root", "-I$root\backends", "-I$rocm\include", "-I$hipInclude")
$linkLibDir = Join-Path $rocm "lib"
$hipblasltLib = if (Test-Path -LiteralPath "$linkLibDir\hipblaslt.lib") { "$linkLibDir\hipblaslt.lib" } else {
    Resolve-FirstExisting @("C:\rocm\lib\hipblaslt.lib", "C:\Program Files\AMD\ROCm\7.2\lib\hipblaslt.lib")
}
if (-not $hipblasltLib) { throw "hipblaslt.lib not found (required by SXPL)" }
$linkFlags = @("-g", "-Wl,/debug", "-L$linkLibDir", "-L$rocm\bin", "-L$hipLib", "$linkLibDir\amdhip64.lib", "$linkLibDir\rocblas.lib", $hipblasltLib)
$rocmVerFile = Join-Path $rocm ".version"
$rocmVer = if (Test-Path $rocmVerFile) { (Get-Content -LiteralPath $rocmVerFile -Raw).Trim() } else { $rocm }
$sha = [System.Security.Cryptography.SHA256]::Create()
function Hash-Text([string]$s) {
    $b = [System.Text.Encoding]::UTF8.GetBytes($s)
    return [BitConverter]::ToString($sha.ComputeHash($b)).Replace("-", "").ToLowerInvariant()
}
function Hash-File([string]$p) {
    return (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
}
$headerList = @()
foreach ($d in @("include", "kernels", "backends", "tools")) {
    $headerList += Get-ChildItem -Path (Join-Path $root $d) -Recurse -Include *.hpp,*.h -ErrorAction SilentlyContinue | Sort-Object FullName
}
$headerAccum = ""
foreach ($h in $headerList) { $headerAccum += $h.FullName + ":" + (Hash-File $h.FullName) + "`n" }
$headerDigest = Hash-Text $headerAccum
$envDigest = Hash-Text ("compiler=$clang|clangver=$(& $clang --version 2>&1 | Select-Object -First 1)|arch=$arch|rocm=$rocmVer|vc=$vcDir|sdk=$sdkVer|$sdkRoot|blapo=$blapoHash|hipflags=$($hipFlags -join ' ')|hostflags=$($hostFlags -join ' ')|linkflags=$($linkFlags -join ' ')")

function Needs-Build {
    param([string]$Src, [string]$Obj, [string]$Mode)
    if ($Force -or -not (Test-Path $Obj)) { return $true }
    $hPath = Join-Path $hashDir ([System.IO.Path]::GetFileName($Obj) + ".hash")
    $want = Hash-Text ("$Mode|" + (Hash-File $Src) + "|$headerDigest|$envDigest")
    if (-not (Test-Path $hPath)) { return $true }
    $have = (Get-Content -LiteralPath $hPath -Raw).Trim()
    if ($have -ne $want) { return $true }
    return $false
}
function Write-BuildHash {
    param([string]$Src, [string]$Obj, [string]$Mode)
    $hPath = Join-Path $hashDir ([System.IO.Path]::GetFileName($Obj) + ".hash")
    $want = Hash-Text ("$Mode|" + (Hash-File $Src) + "|$headerDigest|$envDigest")
    Set-Content -LiteralPath $hPath -Value $want -NoNewline
}
function Build-HipObj {
    param([string]$Src, [string]$Obj)
    if (-not (Needs-Build $Src $Obj "hip")) { return }
    Write-Host "[HIP] $Src"
    & $clang @hipFlags -c $Src -o $Obj
    if ($LASTEXITCODE -ne 0) { throw "HIP compile failed: $Src" }
    Write-BuildHash $Src $Obj "hip"
}
function Build-HostObj {
    param([string]$Src, [string]$Obj)
    if (-not (Needs-Build $Src $Obj "host")) { return }
    Write-Host "[CPP] $Src"
    & $clang @hostFlags -c $Src -o $Obj
    if ($LASTEXITCODE -ne 0) { throw "CPP compile failed: $Src" }
    Write-BuildHash $Src $Obj "host"
}
function Link-Exe {
    param([string[]]$Objs, [string]$OutExe, [string[]]$Libs = @())
    $libArgs = @($linkFlags)
    if ($Libs) { $libArgs += $Libs }
    Write-Host "[LINK] $OutExe"
    & $clang @Objs -o $OutExe @libArgs
    if ($LASTEXITCODE -ne 0) { throw "Link failed: $OutExe" }
}

$hipSrcs = @(
    @("kernels\reduction\basic_kernels.hip", "basic_kernels"),
    @("kernels\rational\rational_kernels.hip", "rational_kernels"),
    @("kernels\folding\folding_kernels.hip", "folding_kernels"),
    @("kernels\propagation\graph_kernels.hip", "graph_kernels"),
    @("kernels\tilelang_gen\tilelang_gen_kernels.hip", "tilelang_gen_kernels")
)
$hostSrcs = @(
    @("src\optim\blapo.cpp", "blapo"),
    @("src\core\memory.cpp", "memory"),
    @("src\core\backend_factory.cpp", "backend_factory"),
    @("backends\hip\hip_backend.cpp", "hip_backend"),
    @("backends\cpu\cpu_backend.cpp", "cpu_backend"),
    @("backends\cuda\cuda_stub.cpp", "cuda_stub"),
    @("src\language\tokenizer.cpp", "tokenizer"),
    @("src\propagation\sxpl4d_model.cpp", "sxpl4d_model"),
    @("src\training\baselines.cpp", "baselines")
)
$extraSrcs = @("src\training\loss.cpp")

function Build-Core {
    foreach ($s in $hipSrcs) { Build-HipObj (Join-Path $root $s[0]) (Join-Path $outDir "$($s[1]).obj") }
    foreach ($s in $hostSrcs) { Build-HostObj (Join-Path $root $s[0]) (Join-Path $outDir "$($s[1]).obj") }
}
$script:coreNames = @($hipSrcs | ForEach-Object { $_[1] }) + @($hostSrcs | ForEach-Object { $_[1] })
foreach ($s in $extraSrcs) {
    if (Test-Path (Join-Path $root $s)) { $script:coreNames += [System.IO.Path]::GetFileNameWithoutExtension($s) }
}
$script:coreObjs = $script:coreNames | ForEach-Object { Join-Path $outDir "$_.obj" }

function Build-ExtraObj([string]$relSrc, [string]$objName) {
    $src = Join-Path $root $relSrc
    if (-not (Test-Path $src)) { throw "Missing source: $src" }
    Build-HostObj $src (Join-Path $outDir "$objName.obj")
    return Join-Path $outDir "$objName.obj"
}

Push-Location $root
try {
    switch ($Target) {
        "blapo_test" {
            Build-HostObj (Join-Path $root "src\optim\blapo.cpp") (Join-Path $outDir "blapo.obj")
            $o = Build-ExtraObj "tests\optim\test_blapo_parity.cpp" "test_blapo_parity"
            Link-Exe @("$outDir\blapo.obj", $o) "$outDir\test_blapo_parity.exe"
            & "$outDir\test_blapo_parity.exe"
            if ($LASTEXITCODE -ne 0) { throw "test_blapo_parity failed with exit $LASTEXITCODE" }
        }
        "backends" {
            Build-Core
            Write-Host "[OK] All backend & kernel objects built."
            Write-Host "[OK] BuildHash=$envDigest"
            Write-Host "[OK] HeaderDigest=$headerDigest ($($headerList.Count) headers) BLAPO=$blapoHash"
        }
        "p0" {
            Build-Core
            $o = Build-ExtraObj "tests\numerics\test_p0_primitives.cpp" "test_p0"
            Link-Exe ($script:coreObjs + @($o)) "$outDir\test_p0.exe"
        }
        "model_test" {
            Build-Core
            $o = Build-ExtraObj "tests\model\test_model_gates.cpp" "test_model_gates"
            Link-Exe ($script:coreObjs + @($o)) "$outDir\test_model_gates.exe"
        }
        "train" {
            Build-Core
            $o = Build-ExtraObj "tools\model_train\model_train.cpp" "model_train"
            Link-Exe ($script:coreObjs + @($o)) "$outDir\sxpl_train.exe"
        }
        "eval" {
            Build-Core
            $o1 = Build-ExtraObj "tools\model_eval\model_eval.cpp" "model_eval"
            $o2 = Build-ExtraObj "tools\model_infer\model_infer.cpp" "model_infer"
            Link-Exe ($script:coreObjs + @($o1)) "$outDir\sxpl_eval.exe"
            Link-Exe ($script:coreObjs + @($o2)) "$outDir\sxpl_infer.exe"
        }
        "audit" {
            Build-Core
            foreach ($t in @("e1_route_stats", "e2_ast_stats", "e4_cfd_probe", "n1_sxw_test", "n7_n9_test", "n10_tok_test", "p5_causal_routing", "p5_rational_audit", "n5_n6_test", "n5_boundary_ab", "e5_rational_unify_test", "e5_blapo_synth_test", "e5_blapo_group_diag", "e5_state_boundary_audit", "r0_frozen_audit", "r1_age_probe", "r2_cf_train", "r3_memory_probe", "r6_bottleneck", "r7_boundary_test", "r8_multichunk_eval", "fcr_p0_audit", "sft_open_gen")) {
                $srcRel = "tools\pos_audit\$t.cpp"
                if (-not (Test-Path (Join-Path $root $srcRel))) { continue }
                $o = Build-ExtraObj $srcRel $t
                Link-Exe ($script:coreObjs + @($o)) "$outDir\$t.exe"
            }
        }
        default { throw "Unknown target: $Target" }
    }
}
finally {
    Pop-Location
}
