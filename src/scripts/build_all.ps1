$ErrorActionPreference = "Stop"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcDir = Split-Path -Parent $ScriptsDir
$ProjectRoot = Split-Path -Parent $SrcDir

$PyExe = $env:TIANYUAN_PYTHON
if (-not $PyExe -or -not (Test-Path -LiteralPath $PyExe)) {
    $PyExe = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $PyExe) { throw "Python 3.12+ not found. Please add python to PATH or set TIANYUAN_PYTHON." }

$ExtraDeps = $env:TIANYUAN_BUILD_DEPS

$Gpp = $env:TIANYUAN_GPP
if (-not $Gpp -or -not (Test-Path -LiteralPath $Gpp)) {
    $Gpp = (Get-Command g++ -ErrorAction SilentlyContinue).Source
}
if (-not $Gpp) { throw "g++ not found. Please install w64devkit / MSYS2 MinGW-w64 or set TIANYUAN_GPP." }

$Windres = $env:TIANYUAN_WINDRES
if (-not $Windres -or -not (Test-Path -LiteralPath $Windres)) {
    $Windres = Join-Path (Split-Path -Parent $Gpp) "windres.exe"
    if (-not (Test-Path -LiteralPath $Windres)) {
        $Windres = (Get-Command windres -ErrorAction SilentlyContinue).Source
    }
}
if (-not $Windres) { throw "windres not found alongside g++ or in PATH." }

if ($ExtraDeps -and (Test-Path -LiteralPath $ExtraDeps)) {
    $env:PYTHONPATH = "$ExtraDeps;$SrcDir"
} else {
    $env:PYTHONPATH = "$SrcDir"
}

Write-Host "[1/4] Building C++20 Renju Engine DLL..."
$env:TIANYUAN_GPP = $Gpp
& powershell -ExecutionPolicy Bypass -File (Join-Path $SrcDir "engine\build_engine.ps1")
if ($LASTEXITCODE -ne 0) { throw "Engine build failed" }

Write-Host "[2/4] Generating acoustic assets & baking Liquid Glass shader..."
& $PyExe (Join-Path $ScriptsDir "generate_assets.py")
if ($LASTEXITCODE -ne 0) { throw "Asset generation failed" }

Write-Host "[3/4] Packaging offline desktop bundle with PyInstaller (onedir)..."
$WorkDir = Join-Path $SrcDir "_pyi_build"
$DistOut = Join-Path $ProjectRoot "app_opal"
if (Test-Path -LiteralPath $DistOut) { Remove-Item -LiteralPath $DistOut -Recurse -Force }
if (Test-Path -LiteralPath $WorkDir) { Remove-Item -LiteralPath $WorkDir -Recurse -Force }

& $PyExe -m PyInstaller `
    --noconfirm --clean `
    --distpath $ProjectRoot `
    --workpath $WorkDir `
    (Join-Path $SrcDir "TianYuanRenju.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller packaging failed" }

if (Test-Path -LiteralPath $WorkDir) { Remove-Item -LiteralPath $WorkDir -Recurse -Force }

Write-Host "[4/4] Building native root launcher with embedded icon..."
$ResObj = Join-Path $ScriptsDir "launcher_res.o"
$LauncherOut = Join-Path $ProjectRoot "天元国际连珠AI.exe"
Push-Location $ScriptsDir
try {
    & $Windres "launcher.rc" -O coff -o $ResObj
    if ($LASTEXITCODE -ne 0) { throw "windres failed" }
    & $Gpp -O2 -std=c++20 -mwindows -municode -static -static-libgcc -static-libstdc++ -o $LauncherOut "launcher.cpp" $ResObj
    if ($LASTEXITCODE -ne 0) { throw "Launcher compile failed" }
} finally {
    if (Test-Path -LiteralPath $ResObj) { Remove-Item -LiteralPath $ResObj -Force }
    Pop-Location
}

Write-Host "Build completed successfully!"
Write-Host ("  Root Launcher : " + $LauncherOut)
Write-Host ("  Offline Bundle: " + $DistOut)
