$ErrorActionPreference = "Stop"
$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $EngineDir "renju_engine.cpp"
$Out = Join-Path $EngineDir "renju_engine.dll"

$Gpp = $env:TIANYUAN_GPP
if (-not $Gpp -or -not (Test-Path -LiteralPath $Gpp)) {
    $Gpp = (Get-Command g++ -ErrorAction SilentlyContinue).Source
}
if (-not $Gpp) {
    $Candidates = @(
        "C:\w64devkit\bin\g++.exe",
        "C:\msys64\ucrt64\bin\g++.exe",
        "C:\msys64\mingw64\bin\g++.exe"
    )
    foreach ($c in $Candidates) {
        if (Test-Path -LiteralPath $c) { $Gpp = $c; break }
    }
}
if (-not $Gpp) {
    throw "g++ compiler not found. Please install w64devkit / MSYS2 MinGW-w64 (GCC >= 12) or set TIANYUAN_GPP."
}

Write-Host "Using compiler: $Gpp"
& $Gpp -O3 -std=c++20 -march=x86-64-v3 -fno-math-errno -funroll-loops -ftree-vectorize -Wall -Wextra -Wno-unused-parameter -shared -static -static-libgcc -static-libstdc++ -pthread -o $Out $Src
if ($LASTEXITCODE -ne 0) { throw "Failed to compile renju_engine.dll" }

$Info = Get-Item -LiteralPath $Out
Write-Host ("Built successfully: {0} ({1:N0} bytes)" -f $Info.FullName, $Info.Length)
