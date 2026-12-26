param(
    [string]$CudaTag = "cu128",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $ScriptsDir)
$TargetDir = Join-Path $ProjectRoot "gpu_runtime"

if (-not $PythonExe) {
    $PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $PythonExe) {
    throw "Python 3.12+ not found in PATH. Please install Python 3.12+ or pass -PythonExe <path>."
}

Write-Host "Installing isolated PyTorch CUDA ($CudaTag) runtime into: $TargetDir"
Write-Host "This keeps the main PySide6 app lean while unlocking AlphaRenju 6.5 GPU (12.6M StarDome-v6)."
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

& $PythonExe -m pip install --upgrade --target $TargetDir `
    torch numpy `
    --index-url "https://download.pytorch.org/whl/$CudaTag" `
    --extra-index-url "https://pypi.org/simple"

if ($LASTEXITCODE -ne 0) {
    throw "PyTorch CUDA installation failed. Check your NVIDIA driver / CUDA tag (e.g., -CudaTag cu124 or cu128)."
}

Write-Host "Done! Isolated GPU runtime is ready at: $TargetDir"
