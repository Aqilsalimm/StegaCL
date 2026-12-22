<#
.SYNOPSIS
    Set up the Python virtual environment and install all StegaCL dependencies (Windows PowerShell).
.PARAMETER CudaVersion
    PyTorch wheel target: cu124 (default), cu121, or cpu.
.PARAMETER DownloadData
    If set, downloads official CIFAR-10 and GTSRB archives into DataRoot after installing packages.
.PARAMETER DataRoot
    Directory storing CIFAR-10 and GTSRB datasets (default: .\data).
#>
param(
    [ValidateSet("cu124", "cu121", "cpu")]
    [string]$CudaVersion = "cu124",
    [switch]$DownloadData,
    [string]$DataRoot = ".\data"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "=== StegaCL Environment Setup (Windows) ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating virtual environment at .\.venv ..."
    python -m venv .venv
} else {
    Write-Host "[1/4] Using existing virtual environment at .\.venv"
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvPip = Join-Path $RepoRoot ".venv\Scripts\pip.exe"

Write-Host "[2/4] Upgrading pip ..."
& $VenvPy -m pip install --upgrade pip

Write-Host "[3/4] Installing PyTorch ($CudaVersion) and requirements.txt ..."
if ($CudaVersion -eq "cpu") {
    & $VenvPip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
} else {
    & $VenvPip install torch torchvision --index-url "https://download.pytorch.org/whl/$CudaVersion"
}
& $VenvPip install -r requirements.txt

Write-Host "[4/4] Verifying environment ..."
& $VenvPy -c "import torch, torchvision, numpy, scipy, sklearn, skimage, pandas, yaml, PIL, matplotlib; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

if ($DownloadData) {
    Write-Host "[Data] Downloading and verifying CIFAR-10 & GTSRB into $DataRoot ..." -ForegroundColor Yellow
    & $VenvPy scripts\stage0_prepare_data.py --dataset all --data-root $DataRoot --download
}

Write-Host "`nSetup complete! Run .\run_pipeline.ps1 for the interactive stage menu." -ForegroundColor Green

