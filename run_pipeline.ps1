<#
.SYNOPSIS
    Run StegaCL experiments step-by-step or end-to-end (Windows PowerShell).
.EXAMPLE
    .\run_pipeline.ps1                                       # Interactive menu
    .\run_pipeline.ps1 -Stage smoke -DataRoot "..\data"      # End-to-end smoke test
    .\run_pipeline.ps1 -Dataset cifar10 -Stage all           # Full CIFAR-10 pipeline (Stages 0-6)
    .\run_pipeline.ps1 -Dataset gtsrb -Stage 3               # Single stage (Generator adaptation)
#>
param(
    [ValidateSet("cifar10", "gtsrb")]
    [string]$Dataset = "cifar10",
    [string]$Stage = "",
    [string]$DataRoot = ".\data",
    [string]$InitFtl = "",
    [string]$Methods = "stegacl,badnets_c,blended_c,lc_eps8",
    [string]$Archs = "resnet18,vgg19_bn",
    [string]$Rates = "",
    [string]$EpsList = "",
    [switch]$Download,
    [switch]$SmokeTest,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

if (-not $PythonExe) {
    $VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPy) {
        $PythonExe = $VenvPy
    } else {
        $PythonExe = "python"
    }
}

if (-not $Stage) {
    Write-Host "=== StegaCL Reproducible Pipeline Menu ===" -ForegroundColor Cyan
    Write-Host "Dataset : $Dataset"
    Write-Host "DataRoot: $DataRoot"
    Write-Host "Python  : $PythonExe"
    Write-Host ""
    Write-Host "  0     : Stage 0 - Verify triggers/splits & prepare dataset"
    Write-Host "  1     : Stage 1 - Train clean VGG-19-BN surrogate"
    Write-Host "  2     : Stage 2 - SPL diagnostic & representation probes"
    Write-Host "  3     : Stage 3 - Adapt HiNet INN-FTL + learnable trigger"
    Write-Host "  4     : Stage 4 - Train clean-label victim classifiers"
    Write-Host "  5     : Stage 5 - Held-out test (OOF) evaluation & trigger recovery"
    Write-Host "  6     : Stage 6 - Run 4-family defense suite"
    Write-Host "  all   : Run full pipeline sequentially (Stages 0 -> 6)"
    Write-Host "  smoke : Run fast end-to-end smoke test (CIFAR-10 + GTSRB)"
    $Stage = Read-Host "`nSelect stage [0/1/2/3/4/5/6/all/smoke]"
}

$Cfg = if ($Dataset -eq "gtsrb") { "configs\gtsrb_stegacl.yaml" } else { "configs\cifar10_stegacl.yaml" }
$OutBase = Join-Path $RepoRoot "outputs\$Dataset"
$SurrCkpt = Join-Path $OutBase "stage1_surrogate\best_val_surrogate.pth"
$FtlCkpt = Join-Path $OutBase "stage3_adapted_ftl\best_val_adapted_ftl.pt"
$VicDir = Join-Path $OutBase "stage4_victims"

function Invoke-Checked {
    param([string[]]$ArgsList)
    Write-Host "`n>>> $PythonExe $($ArgsList -join ' ')" -ForegroundColor Yellow
    & $PythonExe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Stage command failed with exit code $LASTEXITCODE"
    }
}

function Run-Stage {
    param([string]$S)
    $SmokeArgs = if ($SmokeTest) { @("--smoke-test") } else { @() }
    switch ($S) {
        "0" {
            $a = @("scripts\stage0_prepare_data.py", "--dataset", $Dataset, "--data-root", $DataRoot)
            if ($Download) { $a += "--download" }
            Invoke-Checked $a
        }
        "1" {
            Invoke-Checked (@("scripts\stage1_train_surrogate.py", "--config", $Cfg, "--data-root", $DataRoot, "--out-dir", (Join-Path $OutBase "stage1_surrogate")) + $SmokeArgs)
        }
        "2" {
            $a = @("scripts\stage2_spl_diagnostic.py", "--config", $Cfg, "--data-root", $DataRoot, "--surrogate-ckpt", $SurrCkpt, "--out-dir", (Join-Path $OutBase "stage2_spl_diagnostic")) + $SmokeArgs
            if ($InitFtl) { $a += @("--init-ftl", $InitFtl) }
            Invoke-Checked $a
        }
        "3" {
            $a = @("scripts\stage3_adapt_generator.py", "--config", $Cfg, "--data-root", $DataRoot, "--surrogate-ckpt", $SurrCkpt, "--out-dir", (Join-Path $OutBase "stage3_adapted_ftl")) + $SmokeArgs
            if ($InitFtl) { $a += @("--init-ftl", $InitFtl) }
            Invoke-Checked $a
        }
        "4" {
            $mUse = if ($Dataset -eq "gtsrb") { "stegacl" } else { $Methods }
            $a = @("scripts\stage4_train_victims.py", "--config", $Cfg, "--data-root", $DataRoot, "--surrogate-ckpt", $SurrCkpt, "--ftl-ckpt", $FtlCkpt, "--methods", $mUse, "--archs", $Archs, "--out-dir", $VicDir) + $SmokeArgs
            if ($Rates) { $a += @("--rates", $Rates) }
            if ($EpsList) { $a += @("--eps-list", $EpsList) }
            Invoke-Checked $a
        }
        "5" {
            Invoke-Checked (@("scripts\stage5_evaluate_oof.py", "--config", $Cfg, "--data-root", $DataRoot, "--victims-dir", $VicDir, "--out-dir", (Join-Path $OutBase "stage5_oof")) + $SmokeArgs)
        }
        "6" {
            Invoke-Checked (@("scripts\stage6_run_defenses.py", "--config", $Cfg, "--data-root", $DataRoot, "--surrogate-ckpt", $SurrCkpt, "--victims-dir", $VicDir, "--out-dir", (Join-Path $OutBase "stage6_defenses")) + $SmokeArgs)
        }
        default {
            throw "Unknown stage '$S'. Valid values: 0, 1, 2, 3, 4, 5, 6, all, smoke"
        }
    }
}

if ($Stage -eq "smoke") {
    Invoke-Checked @("scripts\smoke_test.py", "--data-root", $DataRoot)
} elseif ($Stage -eq "all") {
    foreach ($s in @("0", "1", "2", "3", "4", "5", "6")) {
        Run-Stage $s
    }
} else {
    Run-Stage $Stage
}

Write-Host "`n[COMPLETE] StegaCL stage '$Stage' finished." -ForegroundColor Green

