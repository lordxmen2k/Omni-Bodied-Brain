# verify_all.ps1 - single-command project verification.
#
# Run from the omnibrain/ directory:
#   powershell -ExecutionPolicy Bypass -File scripts/verify_all.ps1
#
# Performs:
#   1. Run full test suite (pytest)
#   2. Run BC convergence smoke test (proves architecture learns)
#   3. Run Menagerie integration check
#   4. Run end-to-end demo
#   5. Report PASS/FAIL summary
#
# Exit code 0 = all checks passed, 1 = at least one failed.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = "."

function Run-Check($name, $cmd) {
    Write-Host "[Running] $name..." -ForegroundColor Yellow
    $passed = $true
    try {
        $output = & $cmd 2>&1 | Out-String
        # $LASTEXITCODE reflects the last external command, but piping
        # through Out-String can reset it. Capture from $? instead.
        if (-not $?) {
            $passed = $false
            Write-Host "  [FAIL] (non-zero exit)" -ForegroundColor Red
            Write-Host "  --- last 20 lines of output ---" -ForegroundColor Red
            $tail = ($output -split "`n") | Select-Object -Last 20
            $tail | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
        } else {
            Write-Host "  [PASS]" -ForegroundColor Green
        }
    } catch {
        $passed = $false
        Write-Host "  [FAIL] $_" -ForegroundColor Red
    }
    $script:checks += @{ name = $name; passed = $passed }
    Write-Host ""
}

$checks = @()

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "omnibrain: full project verification" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host ""

Run-Check "Test suite (pytest)" { python -m pytest tests/ --tb=short -q }
Run-Check "BC convergence (architecture proof)" { python -m omnibrain.low_level.eval_bc_convergence --n-demos 256 --train-steps 1000 --eval-episodes 20 }
Run-Check "Menagerie integration" { python scripts/verify_menagerie.py }
Run-Check "End-to-end demo" { python scripts/full_demo.py }

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "Summary:" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
$passCount = ($checks | Where-Object { $_.passed }).Count
$failCount = ($checks | Where-Object { -not $_.passed }).Count
Write-Host "  Total: $($checks.Count)" -ForegroundColor Cyan
Write-Host "  Pass:  $passCount" -ForegroundColor Green
Write-Host "  Fail:  $failCount" -ForegroundColor Red
Write-Host ""
foreach ($c in $checks) {
    $color = if ($c.passed) { "Green" } else { "Red" }
    if ($c.passed) { $icon = "PASS" } else { $icon = "FAIL" }
    Write-Host "  [$icon] $($c.name)" -ForegroundColor $color
}

if ($failCount -gt 0) {
    Write-Host ""
    Write-Host "FAILED" -ForegroundColor Red
    exit 1
} else {
    Write-Host ""
    Write-Host "ALL CHECKS PASSED" -ForegroundColor Green
    exit 0
}