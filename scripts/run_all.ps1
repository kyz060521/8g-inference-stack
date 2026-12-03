# Reproduce the whole measurement set, in order.
# Usage:  pwsh -File scripts/run_all.ps1
$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"

Write-Host "== 1/6 environment snapshot ==" -ForegroundColor Cyan
& $py -m bench.cli env | Out-Null

Write-Host "== 2/6 build bench model store ==" -ForegroundColor Cyan
& $py -m bench.cli models --port 11600

Write-Host "== 3/6 baseline ==" -ForegroundColor Cyan
& $py -u -m bench.cli run --plan bench/plans/baseline_7b.json

Write-Host "== 4/6 ablations ==" -ForegroundColor Cyan
foreach ($p in "ablate_parallel1", "ablate_parallel4", "ablate_p4_kv8", "ablate_p4_kv8_fa") {
    & $py -u -m bench.cli run --plan "bench/plans/$p.json"
}

Write-Host "== 5/6 quality eval ==" -ForegroundColor Cyan
& $py -m eval.build_dataset
& $py -m eval.run_eval --tag q4km --model qwen25-15b-q4km
& $py -m eval.run_eval --tag q8 --model qwen25-15b-q8

Write-Host "== 6/6 figures + report ==" -ForegroundColor Cyan
& $py -m report.figures
& $py -m report.build_report
Write-Host "done. see report/report.docx" -ForegroundColor Green
