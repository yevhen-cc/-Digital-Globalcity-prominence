# Phase 0 + Phase 1 + Control C
$ErrorActionPreference = "Stop"
Set-Location "E:\code\cyy\OnlineCityWorld"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$units = "impression_units\output\bertopic\runs\unit_select_v1\units_filtered.jsonl"

Write-Host "=== Phase 0 probe ===" -ForegroundColor Cyan
& $py impression_units\src\probe_unit_context_pairs.py --units $units --out impression_units\output\bertopic\runs\unit_ctx_probe_v1

Write-Host "=== Phase 1 contextual units (background log) ===" -ForegroundColor Cyan
Write-Host "=== Control C sentence chunks (background log) ===" -ForegroundColor Cyan
