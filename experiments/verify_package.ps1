# Verify the package checksums and recompute the nine reported numbers (Windows).
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
python scripts/verify_manifest.py
python scripts/verify_reported_numbers.py
