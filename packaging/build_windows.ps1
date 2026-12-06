# Build the ASA Studio Windows one-dir package + installer (R95).
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#
# Optional: -PythonVersion 3.13.5 -SkipInstaller -DryRun
# The build needs network for the embeddable CPython zip + pip/get-pip/wheels;
# pass -PythonArchive/-GetPip to build offline when they are cached.
[CmdletBinding()]
param(
  [string]$Python = "python",
  [string]$PythonVersion = "3.13.5",
  [string]$PythonArchive = "",
  [string]$PythonSha256 = "",
  [string]$GetPip = "",
  [string]$Iscc = "",
  [switch]$DryRun,
  [switch]$SkipInstaller,
  [switch]$SkipDeps
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$stage = Join-Path $root "dist\ASAStudio"
$builder = Join-Path $here "build_windows.py"

$buildArgs = @($builder, "--stage", $stage, "--clean")
if ($DryRun) {
  $buildArgs += @("--dry-run", "--smoke")
} else {
  $buildArgs += @("--download-python", "--python-version", $PythonVersion)
  if ($PythonArchive) { $buildArgs += @("--python-archive", $PythonArchive) }
  if ($PythonSha256) { $buildArgs += @("--python-sha256", $PythonSha256) }
  if (-not $SkipDeps) {
    $buildArgs += @("--install-deps")
    if ($GetPip) { $buildArgs += @("--get-pip", $GetPip) }
  }
  $buildArgs += @("--smoke", "--iss")
}

Write-Host "== ASA Studio Windows build =="
Write-Host "python: $Python"
& $Python @buildArgs
if ($LASTEXITCODE -ne 0) { throw "build_windows.py failed with exit code $LASTEXITCODE" }

if (-not $DryRun) {
  if ($Iscc) { $isccArgs = @("--iscc", $Iscc) } else { $isccArgs = @("--iscc") }
  & $Python $builder --stage $stage --iss @isccArgs
  if ($LASTEXITCODE -ne 0) { throw "installer build failed with exit code $LASTEXITCODE" }
}

Write-Host ""
Write-Host "Stage:     $stage"
if (Test-Path (Join-Path $stage "version.json")) {
  Get-Content (Join-Path $stage "version.json") -TotalCount 12
}
Write-Host "Installer: $(Get-ChildItem (Join-Path $root 'dist') -Filter *.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)"
