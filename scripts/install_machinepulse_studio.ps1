$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$NeuroCore = Join-Path (Split-Path -Parent $Root) "NeuroCore"
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $NeuroCore)) {
    throw "NeuroCore must be cloned next to PulseTech: $NeuroCore"
}
if (-not (Test-Path $Python)) {
    python -m venv (Join-Path $Root ".venv")
}
& $Python -m pip install -e $NeuroCore
& $Python -m pip install -e $Root --no-deps
& $Python -m pip install "PySide6-Essentials>=6.8,<7"
Write-Host "MachinePulse Studio is installed. Run scripts\launch_machinepulse_studio.ps1"
