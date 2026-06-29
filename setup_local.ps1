$ErrorActionPreference = "Stop"

$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} elseif (Test-Path $bundledPython) {
    $python = $bundledPython
} else {
    throw "Python was not found. Install Python 3.11+ or run this project inside the Codex bundled runtime."
}

Write-Host "Using Python: $python"
& $python -m pip install -r requirements.txt
Write-Host "Setup complete."
