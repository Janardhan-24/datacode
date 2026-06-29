$ErrorActionPreference = "Stop"

$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} elseif (Test-Path $bundledPython) {
    $python = $bundledPython
} else {
    throw "Python was not found. Install Python 3.11+ or run setup_local.ps1 inside the Codex bundled runtime."
}

Write-Host "Starting AutoML Data Science Copilot..."
Write-Host "Open http://localhost:8501 after Streamlit starts."
& $python -m streamlit run app.py --server.port=8501 --browser.gatherUsageStats=false
