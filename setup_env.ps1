# Project 05 setup for Windows (PowerShell, learner copy).
# Creates the private environment in .venv, downloads the face-landmark model
# (about 4 MB) into .cache, checks its checksum, loads it and checks the
# settings. Run it once, before you start Step 1:
#   powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is not installed. Install it, open a new terminal, and run again:"
    $cmd = 'irm https://astral.sh/uv/install.ps1 | iex'
    Write-Host "  powershell -ExecutionPolicy ByPass -c `"$cmd`""
    exit 1
}

function Invoke-Step([string]$Title, [scriptblock]$Command) {
    Write-Host "== $Title =="
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Title" }
}

# --frozen: install exactly what uv.lock lists; never re-resolve versions.
Invoke-Step "Creating the environment (Python 3.12 + pinned packages)" {
    uv sync --frozen
}
Invoke-Step "Downloading weights and loading the model" {
    uv run python prefetch.py
}

Push-Location starter
try {
    Invoke-Step "Checking the settings" {
        uv run python -m pytest tests/test_config.py -q
    }
} finally {
    Pop-Location
}

Write-Host "Done. Open project_05_student_guide.pdf and start Step 1 in starter/:"
Write-Host "  cd starter"
