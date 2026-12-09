param([switch]$ListData)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
    }
    $projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    & $projectPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'pip setup failed; check network access' }
    # Official Windows CUDA 12.6 wheel; fixed version for reproducibility.
    # https://pytorch.org/get-started/previous-versions/
    & $projectPython -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
    & $projectPython -m pip install -e '.[download,dev]'
    if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed' }
    & $projectPython scripts/doctor.py --require-cuda
    if ($LASTEXITCODE -ne 0) { throw 'GPU environment verification failed' }
    New-Item -ItemType Directory -Force -Path data | Out-Null
    & $projectPython -m pytest -q --basetemp=data/setup-test-tmp
    if ($LASTEXITCODE -ne 0) { throw 'Project checks failed' }
    if ($ListData) {
        & $projectPython scripts/download_data.py --list
        if ($LASTEXITCODE -ne 0) { throw 'Dataset listing failed' }
    }
    Write-Host 'Setup complete. No training data was downloaded automatically.'
} finally {
    Pop-Location
}
