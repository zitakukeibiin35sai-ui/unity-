param([switch]$WithoutDepth)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

# This distribution does not include the recording app or Depth dependencies.
if (-not $WithoutDepth) {
    throw 'This package does not include Depth Pro 2. Rerun with -WithoutDepth.'
}
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & uv venv --python 3.12 .venv
    if ($LASTEXITCODE -ne 0) { throw 'Comparison environment creation failed.' }
}
& uv pip install --python $python -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Base dependency installation failed.' }
Write-Host 'Setup complete. See the project README.md for startup commands.'
