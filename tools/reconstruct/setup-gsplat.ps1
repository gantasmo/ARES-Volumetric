$ErrorActionPreference = 'Stop'
$environmentPath = Join-Path $PSScriptRoot 'output/gsplat-env'
$benchmarkPython = Join-Path $environmentPath 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $benchmarkPython)) {
    & uv venv --python 3.10 $environmentPath
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create the benchmark environment' }
}
& uv pip install --python $benchmarkPython 'torch==2.4.1+cu124' --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw 'Failed to install CUDA PyTorch' }
& uv pip install --python $benchmarkPython -r (Join-Path $PSScriptRoot 'requirements-gsplat.txt')
if ($LASTEXITCODE -ne 0) { throw 'Failed to install gsplat' }
& $benchmarkPython (Join-Path $PSScriptRoot 'test_gsplat_benchmark.py')
if ($LASTEXITCODE -ne 0) { throw 'Benchmark validation failed' }
