# Benchmark Qwen2.5-0.5B on CPU and, when a GPU is present, on CUDA.
# Writes results/benchmark.json and results/benchmark.md.
# llama.cpp is included only when -LlamaBench and -LlamaGguf are both set.
param(
    [string]$Model = "models/Qwen2.5-0.5B-Instruct",
    [string]$Out = "results/benchmark.json",
    [string]$LlamaBench = "",
    [string]$LlamaGguf = "",
    [int]$Prefill = 128,
    [int]$Decode = 32
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    Write-Error "dotnet was not found. Install the .NET 10 SDK and open a new PowerShell window."
}
$weights = Join-Path $Model "model.safetensors"
if (-not (Test-Path $weights)) {
    Write-Error "Missing $weights. Run: powershell -ExecutionPolicy Bypass -File scripts/download-qwen25-0.5b.ps1"
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Join-Path $Root $Out)) | Out-Null
$llamaArgs = @()
if ($LlamaBench -ne "" -and $LlamaGguf -ne "") {
    $log = Join-Path $Root "results/llama-bench.txt"
    Write-Host "running llama-bench"
    & $LlamaBench -m $LlamaGguf -p $Prefill -n $Decode -ngl 99 -t ([Environment]::ProcessorCount) > $log
    if ($LASTEXITCODE -ne 0) { Write-Error "llama-bench exited $LASTEXITCODE" }
    Get-Content $log
    $llamaArgs = @("--llama-log", $log)
} else {
    Write-Host "llama.cpp: pending. Pass -LlamaBench and -LlamaGguf to attach a real run. See docs/BENCHMARK.md."
}
dotnet run --project FractalInfer.Cli -c Release -- bench `
    --model $Model `
    --backend both `
    --raw `
    --prompt "The capital of France is" `
    --seed 1 `
    --prefill-tokens $Prefill `
    --max-new-tokens $Decode `
    --warmup 2 `
    --runs 5 `
    --out $Out `
    @llamaArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Results: $Out and $([System.IO.Path]::ChangeExtension($Out, '.md'))"
