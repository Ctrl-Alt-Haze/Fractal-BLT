# Download Qwen2.5-0.5B-Instruct. Does not commit weights.
# Usage: powershell -ExecutionPolicy Bypass -File scripts/download-qwen25-0.5b.ps1 [dest] [-NoWeights]
param(
    [string]$Dest = "models/Qwen2.5-0.5B-Instruct",
    [switch]$NoWeights
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$base = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main"
$names = @("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json")
if (-not $NoWeights) { $names += "model.safetensors" }
foreach ($name in $names) {
    $out = Join-Path $Dest $name
    if ((Test-Path $out) -and (Get-Item $out).Length -gt 0) {
        Write-Host "present $out"
        continue
    }
    Write-Host "downloading $name"
    $partial = "$out.partial"
    Invoke-WebRequest -Uri "$base/$name" -OutFile $partial
    Move-Item -Force $partial $out
}
Write-Host "ready $Dest"
