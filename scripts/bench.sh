#!/usr/bin/env bash
# Benchmark Qwen2.5-0.5B on CPU and, when a GPU is present, on CUDA.
# Writes results/benchmark.json and results/benchmark.md.
# Pass llama-bench and a GGUF path to attach a llama.cpp run from this machine.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${1:-models/Qwen2.5-0.5B-Instruct}"
OUT="${2:-results/benchmark.json}"
LLAMA_BENCH="${LLAMA_BENCH:-}"
LLAMA_GGUF="${LLAMA_GGUF:-}"
PREFILL="${PREFILL:-128}"
DECODE="${DECODE:-32}"

if ! command -v dotnet >/dev/null 2>&1; then
  echo "dotnet was not found. Install the .NET 10 SDK." >&2
  exit 1
fi
if [[ ! -f "$MODEL/model.safetensors" ]]; then
  echo "Missing $MODEL/model.safetensors. Run scripts/download-qwen25-0.5b.sh." >&2
  exit 1
fi
mkdir -p "$(dirname "$OUT")"

LLAMA_ARGS=()
if [[ -n "$LLAMA_BENCH" && -n "$LLAMA_GGUF" ]]; then
  echo "running llama-bench"
  "$LLAMA_BENCH" -m "$LLAMA_GGUF" -p "$PREFILL" -n "$DECODE" -ngl 99 -t "$(nproc)" | tee results/llama-bench.txt
  LLAMA_ARGS=(--llama-log results/llama-bench.txt)
else
  echo "llama.cpp: pending. Set LLAMA_BENCH and LLAMA_GGUF to attach a real run. See docs/BENCHMARK.md."
fi

dotnet run --project FractalInfer.Cli -c Release -- bench \
  --model "$MODEL" \
  --backend both \
  --raw \
  --prompt "The capital of France is" \
  --seed 1 \
  --prefill-tokens "$PREFILL" \
  --max-new-tokens "$DECODE" \
  --warmup 2 \
  --runs 5 \
  --out "$OUT" \
  "${LLAMA_ARGS[@]}"

echo "Results: $OUT and ${OUT%.json}.md"
