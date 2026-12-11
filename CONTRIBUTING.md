# Contributing

Fractal-BLT is a .NET 10 CPU decoder for Qwen2.5-0.5B-Instruct, plus experimental code that does not run a model. Read the README before adding a feature.

## Setup

1. Install the .NET 10 SDK.
2. Clone the repo.
3. Run the tests:

```bash
dotnet test Fractal-BLT.slnx -c Release
```

Without `model.safetensors`, the Hugging Face parity test is skipped. To run it:

```bash
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
FRACTAL_MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct" FRACTAL_REQUIRE_HF_PARITY=1 \
  dotnet test FractalInfer.Tests -c Release
```

A GPU is not required. CUDA tests skip when no driver is present. `FRACTAL_REQUIRE_GPU=1` makes a missing GPU a failure instead of a skip. Do not set that variable in CI.

GitHub Actions ran on 7 December 2026 for pull request #4. The Linux and Windows jobs succeeded. Still paste your local build and test output on the pull request.

## Pull requests

1. Branch from `master`.
2. Keep the README and the Pages site aligned with the code. A number needs the hardware, the command, and the date.
3. Do not commit `*.zip`, `bin/`, `obj/`, or model weights.
4. UI status uses a word or an icon. Colour alone is not the signal (the maintainer is colourblind).

## What helps right now

- Re-run `scripts/quickstart.sh` and `fractal-infer bench` on another CPU and paste the lines.
- A median from `docs/BENCHMARK.md` on the RTX 5070 Ti. Logits were checked there on 7 December 2026, on the separate-GEMM path. The fused path and the CUDA graph were checked on an A100 on 11 December 2026 (commit `e48cdc7`). Do not paste a single-pass tok/s, and do not paste the A100 numbers as if they were that card.
- A llama.cpp fp16 `llama-bench` log from the A100 run, or from the 5070 Ti. That row is still pending.
- Doc fixes that remove a claim the code does not back.
