# Fractal-BLT

**First-Principles `.NET 10 NativeAOT` & CUDA LLM Inference Engine**

## Overview

Fractal-BLT is a bare-metal C# / `.NET 10 NativeAOT` inference engine built from first principles to run local LLMs without Python runtime dependencies. Today it runs a Hugging Face parity-verified decoder for **`Qwen2.5-0.5B-Instruct`** on CPU (float32, AVX2/AVX-512) and NVIDIA CUDA (fp16 weights, fp32 accumulate, NVRTC kernels, cuBLAS, and CUDA graphs), while laying low-level streaming foundations (`SafetensorsHeaderParser`, unbuffered `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` I/O, and `cuFile` P/Invoke) toward 1.58-bit ternary quantization and NVMe-to-VRAM MoE expert paging (`Qwen3-30B-A3B`).

### Key Architecture Highlights (Implemented Today)

* **Bare-Metal `.NET 10 NativeAOT` CLI & Tokenizer:** Pure C# BPE tokenizer (`tokenizer.json`) and decoder compiled ahead-of-time for `linux-x64` and `win-x64` with no Python runtime in the inference path.
* **Verified Hugging Face Logit Parity:** `32/32` greedy tokens matched (`4.43e-5` max absolute logit difference vs Hugging Face float32 eager on `Qwen2.5-0.5B-Instruct`).
* **Direct CUDA Driver / NVRTC / cuBLAS / CUDA Graphs:** Custom P/Invoke GPU backend achieving **21,532.1 tok/s prompt** and **335.28 tok/s decode** (median of 5 on A100-SXM4-40GB), with `32/32` parity validated on NVIDIA RTX 5070 Ti (`sm_120`, CUDA 13.0).
* **Low-Level Streaming Primitives (Active Roadmap):** Sharded `safetensors` header parser, unbuffered NVMe I/O (`UnbufferedFile`), and `CuFileNative` / `CuFileReader` bindings built for upcoming MoE expert streaming.

---

## Measured Benchmarks (`Qwen2.5-0.5B-Instruct`)

### CPU — 6 December 2026 (Intel Xeon, AVX-512)

Measured once on 6 December 2026. Machine: 4 vCPUs, Intel Xeon family 6 model 207, AVX-512, no GPU. Prompt: `The capital of France is`. Weights already in memory. NativeAOT used the build CPU (`simd=avx512`).

| Measurement | Result |
| --- | --- |
| Max absolute logit difference vs Hugging Face float32 eager | 4.43458557e-5 at vocab index 82956 |
| Greedy tokens matched | 32 of 32. The text starts "Paris. It is the largest city in Europe" |
| Prefill | 128 tokens in 1.119 s, **114.4 tok/s** |
| Decode | 32 single-token forwards in 1.744 s, **18.3 tok/s** |

The JIT build on the same command was 106.4 tok/s prefill and 18.8 tok/s decode. This is one run of a 0.5B dense model in float32. It is a CPU number. Mixture-of-experts paging is still planned.

### GPU — 11 December 2026 (NVIDIA A100-SXM4-40GB, CUDA Graph)

Measured on 11 December 2026. Commit `e48cdc7`. Machine: Google Colab, NVIDIA A100-SXM4-40GB, Ubuntu 24.04.5 LTS, driver 580.82.07, CUDA Toolkit 13.0, .NET 10.0.405, 12 CPU threads, AVX-512. Same prompt, raw, seed 1, temperature 0, 128 prefill tokens, 32 decode forwards. Median of 5 measured passes after 2 discarded warmups. GPU weights are fp16 with fp32 accumulate. Decode used the CUDA graph.

| Measurement | Result |
| --- | --- |
| GPU prompt | **21,532.1 tok/s** (min–max 21,515.1–21,616.1) |
| GPU decode | **335.28 tok/s** (min–max 334.89–335.372) |
| GPU time to first token | 0.0059446 s |
| GPU memory from `cuMemAlloc` | 1,294,078,596 bytes (1,234 MiB) |
| CPU prompt, same machine | 92.5663 tok/s (min–max 88.3802–92.6462) |
| CPU decode, same machine | 18.5661 tok/s (min–max 18.0712–18.8573) |
| CPU time to first token | 1.38279 s |
| llama.cpp fp16 on this A100 | not run |

`FRACTAL_REQUIRE_GPU=1` and `FRACTAL_REQUIRE_HF_PARITY=1`: all 23 `FractalInfer.Tests` passed. Hugging Face float32 eager: max absolute logit difference 4.43458557e-05 at vocab index 82956, greedy 32 of 32. GPU versus the float32 CPU: max absolute logit difference 0.0116715431 at vocab index 40958 (tolerance 1.5), greedy 32 of 32. The same tests with `FRACTAL_GPU_EAGER=1` also passed 23 of 23. That eager switch was not the timed run.

### GPU Parity Check — 7 December 2026 (NVIDIA RTX 5070 Ti, `sm_120`)

An RTX 5070 Ti (Windows, driver 621.40, CUDA Toolkit 13.0, .NET 10.0.401) was checked on 7 December 2026, on the separate-GEMM path, before the fused GEMMs and the CUDA graph. All 18 `FractalInfer.Tests` passed with both require flags. Hugging Face: max absolute logit difference 3.98159027e-05 at vocab index 45377, greedy 32 of 32. GPU versus CPU: 0.0142903328 at vocab index 42960, greedy 32 of 32. A 5-run median speed for that card on `e48cdc7` is not in this file yet (see [docs/BENCHMARK.md](docs/BENCHMARK.md)).

---

## Hardware Testbench & VRAM Scaling Targets

Local development runs on **AMD Ryzen 9 5950X (AM4) · NVIDIA RTX 5070 Ti (16GB VRAM) · 32GB DDR4 3200MHz · Windows 11**.

| Workload / Milestone | Current State | Active Bottleneck on 16GB / AM4 | Target: RTX 5090 (32GB) / AM5 |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B-Instruct` (CUDA fp16 / fp32 acc)** | **Working & Parity-Verified** (`32/32` greedy match; A100: `21,532 tok/s` prompt, `335.3 tok/s` decode, `1,234 MiB` VRAM) | Fits comfortably in 16GB; RTX 5070 Ti `sm_120` 5-run CUDA-graph median vs `llama.cpp` pending | Full Blackwell (`sm_120`) throughput & memory-bandwidth comparison |
| **1.58-Bit Ternary & Sharded MoE (`Qwen3-30B-A3B`)** | **Active Roadmap** (sharding script on `local-wip/qwen3-moe-squasher`; kernel & paging in progress — see Roadmap) | 16GB VRAM ceiling and PCIe 4.0 / DDR4-3200 host-to-device bandwidth limit large-model staging and expert residency | 32GB GDDR7 resident expert capacity + PCIe 5.0 / DDR5 streaming benchmarks |
| **Simultaneous UE5.8 + Local Inference** | **Hardware-Constrained** | 16GB VRAM exhausted when running Lumen/Nanite alongside model weights; 32GB DDR4 caps preprocessing | Co-resident 3D engine + local LLM testing without OOM fallback |

> **Partnerships & Hardware Testing:** Interested in benchmarking Fractal-BLT on Blackwell workstations (RTX 5090 / RTX PRO) or AM5 platforms? Reach out at `ctddestiny@outlook.com` · Live demos & portal: [Opure Interactive Portal](https://saddlebrown-snake-437866.hostingersite.com).

---

## Quickstart

Install the .NET 10 SDK, clone the repo, and run:

```bash
git clone https://github.com/Ctrl-Alt-Haze/Fractal-BLT.git
cd Fractal-BLT
bash scripts/quickstart.sh
```

That downloads Qwen2.5-0.5B-Instruct (about 1 GB) into `models/` and prints 32 greedy tokens. The weights stay out of git.

## What works

`FractalInfer` is a real float32 decoder for **Qwen2.5-0.5B-Instruct** (dense Qwen2, not the Qwen3-30B-A3B config under `Models/`):

- safetensors load (BF16, FP16, or FP32 widened to float32)
- `tokenizer.json` BPE (NFC, added tokens, Qwen regex, GPT-2 byte level)
- embedding, RMSNorm, NeoX RoPE, grouped-query attention, KV cache, SwiGLU, tied LM head
- greedy argmax and temperature sampling
- a CLI, `fractal-infer`
- the same forward pass on CUDA (fp16 weights, fp32 accumulate) when a driver and the CUDA toolkit are installed. The A100 medians are in the table above. The RTX 5070 Ti has a logit check and no median speed yet. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

Qwen2.5-0.5B-Instruct is the first target because it is a small dense decoder (24 layers, hidden 896, about 0.5B parameters, one ~1 GB BF16 file) and it fits a CPU correctness test. TinyLlama-1.1B is larger and was not needed.

```bash
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
dotnet run --project FractalInfer.Cli -c Release -- generate \
  --model models/Qwen2.5-0.5B-Instruct \
  --prompt "The capital of France is" \
  --max-new-tokens 32 \
  --temperature 0
```

`--raw` skips the Qwen2.5-Instruct chat template. `--temperature 0` is greedy. A positive temperature samples with `--seed`. Weights are not in git.

`tools/dump_hf_reference.py` (test-only, Python + transformers) dumps float32 eager logits. `FractalInfer.Tests` checks the max absolute logit error against that dump and checks that greedy decoding matches for 32 tokens. The figure in the table above is that check. It is not a GPU benchmark.

```bash
dotnet test FractalInfer.Tests -c Release
```

Set `FRACTAL_MODEL_DIR` if the checkpoint is not in `models/Qwen2.5-0.5B-Instruct`. The Hugging Face parity test runs when `model.safetensors` is present, and is reported as **skipped** when it is not. `FRACTAL_REQUIRE_HF_PARITY=1` makes a missing checkpoint a failure. Re-run the parity test after any math change. CUDA tests in `FractalStreamer.Tests` are skipped when no driver is loaded. GPU kernel and GPU-vs-CPU tests in `FractalInfer.Tests` are skipped when the driver, cuBLAS, or NVRTC is missing. `FRACTAL_REQUIRE_GPU=1` makes that a failure instead of a skip. The GPU-vs-CPU check allows a max absolute logit gap under 1.5 and requires 32 matching greedy tokens. That gap is the fp16 GEMM. It is not the fp32 Hugging Face figure above.

The bench command primes one token and one decode step, discards `--warmup` full passes (default 2), then reports the median of `--runs` measured passes (default 5), with min and max. GPU clocks and the power state move between runs. The A100 row above is that harness. The command that writes `results/benchmark.md` on your machine is in [docs/BENCHMARK.md](docs/BENCHMARK.md).

```bash
dotnet run --project FractalInfer.Cli -c Release -- bench \
  --model models/Qwen2.5-0.5B-Instruct \
  --prefill-tokens 128 \
  --max-new-tokens 32
```

NativeAOT:

```bash
# Linux (x64)
dotnet publish FractalInfer.Cli/FractalInfer.Cli.csproj -c Release -r linux-x64 --self-contained true /p:PublishAot=true

# Windows (x64)
dotnet publish FractalInfer.Cli/FractalInfer.Cli.csproj -c Release -r win-x64 --self-contained true /p:PublishAot=true
```

That publish defaults to the build CPU's instruction set. CI publishes `x86-64-v3` (AVX2) so the artifact does not require AVX-512. A baseline publish (SSE only) is much slower because NativeAOT then deletes the AVX branches.

## What is real infrastructure, and what is a stub

| Piece | State |
| --- | --- |
| `FractalInfer` Qwen2 forward, BPE, CLI | CPU float32 runs. GPU medians are the 11 December 2026 A100 table. The RTX 5070 Ti logit check is the 7 December paragraph, and that card has no median speed yet. |
| `SafetensorsHeaderParser` | Reads names and byte offsets, including sharded index files. |
| `UnbufferedFile` | Opens a file with `O_DIRECT` or `FILE_FLAG_NO_BUFFERING`. |
| `CudaNative` / `CuFileNative` | P/Invoke for the CUDA Driver API and cuFile. `FractalInfer` uses the driver API, NVRTC, and cuBLAS for the Qwen2 GPU forward. cuFile is still not a model runner. |
| `CuFileReader` | Registers a cuFile handle when the library loads. Otherwise it reads through the host and copies. |
| `ShannonEntropyScorer` | Real AVX2 histogram entropy over a byte window. |
| `GnnRouter` | A small stack-allocated scorer over patch features. It is not a trained MoE router. |
| `LlamaTransformer` | RMSNorm runs. QKV and attention are empty. The output projection, SwiGLU, and LM head are comments. |
| `FractalServe` `/v1/chat/completions` | Does not return model text. It responds `501` unless `FRACTAL_EXPERIMENTAL_STUB_CHAT=1`, in which case the old fixed word list is prefixed with `[experimental-stub, not model output]`. Startup still initializes CUDA. |
| `ModelHarvester.SquashToTernary` | Threshold packing stub. It also deletes the source file. This is not 1.58-bit quantization. |
| `ModelSwapRouter` | A PTX string and a byte-range copy. Not expert paging. |
| `ZeroAllocHnswGraph` | `CosineSimilaritySIMD` is real. Link insertion is a no-op, so search walks an empty graph. |
| `HiveMindOrchestrator` | Scripted status lines and `Task.Delay`. Not a swarm. |
| `SpeculativeDecoder.GenerateDraftTokens` | Writes `(length * 7 + i * 13) % 32000`. |
| `Fractal.Squasher` | Not on this branch. See the roadmap. |

No latency, bandwidth, or memory-footprint number in older docs was measured for a correct forward pass. Those claims are withdrawn.

## Roadmap

1. Keep this float32 CPU path correct while making the GEMM faster (weight layout, fewer bytes moved per token).
2. GPU backend: `Qwen2GpuModel` runs the Qwen2.5-0.5B forward on CUDA (fp16 weights, fp32 accumulate, fp32 attention and norms). Commit `e48cdc7` was measured on an A100-SXM4-40GB on 11 December 2026 (median of 5, CUDA graph decode). The RTX 5070 Ti logit check on 7 December 2026 is the separate-GEMM path, and that card's median speed is still open. llama.cpp fp16 was not run on the A100. The checked-in PTX GEMV in `FractalServe` is still not this runner.
3. Replace `SquashToTernary` with a real 1.58-bit conversion and a kernel that consumes it. A private C/Vulkan ternary engine exists for later phases and is not used here.
4. Stream MoE experts from NVMe. `local-wip/qwen3-moe-squasher` has `split_qwen3_moe.py`, which shards a full-precision Qwen3-30B-A3B checkpoint into embeddings, layer chunks, and the LM head. The `Fractal.Squasher` project on that branch is a hello-world console app, and its `FractalServe` rewrite calls `CoreLoop` types that are not in the repo, so it does not build a model. This branch does not merge that server.
5. A "Near Content Model" (a compact geometric sketch of a teacher) is a research goal. There is no implementation.

## CI

On 7 December 2026 the workflow ran on pull request #4 (`1667b71`, `2c6d1e7`, and `e48cdc7`). The Linux job and the Windows job both succeeded: restore, build, tests, and NativeAOT publish for `linux-x64` (`x86-64-v3`) and `win-x64`. The Linux job requires the Hugging Face parity test. GPU tests stay skipped on these runners. A later commit re-runs the same jobs. There is no status badge. A badge on this page would describe `master`, and this result is the pull request.

Run the checks on your machine:

```bash
dotnet build Fractal-BLT.slnx -c Release
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
FRACTAL_MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct" FRACTAL_REQUIRE_HF_PARITY=1 \
  dotnet test Fractal-BLT.slnx -c Release
```

## License

See [LICENSE](LICENSE).
