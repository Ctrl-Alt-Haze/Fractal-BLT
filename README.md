# Fractal-BLT

**A float32 CPU decoder for Qwen2.5-0.5B-Instruct, written in C# on .NET 10.**

Measured once on 6 December 2026. Machine: 4 vCPUs, Intel Xeon family 6 model 207, AVX-512, no GPU. Prompt: `The capital of France is`. Weights already in memory. NativeAOT used the build CPU (`simd=avx512`).

| Measurement | Result |
| --- | --- |
| Max absolute logit difference vs Hugging Face float32 eager | 4.43458557e-5 at vocab index 82956 |
| Greedy tokens matched | 32 of 32. The text starts "Paris. It is the largest city in Europe" |
| Prefill | 128 tokens in 1.119 s, **114.4 tok/s** |
| Decode | 32 single-token forwards in 1.744 s, **18.3 tok/s** |

The JIT build on the same command was 106.4 tok/s prefill and 18.8 tok/s decode. This is one run of a 0.5B dense model in float32. It is a CPU number. There is no GPU tok/s in this file. Mixture-of-experts paging is still planned.

The GPU path was checked for correctness on 7 December 2026, on an RTX 5070 Ti (Windows, driver 621.40, CUDA Toolkit 13.0, .NET 10.0.401), after the driver entry points and the NVRTC include path were fixed. With `FRACTAL_REQUIRE_GPU=1` and `FRACTAL_REQUIRE_HF_PARITY=1`, all 18 `FractalInfer.Tests` passed. Hugging Face float32 eager: max absolute logit difference 3.98159027e-05 at vocab index 45377, greedy 32 of 32. GPU versus the float32 CPU: max absolute logit difference 0.0142903328 at vocab index 42960 (tolerance 1.5), greedy 32 of 32. That run is the separate GEMM path. Fused QKV and gate/up GEMMs, batched attention, and the CUDA graph landed after it and have not been re-run on the card. Speeds stay out of this file until the median harness in [docs/BENCHMARK.md](docs/BENCHMARK.md) is re-run there.

## Quickstart

Install the .NET 10 SDK, clone the repo, and run:

```bash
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
- the same forward pass on CUDA (fp16 weights, fp32 accumulate) when a driver and the CUDA toolkit are installed. Logits were checked on an RTX 5070 Ti; tok/s is not published. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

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

The bench command primes one token and one decode step, discards `--warmup` full passes (default 2), then reports the median of `--runs` measured passes (default 5), with min and max. GPU clocks and the power state move between runs. GPU tok/s is not in this README. The command that writes `results/benchmark.md` on your machine is in [docs/BENCHMARK.md](docs/BENCHMARK.md).

```bash
dotnet run --project FractalInfer.Cli -c Release -- bench \
  --model models/Qwen2.5-0.5B-Instruct \
  --prefill-tokens 128 \
  --max-new-tokens 32
```

NativeAOT:

```bash
dotnet publish FractalInfer.Cli/FractalInfer.Cli.csproj -c Release -r linux-x64 --self-contained true /p:PublishAot=true
```

That publish defaults to the build CPU's instruction set. CI publishes `x86-64-v3` (AVX2) so the artifact does not require AVX-512. A baseline publish (SSE only) is much slower because NativeAOT then deletes the AVX branches.

## What is real infrastructure, and what is a stub

| Piece | State |
| --- | --- |
| `FractalInfer` Qwen2 forward, BPE, CLI | CPU float32 runs. GPU logits were checked on an RTX 5070 Ti (see the opening measurement). GPU tok/s is not published. |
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
2. GPU backend: logits checked on an RTX 5070 Ti on 7 December 2026 (driver 621.40, CUDA Toolkit 13.0), before the fused GEMMs and CUDA graph. `Qwen2GpuModel` runs the Qwen2.5-0.5B forward on CUDA (fp16 weights, fp32 accumulate, fp32 attention and norms). No GPU tok/s until [docs/BENCHMARK.md](docs/BENCHMARK.md) is re-run on that PC and the median is pasted. The checked-in PTX GEMV in `FractalServe` is still not this runner.
3. Replace `SquashToTernary` with a real 1.58-bit conversion and a kernel that consumes it. A private C/Vulkan ternary engine exists for later phases and is not used here.
4. Stream MoE experts from NVMe. `local-wip/qwen3-moe-squasher` has `split_qwen3_moe.py`, which shards a full-precision Qwen3-30B-A3B checkpoint into embeddings, layer chunks, and the LM head. The `Fractal.Squasher` project on that branch is a hello-world console app, and its `FractalServe` rewrite calls `CoreLoop` types that are not in the repo, so it does not build a model. This branch does not merge that server.
5. A "Near Content Model" (a compact geometric sketch of a teacher) is a research goal. There is no implementation.

## CI

On 7 December 2026 the workflow ran on pull request #4 (`1667b71`, then `2c6d1e7`). The Linux job and the Windows job both succeeded: restore, build, tests, and NativeAOT publish for `linux-x64` (`x86-64-v3`) and `win-x64`. The Linux job requires the Hugging Face parity test. GPU tests stay skipped on these runners. There is no status badge. A badge on this page would describe `master`, and this result is the pull request.

Run the checks on your machine:

```bash
dotnet build Fractal-BLT.slnx -c Release
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
FRACTAL_MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct" FRACTAL_REQUIRE_HF_PARITY=1 \
  dotnet test Fractal-BLT.slnx -c Release
```

## License

See [LICENSE](LICENSE).
