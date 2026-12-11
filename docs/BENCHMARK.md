# Benchmark Qwen2.5-0.5B on your PC

This measures Fractal-BLT on the CPU and, if the GPU stack loads, on the GPU. One GPU run is published below. The empty table is for the next machine. Do not replace the A100 row with a number from a different GPU.

## Published: NVIDIA A100-SXM4-40GB, 11 December 2026

Commit `e48cdc7`. Google Colab, Ubuntu 24.04.5 LTS, driver 580.82.07, CUDA Toolkit 13.0, .NET 10.0.405, 12 CPU threads. Qwen2.5-0.5B-Instruct. Prompt `The capital of France is`, raw, seed 1, temperature 0. 128 prefill tokens, 32 decode forwards. Median of 5 measured passes after 2 discarded warmups. GPU decode used the CUDA graph (`Decode launch: cuda-graph`). The same commit with `FRACTAL_GPU_EAGER=1` passed the 23 inference tests; that switch was not the timed run.

| Backend | Prompt tok/s | Decode tok/s | TTFT | VRAM |
| --- | --- | --- | --- | --- |
| Fractal GPU (fp16 weights, fp32 accumulate, A100-SXM4-40GB) | 21532.1 (21515.1–21616.1) | 335.28 (334.89–335.372) | 0.0059446 s | 1294078596 bytes (1234 MiB) |
| Fractal CPU (fp32, AVX-512, 12 threads, same machine) | 92.5663 (88.3802–92.6462) | 18.5661 (18.0712–18.8573) | 1.38279 s | n/a |
| llama.cpp fp16 GGUF on this A100 | pending | pending | pending | pending |

llama.cpp was not run on this A100. Leave that row pending until a log from this class of machine exists.

On that Colab VM, `FRACTAL_REQUIRE_GPU=1` and `FRACTAL_REQUIRE_HF_PARITY=1`: all 23 `FractalInfer.Tests` passed. Hugging Face max absolute logit difference 4.43458557e-05 at vocab index 82956, greedy 32 of 32. GPU versus CPU max absolute logit difference 0.0116715431 at vocab index 40958, greedy 32 of 32.

An RTX 5070 Ti (Windows, driver 621.40, CUDA Toolkit 13.0, .NET 10.0.401, 7 December 2026) passed all 18 `FractalInfer.Tests` on the separate-GEMM path, before the fused GEMMs and the graph. Hugging Face max absolute logit difference 3.98159027e-05, greedy 32 of 32. GPU versus CPU max absolute logit difference 0.0142903328, greedy 32 of 32. That card has no median speed yet. Do not copy the A100 tok/s onto it.

## Your machine

The results file from your machine is the measurement. Until you run it, every speed in the next table is **pending**.

Fixed run: prompt `The capital of France is`, no chat template, seed `1`, temperature `0` (greedy), 128 prefill tokens, 32 decode forwards after the first token, context 2048. TTFT is the prefill. Decode tok/s does not include that first token. The 128-token prefill is that prompt repeated until the count is full. The greedy preview therefore repeats the prompt. That is the input, not a chat answer.

Each measured pass is timed on its own, after a cache reset. The harness first primes one token and one decode step (that is when a CUDA graph is captured, if capture succeeds). It then discards `--warmup` full passes (default 2) and times `--runs` passes (default 5). The headline prompt tok/s, decode tok/s, and TTFT are the medians. The file also records min, max, and the samples. GPU clocks and the power state move between runs, so one sample is not a stable number. An even count averages the two middle values.

| Backend | Prompt tok/s | Decode tok/s | TTFT | VRAM |
| --- | --- | --- | --- | --- |
| Fractal CPU (fp32) | pending | pending | pending | n/a |
| Fractal GPU (fp16 weights, fp32 accumulate) | pending | pending | pending | pending |
| llama.cpp fp16 GGUF | pending | pending | pending | pending |

A new machine's median belongs in the README only with the GPU name, the commit, the date, the driver, the toolkit, and the run count. Do not overwrite the A100 row with a different GPU.

## Windows

1. Install a current NVIDIA driver for the RTX 5070 Ti from [nvidia.com/Download](https://www.nvidia.com/Download/index.aspx). CUDA 13 needs driver **580 or newer**.
2. Open PowerShell and run `nvidia-smi`. The table should name the RTX 5070 Ti.
3. Install the CUDA Toolkit **12.8 or newer**. 12.8 is the first release with sm_120. In late 2026 the current toolkit is CUDA 13.x: [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads). The Windows toolkit does not install the display driver. Do step 1 first. Fractal-BLT does not link a CUDA version at build time. It loads the driver, cuBLAS 13 (then 12), and NVRTC 13 (then 12) by name, so CUDA Toolkit 13.5 is picked up the same way, with no rebuild. Toolkit 13.5 needs an R620 or newer driver. The A100 and RTX 5070 Ti numbers above were measured with toolkit 13.0.
4. Close PowerShell. Open a new window. Run `nvcc --version`. It should print 12.8 or newer.
5. Install the [.NET 10 SDK](https://dotnet.microsoft.com/download). Run `dotnet --version`.
6. Clone this repo and `cd` into it.
7. Download the model (about 1 GB). In PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download-qwen25-0.5b.ps1
```

8. Run the benchmark:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bench.ps1
```

9. Open `results\benchmark.md` (and `results\benchmark.json`). Those files are gitignored. CPU rows are from this PC. The GPU headline cells are medians. If the GPU row says skipped, the usual cause is an old window that cannot see `CUDA_PATH`. Close it, open a new one, and run step 8 again. If it says it could not open `cuda_fp16.h`, set `CUDA_PATH` to the toolkit root (the folder that contains `include\cuda_fp16.h`) and open a new window. That message is a missing header, not an old toolkit. If it says NVRTC does not know `compute_120`, the toolkit is older than 12.8.

A run on 7 December 2026 used driver 621.40, CUDA Toolkit 13.0, and .NET 10.0.401. After the `_v2` driver entry points and the include path, all 18 `FractalInfer.Tests` passed (`FRACTAL_REQUIRE_GPU=1` and `FRACTAL_REQUIRE_HF_PARITY=1`). Hugging Face max absolute logit difference 3.98159027e-05, greedy 32 of 32. GPU versus CPU max absolute logit difference 0.0142903328, greedy 32 of 32. Those logits are from the separate-GEMM path. The fused GEMMs, batched attention, and CUDA graph have not been re-run on that card. They were re-run on the A100 on 11 December 2026. Do not copy a tok/s from 7 December into the table. Single passes moved around with the clocks. Re-run this harness and paste the median.

GPU weights are fp16. The matmul accumulates in fp32. Attention, RoPE, RMSNorm, and SwiGLU stay fp32. `FRACTAL_GPU_PEDANTIC=1` asks cuBLAS for IEEE fp32 math and turns tensor cores off. It is slower. Use it only if greedy tokens disagree with the CPU run.

## llama.cpp, same token counts

This is a separate program. Fractal does not download it. The fair precision match is the **fp16** GGUF, not Q8. Q8 is smaller and usually faster. It is a different number. Use fp16 for the comparison, and keep Q8 as an optional second run.

Same counts: 128 prompt tokens, 32 generated tokens, every layer on the GPU. The token ids are not the same. `llama-bench` builds its own 128-token prompt. Fractal repeats `The capital of France is` until it has 128 tokens.

1. Download the fp16 file (about 1.3 GB) from [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF):

```powershell
curl.exe -L -o models\qwen2.5-0.5b-instruct-fp16.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-fp16.gguf
```

2. Clone llama.cpp and build it for sm_120. Use a current llama.cpp. Point CMake at CUDA 12.8 or newer.

```powershell
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release
```

The bench tool lands at `build\bin\Release\llama-bench.exe` or `build\bin\llama-bench.exe`.

3. Re-run Fractal's script with that tool. From the Fractal repo:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bench.ps1 `
  -LlamaBench C:\path\to\llama-bench.exe `
  -LlamaGguf models\qwen2.5-0.5b-instruct-fp16.gguf
```

4. `results\benchmark.md` then contains the raw llama-bench text. The table cells stay **pending** on purpose. The script does not parse them into a speed. Read the `pp128` line (prompt processing) and the `tg32` line (decode) in that raw output. That is the comparison.

Optional Q8 file, if you want a second llama.cpp number: `qwen2.5-0.5b-instruct-q8_0.gguf` in the same Hugging Face repo. Label it Q8 so it is not mixed up with fp16.

VRAM for llama.cpp: while it runs, `nvidia-smi` shows the process. Fractal's GPU row reports bytes from `cuMemAlloc` (weights, activations, KV cache, 64 MiB cuBLAS workspace). Those two VRAM figures are not the same counter. Say which one you are quoting.

## Linux

Same idea.

```bash
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
bash scripts/bench.sh
```

If `libcuda.so` loads but cuBLAS or NVRTC does not, install the CUDA toolkit and export `LD_LIBRARY_PATH=/usr/local/cuda/lib64` (or the `lib64` directory of the toolkit you installed). Then run the script again.

Attach llama.cpp with:

```bash
LLAMA_BENCH=/path/to/llama-bench LLAMA_GGUF=models/qwen2.5-0.5b-instruct-fp16.gguf bash scripts/bench.sh
```

## What the GPU test checks

`dotnet test FractalInfer.Tests -c Release` skips GPU tests when no device is present. They are skipped, not passed. `FRACTAL_REQUIRE_GPU=1` makes a missing device a failure. On a machine with a GPU and the weights, the parity test checks that GPU logits stay within 1.5 absolute of the fp32 CPU logits, and that 32 greedy tokens match. That tolerance is the fp16 GEMM, not a claim of bit-exact fp32. `FRACTAL_GPU_EAGER=1` skips CUDA graph capture so a bad replay can be compared with the eager path. The graph is only the one-token decode. Prefill stays eager either way.
