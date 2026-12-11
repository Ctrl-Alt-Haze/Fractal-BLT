# Architecture

This note describes the code in the repository. It is not a claim that every subsystem below runs a model.

## CPU Qwen2 path

`FractalInfer` loads one safetensors file and runs a Qwen2 decoder in float32.

1. `SafetensorsFile` reads the 8-byte header length, the JSON header, and the raw little-endian payload. BF16 and FP16 values are widened to float32. FP32 is copied. The compute dtype stays float32.
2. `Qwen2Config` accepts `model_type: qwen2`, SiLU, and `use_sliding_window: false`. Qwen2.5-0.5B-Instruct matches that. The Qwen3-MoE config under `Models/qwen3_30b_a3b` does not, and the loader rejects it.
3. `BpeTokenizer` reads `tokenizer.json`: NFC when the file says so, longest-match added tokens, the Qwen pretokenizer regex, GPT-2 byte-to-unicode, then BPE merges in rank order. `ApplyQwen25Instruct` covers the no-tools chat template (default system prompt, one user turn, generation prefix). It is not a Jinja interpreter.
4. `Qwen2Model.Forward` embeds the new tokens, then for each layer: RMSNorm, Q/K/V projections (Q, K, and V have bias; the output projection and the MLP do not), NeoX RoPE (`inv_freq` duplicated across the two halves, `rope_theta` from config), writes K and V into a cache, runs causal grouped-query attention with scale `1/sqrt(head_dim)`, adds the residual, then SwiGLU (`silu(gate) * up`, then down), then the second residual. A final RMSNorm and the LM head produce logits for the last token only. If `lm_head.weight` is absent and `tie_word_embeddings` is true, the embedding matrix is the LM head.
5. Greedy decoding is the first maximum (ties keep the lower index, matching `torch.argmax`). Temperature sampling is a multinomial draw from `softmax(logits / temperature)`.

Matrix multiplies are row-wise dot products of a PyTorch linear weight `[out, in]` with each token. Rows run in parallel. Each dot is sequential, using AVX-512 FMA, AVX2, or a scalar tail. That keeps the result stable across thread counts on one CPU. It is not a GPU kernel. NativeAOT evaluates `IsSupported` when publishing. The CLI defaults to the build CPU (`IlcInstructionSet=native`). A baseline publish keeps SSE only and drops the AVX loops.

The KV cache is sized to the context passed to `Load` (the CLI default is 2048). One `Qwen2Model` is not safe for concurrent `Forward` calls. Activations are reused across steps; token encoding still allocates.

## Pieces that exist and do what their names say

- `FractalStreamer.SafetensorsHeaderParser` resolves a tensor name to a file, offset, and length. It does not decode dtypes. `FractalInfer.SafetensorsFile` does.
- `UnbufferedFile.OpenUnbuffered` is a direct open (`O_DIRECT` on Linux, `FILE_FLAG_NO_BUFFERING` on Windows).
- `FractalBridge.CudaNative` is a CUDA Driver API surface (`cuInit`, the primary context, streams, `cuMemAlloc`, memcpy, module load, `cuLaunchKernel`) plus a resolver that maps the import onto `libcuda.so.1` or `libcuda.so` on Linux. `FractalInfer` calls it for the GPU Qwen2 path.
- `ShannonEntropyScorer` computes a 256-bin Shannon entropy with a stack histogram.

## Experimental code

These types are still compiled. They are not the inference path.

- `LlamaTransformer` normalizes and can rotate pairs. `ComputeQKV` and `SelfAttention` return immediately, so the residual stream never receives attention or an MLP, and the method never writes LM-head logits.
- `FractalServe` builds a Kestrel app, patches bytes with the entropy scorer, and can launch a PTX GEMV when CUDA is present. The strings it used to return were a fixed list of about fifty words indexed by a hash. The route now returns HTTP 501. `FRACTAL_EXPERIMENTAL_STUB_CHAT=1` restores that list and prefixes it so it cannot be read as a completion. Process startup still calls `CudaNative.Init`.
- `ModelHarvester.HarvestModelAsync` downloads a single URL. `SquashToTernary` packs raw 16-bit words with a threshold and then deletes the input file. It does not compute absolute-mean scales, and the output is not a safetensors file despite the extension.
- `ModelSwapRouter` embeds a `cp.async.bulk.tensor` PTX string. `HotSwapToModel` copies a span of the file onto a device pointer. It does not parse experts or keep a KV cache warm.
- `ZeroAllocHnswGraph.CosineSimilaritySIMD` is an AVX2 cosine. `AddVector` copies a vector and does not create edges. Search starts at node 0 and follows zeros.
- `HiveMindOrchestrator` copies a prompt into an unmanaged struct and reports scripted stages separated by delays.
- `SpeculativeDecoder` fills draft ids from an arithmetic sequence. `VerifyDraft` can argmax a provided logit buffer; nothing in the real Qwen2 path calls it.
- `GnnRouter.ComputeRoutes` builds a tiny adjacency from patch length and entropy and writes an expert id. The registry it is given in the server is random.

## Earlier claims that the code does not support

- There is no measured 2.4 µs retrieval, 64 GB/s TMA stream, 10 MB server, or zero-allocation tokenizer in the hot path.
- Weights are not paged from NVMe into an attention or MoE forward.
- There is no 1.58-bit model file that this runtime can execute.
- There is no Near Content Model.

## GPU Qwen2 path

`Qwen2GpuModel` runs the same decoder on an NVIDIA GPU. The build does not link the CUDA toolkit. At runtime the process loads three libraries by name:

1. The driver (`nvcuda.dll` or `libcuda.so.1`) for the primary context, device memory, and kernel launches. Size-taking entry points use the `_v2` exports (`cuMemGetInfo_v2`, `cuMemAlloc_v2`, `cuMemcpyHtoDAsync_v2`, and the rest of that set of thirteen). On driver 621.40 the unsuffixed names returned CUDA error 201 (invalid device context). A unit test reads the `LibraryImport` entry points and fails if those thirteen lose the suffix. It does not need a GPU.
2. NVRTC (`nvrtc64_130_0.dll` / `nvrtc64_120_0.dll`, or `libnvrtc.so.13` / `.12`) to compile `QwenKernelSource` for that device's compute capability. An RTX 5070 Ti is sm_120, which needs CUDA 12.8 or newer when the compiler does not recognise the architecture. A missing `cuda_fp16.h` is a different error: NVRTC is given `--include-path` for the toolkit `include` directory (and `include/cccl` when that directory exists). The search is `CUDA_PATH`, then `CUDA_PATH_V13_*` / `CUDA_PATH_V12_*` newest first, then the default install directory (`/usr/local/cuda`, versioned `/usr/local/cuda-*`, then `/usr` on Linux; the newest `v*` folder under the Windows toolkit tree). If `CUDA_PATH` is set but the header is not there, the search continues. If nothing has the header, the error names `cuda_fp16.h` and `CUDA_PATH`.
3. cuBLAS (`cublas64_13.dll` / `cublas64_12.dll`, or `libcublas.so.13` / `.12`) for the matrix products.

This is P/Invoke and `NativeLibrary`, so NativeAOT still publishes on a machine with no GPU. ILGPU was not used: it compiles kernels with reflection emit, which NativeAOT does not support. A hand-written GEMM was not used: cuBLAS is what makes a later comparison with llama.cpp about the model rather than about a naive kernel.

Weights are stored as IEEE fp16. `cublasGemmEx` multiplies fp16 by fp16 and accumulates in fp32 (`CUBLAS_COMPUTE_32F`, tensor cores allowed). `FRACTAL_GPU_PEDANTIC=1` switches that to `CUBLAS_COMPUTE_32F_PEDANTIC`. RMSNorm, NeoX RoPE, grouped-query attention, SwiGLU, residuals, and the embedding gather stay in fp32 kernels. The KV cache is fp32. The LM head is the tied embedding matrix when the checkpoint says so. One `Qwen2GpuModel` is not safe for concurrent `Forward` calls.

Query, key, and value are one GEMM into a `[seq, q + 2·kv]` row, then one kernel adds the bias, packs Q/K/V, and applies NeoX RoPE to Q and K. Gate and up are one GEMM, then one SwiGLU kernel. The output projection, the down projection, and the LM head stay separate GEMMs. Fusing changes the cuBLAS tile, so the logit gap versus the CPU can move. The parity tolerance is still 1.5.

Attention for a context that fits in 47 KB of dynamic shared memory (the default 2048 is 8 KB) is one launch per layer for the whole sequence: one block per query head per token, scores in shared memory. A longer context uses the older per-token kernel. That kernel is also the fallback if graph capture is refused because the shared-memory request would exceed the cap.

Decode (one new token) is captured as a CUDA graph after the first eager token, then replayed. The token id and the cache position live in page-locked host memory and are copied on the stream when the graph launches, so the captured kernels read the new values. One host sync remains per token, because argmax still reads the logits on the CPU. Prefill stays eager. `FRACTAL_GPU_EAGER=1` skips capture and stays on the eager path. If capture fails, the run records the error and keeps going eagerly. Activation buffers and the GEMM scratch are reserved when the model loads. The model path does not allocate device memory per token, and its copies are asynchronous on the session stream.

What that changes: fewer cuBLAS launches per layer (three QKV launches become one, two gate/up launches become one), one attention launch per layer instead of one per token during prefill, and one graph submit per decode token instead of the remaining per-layer launches. The synchronous host-to-device copy that used to drain the device before the kernels is gone on this path.

The fp32 CPU model remains the reference. The GPU parity test allows a max absolute logit difference under 1.5 and requires 32 matching greedy tokens. Without a device the test is skipped. `FRACTAL_REQUIRE_GPU=1` turns that skip into a failure.

On 11 December 2026 commit `e48cdc7` was run on an NVIDIA A100-SXM4-40GB in Google Colab (Ubuntu 24.04.5 LTS, driver 580.82.07, CUDA Toolkit 13.0, .NET 10.0.405). `FRACTAL_REQUIRE_GPU=1` and `FRACTAL_REQUIRE_HF_PARITY=1`: all 23 `FractalInfer.Tests` passed, including the fused GEMMs, batched attention, and CUDA graph. Hugging Face float32 eager: max absolute logit difference 4.43458557e-05 at vocab index 82956, greedy 32 of 32. GPU versus CPU: max absolute logit difference 0.0116715431 at vocab index 40958, greedy 32 of 32. The same 23 tests passed again with `FRACTAL_GPU_EAGER=1`. The timed bench was the graph path, median of 5 after 2 warmups, 128 prefill and 32 decode: prompt 21,532.1 tok/s (21,515.1–21,616.1), decode 335.28 tok/s (334.89–335.372), time to first token 0.0059446 s, `cuMemAlloc` 1,294,078,596 bytes. The CPU on that machine (12 threads, AVX-512) was 92.5663 tok/s prompt and 18.5661 tok/s decode. llama.cpp was not run there.

On 7 December 2026 an RTX 5070 Ti (Windows, driver 621.40, CUDA Toolkit 13.0, .NET 10.0.401) passed all 18 `FractalInfer.Tests` with both require flags set, on the separate-GEMM path (the `_v2` entry points and the include path, before the fused GEMMs and the graph). Hugging Face float32 eager: max absolute logit difference 3.98159027e-05 at vocab index 45377, greedy 32 of 32. GPU versus CPU: max absolute logit difference 0.0142903328 at vocab index 42960, greedy 32 of 32. No tok/s from that card is recorded here.

`MoEStagingBuffer` calls `cuInit`, `cuDeviceGet`, and `cuCtxCreate` before any block registers memory, then `cuCtxSetCurrent` on the thread that is about to call `cuMemHostRegister`. `cuMemHostRegister` returns CUDA error 201 when that thread has no current context. The copy stream is created in that same context. The coordinator does not create a second one, and it calls `cuCtxSetCurrent` again on the GPU loop after each await because the current context is per thread. Dispose destroys the stream first, frees the device allocations, then `cuCtxDestroy`s that one context. The Qwen model still uses the primary context. This staging context is separate, so destroying it does not release the model's.

## Next

A real ternary format and MoE streaming are still open. The GPU path above is the Qwen2.5-0.5B forward, not expert paging. Sharding experiments for Qwen3-30B-A3B live on `local-wip/qwen3-moe-squasher` (`split_qwen3_moe.py`) and are not wired into `Qwen2Model`. A separate private C/Vulkan ternary engine is a later source of kernels, not a dependency of this tree.
