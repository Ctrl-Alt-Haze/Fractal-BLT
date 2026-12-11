---
layout: default
title: Fractal-BLT
permalink: /notes/
---

# Fractal-BLT

A float32 CPU decoder for Qwen2.5-0.5B-Instruct, written in C# on .NET 10. The site home page is `index.html`.

On 6 December 2026, one NativeAOT run on a 4-vCPU Intel Xeon (family 6, model 207, AVX-512, no GPU) matched Hugging Face float32 eager logits to 4.43458557e-5 and decoded at 18.3 tok/s (prefill 114.4 tok/s). Prompt: `The capital of France is`.

Commit `e48cdc7` was measured on 11 December 2026 on an NVIDIA A100-SXM4-40GB (Colab, Ubuntu 24.04.5 LTS, driver 580.82.07, CUDA Toolkit 13.0, .NET 10.0.405). Median of 5 runs, 2 warmups, 128 prefill / 32 decode, CUDA graph: prompt 21,532.1 tok/s (21,515.1–21,616.1), decode 335.28 tok/s (334.89–335.372), time to first token 0.0059446 s, `cuMemAlloc` 1,294,078,596 bytes. GPU versus CPU max absolute logit difference 0.0116715431, greedy 32 of 32. The RTX 5070 Ti logit check from 7 December 2026 (max abs 0.0142903328, separate-GEMM path) has no median speed yet. llama.cpp was not run on the A100. NVMe expert paging and quantisation are still planned.

```bash
bash scripts/quickstart.sh
```

## In the tree

1. **Qwen2 CPU runtime.** Safetensors in, BPE, RMSNorm, RoPE, grouped-query attention, SwiGLU, greedy or temperature sampling.
2. **GPU Qwen2 path.** CUDA driver API, NVRTC kernels, cuBLAS fp16 GEMM. A100 medians are in [BENCHMARK.md](BENCHMARK.md). The RTX 5070 Ti speed and llama.cpp on the A100 are still pending.
3. **Stubs.** HTTP chat (501), HNSW without edges, the threshold packer, the byte-copy router, the scripted hive and draft decoder.

## Guides

- [Getting Started](GETTING_STARTED.md)
- [Benchmark](BENCHMARK.md) has the A100 medians and the Windows steps for another GPU. The RTX 5070 Ti median and llama.cpp on the A100 are pending.
- [Architecture](ARCHITECTURE.md)
- [Agentic Configuration](agents.md) is a design sketch, not a running system.
