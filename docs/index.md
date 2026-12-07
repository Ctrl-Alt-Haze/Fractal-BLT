---
layout: default
title: Fractal-BLT
permalink: /notes/
---

# Fractal-BLT

A float32 CPU decoder for Qwen2.5-0.5B-Instruct, written in C# on .NET 10. The site home page is `index.html`.

On 6 December 2026, one NativeAOT run on a 4-vCPU Intel Xeon (family 6, model 207, AVX-512, no GPU) matched Hugging Face float32 eager logits to 4.43458557e-5 and decoded at 18.3 tok/s (prefill 114.4 tok/s). Prompt: `The capital of France is`.

GPU logits were checked on an RTX 5070 Ti on 7 December 2026 (driver 621.40, CUDA Toolkit 13.0, .NET 10.0.401), on the separate-GEMM path: GPU versus CPU max absolute logit difference 0.0142903328, greedy 32 of 32. Fused GEMMs and the CUDA graph have not been re-run on that card. NVMe expert paging and quantisation are still planned. There is no GPU tok/s on this site.

```bash
bash scripts/quickstart.sh
```

## In the tree

1. **Qwen2 CPU runtime.** Safetensors in, BPE, RMSNorm, RoPE, grouped-query attention, SwiGLU, greedy or temperature sampling.
2. **GPU Qwen2 path.** CUDA driver API, NVRTC kernels, cuBLAS fp16 GEMM. Logits checked on an RTX 5070 Ti. Speeds are not published. See [BENCHMARK.md](BENCHMARK.md).
3. **Stubs.** HTTP chat (501), HNSW without edges, the threshold packer, the byte-copy router, the scripted hive and draft decoder.

## Guides

- [Getting Started](GETTING_STARTED.md)
- [Benchmark](BENCHMARK.md) is the Windows steps for a GPU run. Speeds there are pending until that PC runs it.
- [Architecture](ARCHITECTURE.md)
- [Agentic Configuration](agents.md) is a design sketch, not a running system.
