---
layout: default
title: Fractal-BLT
permalink: /notes/
---

# Fractal-BLT

A float32 CPU decoder for Qwen2.5-0.5B-Instruct, written in C# on .NET 10. The site home page is `index.html`.

On 6 December 2026, one NativeAOT run on a 4-vCPU Intel Xeon (family 6, model 207, AVX-512, no GPU) matched Hugging Face float32 eager logits to 4.43458557e-5 and decoded at 18.3 tok/s (prefill 114.4 tok/s). Prompt: `The capital of France is`.

GPU inference, NVMe expert paging, and quantisation are planned. They are not in this tree.

```bash
bash scripts/quickstart.sh
```

## In the tree

1. **Qwen2 CPU runtime.** Safetensors in, BPE, RMSNorm, RoPE, grouped-query attention, SwiGLU, greedy or temperature sampling.
2. **Parsers and P/Invoke.** Safetensors headers, unbuffered opens, CUDA Driver API declarations. Not a GPU model.
3. **Stubs.** HTTP chat (501), HNSW without edges, the threshold packer, the byte-copy router, the scripted hive and draft decoder.

## Guides

- [Getting Started](GETTING_STARTED.md)
- [Architecture](ARCHITECTURE.md)
- [Agentic Configuration](agents.md) is a design sketch, not a running system.
