# Fractal-BLT Development Roadmap

**Last Updated:** December 6, 2026  
**Status:** Pre-launch — building toward v1.0  
**Branch:** master (tracking milestones)

---

## Executive Summary

Fractal-BLT aims to deliver a **zero-allocation .NET NativeAOT runtime** for streaming MoE model weights from NVMe to GPU over PCIe. This roadmap charts an honest path from the current state (a CPU-only Qwen2.5-0.5B inference prototype in PR #1) to a launch-ready v1.0 that can credibly back its headline claims with working code, reproducible benchmarks, and transparent documentation.

### Current State (December 2026)

**What is real:**
- Float32 CPU decoder for Qwen2.5-0.5B-Instruct (~1300 LOC in `FractalInfer/`)
- BPE tokenizer, safetensors parser, RMSNorm, NeoX RoPE, GQA with KV cache, SwiGLU
- Test infrastructure comparing C# output vs HuggingFace transformers
- ~15 tok/s decode on 4 vCPUs (Intel Xeon, AVX-512 build)
- NativeAOT publish pipeline (though targeting non-existent .NET 10)

**What is stub/incomplete:**
- FractalServe `/v1/chat/completions` returns 501 (scripted response with opt-in flag)
- No GPU inference path (only startup CUDA calls)
- No real ternary quantization (ModelHarvester deletes source file, doesn't implement 1.58-bit)
- No expert paging (ModelSwapRouter has PTX string, copies bytes, doesn't page experts)
- HNSW graph never builds edges
- HiveMind/SpeculativeDecoder are concept stubs
- LlamaTransformer has empty QKV/attention implementations

**Critical blockers for external credibility:**
1. **Non-existent .NET version**: All projects target `net10.0`; .NET 10 isn't released. CI fails at setup.
2. **Committed binaries**: 149 MB of release ZIPs in repo root (GitHub anti-pattern).
3. **Overclaims in docs**: "2.4µs AVX2 SIMD Retrieval," "TMA GPUDirect Weight Streaming," "1.58-Bit Ternary Quantization" described as working features when code is stub.
4. **No working GPU path**: Despite headline claim about "NVMe to GPU over PCIe," current code is CPU-only.
5. **Missing basic repo hygiene**: No PR templates, no issue templates, no CI badges, no actual benchmark comparisons in README.

---

## Why Projects Go Viral: Lessons from llama.cpp, Ollama, llama2.c

**Research findings** (web search, Dec 2026):

1. **llama.cpp** (100k+ stars):
   - Made LLMs run on **consumer hardware** (RPi, old GPUs, laptops)
   - **Single binary**, easy deployment
   - **Aggressive quantization** (GGUF 2–8 bit) fit big models in small RAM
   - CPU/GPU flexibility, works without expensive hardware
   - **Reproducible, honest benchmarks** vs ONNX/PyTorch
   - Became the **de facto standard** (GGUF format adoption across ecosystem)

2. **Ollama** (189k+ stars, $65M funding):
   - Wrapper over llama.cpp with **zero-friction UX**: `ollama pull`, `ollama run`
   - **Docker-like mental model** everyone understood instantly
   - Curated model registry, Modelfiles for shareability
   - OpenAI-compatible API (existing tools work unchanged)
   - **Solved distribution**, not inference (but that was enough)

3. **llama2.c** (20.5k stars):
   - **700 lines of pure C**, deliberately minimal and hackable
   - Educational: people learn by reading it
   - Proof that micro-LLMs (100M–1B) have strong domain performance
   - Weekend project that taught fundamentals

4. **.NET inference engines** (TensorSharp, dotLLM, LLamaSharp):
   - LLamaSharp wins by wrapping llama.cpp (safe, proven)
   - dotLLM (pure C#) is 0.66–0.88× llama.cpp decode, 2–5× slower prefill
   - TensorSharp shows promise on multi-GPU MoE, but workload-specific
   - **No .NET engine has gone viral** — C/C++ still dominates local inference

### Fractal-BLT's Credible Unique Angle

**".NET NativeAOT MoE streaming runtime for Blackwell-class GPUs with NVMe expert offload."**

- **Target user**: .NET shops that want private, on-prem MoE inference without Python stack
- **Unique tech**: Zero-allocation C#, NVMe→VRAM streaming for 30B+ MoE on 16GB RTX 5070 Ti
- **Comparable to**: llama.cpp (inference) + Ollama (distribution) but for .NET ecosystem
- **Not trying to replace**: llama.cpp on CPU (it's faster), Python serving stacks (they're mature)
- **Niche**: Organizations that chose .NET, need air-gapped inference, run Blackwell/NVMe

**Why this could work:**
- .NET has 5M+ developers who prefer not switching to Python/C++
- Blackwell generation (RTX 50-series) is brand new (Q4 2026 launch)
- MoE models (Qwen3, Mixtral, DeepSeek) are production-ready and need efficient serving
- NVMe expert swapping is under-explored (papers exist, few implementations)

**Why this could fail:**
- Needs to prove competitive performance vs llama.cpp/vLLM on GPU
- .NET ecosystem already has LLamaSharp (which wraps llama.cpp)
- Building from scratch vs wrapping is high-risk, high-effort
- Overclaiming early kills trust (HN/Reddit will roast vapourware)

---

## Launch Readiness Definition of Done

A **launch-ready v1.0** must:

1. ✅ **Build on standard tooling** (released .NET SDK, no fiction)
2. ✅ **Run one model end-to-end** on GPU with NVMe expert streaming
3. ✅ **Publish honest benchmarks** vs llama.cpp on same hardware (RTX 5070 Ti)
4. ✅ **Document what's real** vs future work (no overclaims)
5. ✅ **Ship binary release** (GitHub Releases, not committed ZIPs)
6. ✅ **One-command quickstart** that runs in <5 minutes
7. ✅ **Demo GIF/video** showing real inference (not scripted output)
8. ✅ **Working CI** with test status badge in README
9. ✅ **Issue/PR templates** + CONTRIBUTING guide
10. ✅ **GitHub Pages site** matches actual capabilities

---

## Milestone Plan

### Milestone 0: Repository Hygiene & Build Health (1–2 weeks)
**Goal:** Fix critical blockers so external contributors can build and test.

**Tasks:**
1. **Fix .NET version**:
   - Change all `.csproj` from `net10.0` to `net9.0` (latest released)
   - Update CI workflow to use `dotnet-version: "9.0.x"`
   - Verify build passes on GitHub Actions
2. **Remove committed binaries**:
   - Delete `Fractal-BLT-*-v1.1.0.zip` files from repo root
   - Add `*.zip` to `.gitignore`
   - Use GitHub Releases for future binaries
3. **Add CI status badge** to README
4. **Create PR/issue templates**:
   - `.github/PULL_REQUEST_TEMPLATE.md`
   - `.github/ISSUE_TEMPLATE/bug_report.md`
   - `.github/ISSUE_TEMPLATE/feature_request.md`
5. **Update README**:
   - Remove claims about working features that are stubs
   - Add "Project Status" section: "Currently in development. CPU inference working, GPU path under construction."
   - Remove "2.4µs SIMD" and "TMA GPUDirect" from headline (move to future goals)
6. **Update docs to match reality**:
   - `docs/index.md`: mark experimental features clearly
   - `docs/ARCHITECTURE.md`: label stubs

**Definition of Done:**
- ✅ CI passes on master and PR branches
- ✅ `dotnet build` and `dotnet test` work with .NET 9 SDK
- ✅ No committed binaries in repo
- ✅ README accurately describes current capabilities
- ✅ At least 3 external users can clone, build, and run tests without help

**Reproducible Benchmark:**
```bash
# On Ubuntu 24.04 with .NET 9 SDK:
git clone https://github.com/Ctrl-Alt-Haze/Fractal-BLT.git
cd Fractal-BLT
dotnet test --logger "console;verbosity=normal"
# Expected: All tests pass (or skip gracefully if model not downloaded)
```

---

### Milestone 1: Merge PR #1 & Establish CPU Baseline (Immediate)
**Goal:** Get the working CPU Qwen2.5 implementation into master as a known-good baseline.

**Tasks:**
1. Review PR #1 for merge:
   - Verify claims: logit parity test, 15 tok/s decode benchmark
   - Fix any trivial issues (e.g., .NET version if Milestone 0 not done first)
   - Ensure tests are runnable (download script works, dependencies clear)
2. Merge PR #1 to master
3. Tag release `v0.1.0-cpu-baseline`:
   - Publish NativeAOT binaries for linux-x64, win-x64 to GitHub Releases
   - Include `README-RELEASE.md` with quickstart instructions
4. Update GitHub Pages with CPU-only status

**Definition of Done:**
- ✅ PR #1 merged to master
- ✅ Release binaries available via GitHub Releases (not committed)
- ✅ CPU inference benchmark reproducible by external users
- ✅ At least one external user confirms they ran `fractal-infer generate` successfully

**Reproducible Benchmark:**
```bash
# On 4-core x86-64 CPU:
./fractal-infer bench --model models/Qwen2.5-0.5B-Instruct \
  --raw --prompt "The capital of France is" \
  --prefill-tokens 128 --max-new-tokens 32 --context 512
# Expected output: Prefill ~80+ tok/s, Decode ~14+ tok/s (AVX2 build)
# Compare to llama.cpp with same model on same CPU
```

---

### Milestone 2: CUDA Qwen2.5 Inference (3–4 weeks)
**Goal:** Implement GPU inference path for the same Qwen2.5-0.5B model (no MoE yet).

**Tasks:**
1. Create `FractalInfer.Cuda` project:
   - CUDA Driver API P/Invoke wrappers
   - Float16 GEMM kernels (via cuBLAS or custom PTX)
   - Device memory management (cudaMalloc/cudaMemcpy)
   - KV cache on GPU
2. Implement `Qwen2Model.ForwardGpu()`:
   - Upload embeddings to VRAM
   - Run transformer layers on GPU
   - Return logits to CPU for sampling
3. Add `--device cuda` flag to `fractal-infer` CLI
4. Write GPU parity test:
   - Compare GPU logits vs CPU logits (tolerance 1e-3)
   - Ensure greedy tokens match
5. Benchmark on RTX 5070 Ti:
   - Measure prefill/decode tok/s
   - Compare vs llama.cpp CUDA build
6. Document GPU setup requirements (CUDA version, driver)

**Definition of Done:**
- ✅ `fractal-infer generate --device cuda` runs Qwen2.5-0.5B on GPU
- ✅ GPU logits match CPU logits within 1e-3
- ✅ Benchmark table: Fractal-BLT vs llama.cpp on RTX 5070 Ti (same model, BF16/F16)
- ✅ Performance within 0.7–1.0× of llama.cpp (acceptable for v1)

**Reproducible Benchmark:**
```bash
# On RTX 5070 Ti (16 GB VRAM):
./fractal-infer bench --model models/Qwen2.5-0.5B-Instruct \
  --device cuda --prompt "The capital of France is" \
  --prefill-tokens 512 --max-new-tokens 128 --context 2048
# Expected: Prefill >500 tok/s, Decode >50 tok/s (depends on GEMM optimization)
# Document actual numbers vs llama.cpp in release notes
```

---

### Milestone 3: MoE Support & Expert Paging Prototype (4–6 weeks)
**Goal:** Load a small MoE model (e.g., Qwen3-14B-A2.5B) with expert swapping from NVMe.

**Tasks:**
1. Implement MoE architecture:
   - Router layer (pick top-K experts)
   - Expert loading from disk (mmap or async I/O)
   - Expert cache (keep N experts in VRAM, LRU eviction)
2. Create `ModelSwapRouter`:
   - Load expert weights from NVMe on-demand
   - Implement simple caching strategy (LRU or static assignment)
   - Measure expert swap latency (should be <100ms per expert)
3. Test on Qwen3-14B-A2.5B:
   - 2 active experts per token, ~40 total experts
   - Fit 4–8 experts in VRAM, page rest from NVMe
4. Benchmark inference with expert swapping:
   - Measure effective tok/s with cold/warm expert cache
   - Document memory/disk I/O requirements
5. Compare to loading full model in VRAM (if fits)

**Definition of Done:**
- ✅ MoE model (Qwen3-14B-A2.5B or similar) runs on RTX 5070 Ti (16 GB VRAM)
- ✅ Expert paging from NVMe works (not all experts in VRAM)
- ✅ Measured expert swap overhead <100ms
- ✅ Effective inference speed documented (tok/s with paging)
- ✅ Comparison vs full VRAM load (if applicable) or llama.cpp CPU offload

**Reproducible Benchmark:**
```bash
# On RTX 5070 Ti + NVMe SSD:
./fractal-infer bench --model models/Qwen3-14B-A2.5B \
  --device cuda --expert-cache-size 8 --expert-storage nvme \
  --prompt "Explain quantum computing" --max-new-tokens 256
# Expected: Effective 20–40 tok/s with expert swapping
# Document: expert cache hit rate, swap latency, VRAM usage
```

---

### Milestone 4: Quantization & Memory Optimization (3–4 weeks)
**Goal:** Implement real quantization (start with 8-bit or 4-bit, NOT 1.58-bit ternary initially).

**Tasks:**
1. Implement INT8 quantization:
   - Per-tensor or per-channel scales
   - Quantize/dequantize on GPU during forward pass
   - Test parity with float16 (acceptable degradation <1% perplexity)
2. Implement INT4 quantization (optional for v1):
   - Use same approach as GGUF Q4_K_M
   - Test on Qwen2.5-0.5B first, then MoE model
3. Benchmark quantized inference:
   - Measure memory savings (expect ~4× for INT8, ~8× for INT4)
   - Measure speed impact (may be slower on GPU without optimized kernels)
4. Update README with quantization support

**Definition of Done:**
- ✅ INT8 quantization working for at least one model
- ✅ Quantized model fits in less memory (measured)
- ✅ Parity test shows <1% perplexity degradation vs float16
- ✅ Benchmark table includes quantized variants

**Reproducible Benchmark:**
```bash
# Quantize model:
./fractal-quantize --model models/Qwen2.5-0.5B-Instruct \
  --output models/Qwen2.5-0.5B-Instruct-int8 --format int8

# Run quantized:
./fractal-infer generate --model models/Qwen2.5-0.5B-Instruct-int8 \
  --device cuda --prompt "Tell me a story"
# Expected: Comparable output quality, 4× less VRAM usage
```

---

### Milestone 5: HTTP API Server (2–3 weeks)
**Goal:** Make FractalServe a real OpenAI-compatible inference server (replace stub).

**Tasks:**
1. Implement `/v1/chat/completions`:
   - Load model in background on startup
   - Queue/process requests (single concurrent user for v1)
   - Stream SSE responses (real tokens, not scripted)
   - Support temperature, max_tokens, stop sequences
2. Add `/v1/models` endpoint (list loaded model)
3. Add health check endpoint
4. Document API usage (curl examples, OpenAI SDK compatibility)
5. Write integration test (send HTTP request, verify response)

**Definition of Done:**
- ✅ `FractalServe` runs inference via HTTP API
- ✅ OpenAI SDK can connect and generate text
- ✅ At least one external user confirms API works with their client
- ✅ No more 501 responses (unless model not loaded)

**Reproducible Benchmark:**
```bash
# Start server:
./FractalServe --model models/Qwen2.5-0.5B-Instruct --device cuda

# Test with curl:
curl http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5","messages":[{"role":"user","content":"Hello"}]}'
# Expected: JSON response with generated text
```

---

### Milestone 6: Launch Preparation (2 weeks)
**Goal:** Polish for public announcement (HN, r/LocalLLaMA, X).

**Tasks:**
1. Create demo GIF/video:
   - Show one-command install/run
   - Show live inference (terminal or API)
   - Upload to README (not committed binary, link to GitHub release asset)
2. Write comprehensive README:
   - Clear "What is this?" section
   - Honest performance comparison table vs llama.cpp
   - Installation instructions (one-command if possible)
   - Quickstart example (<5 min to first inference)
   - Roadmap link
   - Limitations section (what's NOT ready)
3. Prepare benchmarks:
   - Run full benchmark suite on target hardware
   - Document hardware specs, OS, driver versions
   - Include comparison vs llama.cpp (same hardware, same model)
   - Include comparison vs Python stacks (optional, nice-to-have)
4. Update GitHub Pages site:
   - Match README content
   - Add benchmark page
   - Add architecture diagrams (future work vs current state)
5. Prepare announcement posts:
   - HN: "Fractal-BLT: MoE inference in .NET with NVMe expert streaming"
   - Reddit r/LocalLLaMA: Focus on NVMe paging for 16 GB GPUs
   - X: Short demo clip + link
6. Set up monitoring/analytics (GitHub stars, issues, forks)

**Definition of Done:**
- ✅ Demo GIF loads in README (<5 MB)
- ✅ Benchmark table complete and reproducible
- ✅ At least 5 external beta testers confirm quickstart works
- ✅ Announcement posts drafted (not published until v1 tagged)

---

## v1.0 Launch Checklist

Before publishing announcements:

- [ ] All milestone 0–6 tasks complete
- [ ] CI passing on master
- [ ] Release v1.0.0 tagged with binaries
- [ ] README honest and accurate (no overclaims)
- [ ] Benchmark table vs llama.cpp published
- [ ] Demo GIF/video working
- [ ] At least 10 external users successfully ran inference
- [ ] GitHub Pages site updated
- [ ] Issue/PR templates in place
- [ ] CONTRIBUTING.md reviewed
- [ ] Security.md reviewed
- [ ] License verified (MIT, all deps compatible)
- [ ] No critical bugs open (severity: blocker)
- [ ] Maintainer availability for 48 hours post-launch (respond to issues/questions)

**Post-launch monitoring:**
- Track GitHub stars, forks, issues (goal: 100 stars in first week)
- Respond to issues within 24 hours
- Monitor HN/Reddit discussion (address technical questions)
- Document feedback for v1.1 roadmap

---

## Post-Launch Roadmap (v1.1+)

**After v1.0 is live and stable:**

1. **Performance optimization**:
   - Custom CUDA kernels (reduce cuBLAS overhead)
   - Flash Attention implementation
   - Speculative decoding (draft model + verification)
2. **More models**:
   - Llama 3, Mistral, Mixtral, DeepSeek
   - Larger MoEs (60B+ on 16 GB VRAM)
3. **Ternary quantization** (1.58-bit):
   - Research implementation (papers: BitNet, TernaryBERT)
   - Prototype on small model
   - Measure quality vs INT4/INT8
4. **Advanced features**:
   - Multi-request batching
   - Multi-GPU inference
   - Tensor parallelism
   - GGUF format support (import llama.cpp models)
5. **Ecosystem**:
   - NuGet packages (FractalInfer.Core, FractalInfer.Cuda)
   - LangChain.NET integration
   - Semantic Kernel plugin
6. **Cloud deployment**:
   - Docker images
   - Kubernetes manifests
   - Azure/AWS deployment guides

---

## Risks & Mitigation

| Risk | Impact | Mitigation |
|------|--------|-----------|
| .NET inference slower than llama.cpp | High | Manage expectations, focus on .NET ecosystem niche |
| NVMe expert swapping too slow | High | Prototype early (Milestone 3), have fallback (CPU offload) |
| CUDA kernel development complex | Medium | Start with cuBLAS, optimize later |
| Small initial user base (.NET niche) | Medium | Target enterprise .NET shops, not consumer users |
| Competition from LLamaSharp | Medium | Differentiate on MoE + NVMe, not general CPU inference |
| Maintainer burnout (ADHD) | Medium | Break milestones into small tasks, celebrate wins, ask for contributors |

---

## Contributor Guidelines

(This section to be expanded in CONTRIBUTING.md)

**Current priorities for external contributors:**
1. Help test Milestone 0 fixes (verify build on your machine)
2. Benchmark on different hardware (AMD GPUs, ARM CPUs)
3. Improve documentation (typos, clarity, examples)
4. Report bugs with reproducible steps
5. Suggest models to prioritize

**Not accepting PRs for:**
- Speculative features not on roadmap
- Rewrites of core inference (unless benchmarked faster)
- Dependency changes without justification

---

## Colourblind-Safe Visual Guidelines

All charts, graphs, and status indicators must follow these rules:
- ✅ **Use patterns + labels**, not color alone
- ✅ **Acceptable palettes**: Blue/Orange, Blue/Yellow, Blue/Grey
- ❌ **Never use**: Red/Green only (10% of males are red-green colourblind)
- ✅ **Status indicators**: Use text labels ("Pass"/"Fail") + symbols (✓/✗)
- ✅ **Benchmark charts**: Use line styles (solid/dashed) + markers (circle/square)

**Example good benchmark chart:**
```
Fractal-BLT (●─●─●)  vs  llama.cpp (■---■---■)
Prefill tok/s:  450 (●)  vs  520 (■)
Decode tok/s:    42 (●)  vs   48 (■)
```

---

## Appendix: Research Notes

### Why llama.cpp succeeded:
- Single binary, easy deployment
- Runs on consumer hardware (RPi, old GPUs, laptops)
- Aggressive quantization (2–8 bit GGUF)
- Became de facto standard (GGUF format adoption)
- Reproducible, honest benchmarks

### Why Ollama succeeded:
- Zero-friction UX: `ollama pull`, `ollama run`
- Docker-like mental model
- Curated model registry
- OpenAI-compatible API
- Solved distribution, not inference (wrapper over llama.cpp)

### Why llama2.c succeeded:
- 700 lines of pure C, deliberately minimal
- Educational: people learn by reading it
- Proof that micro-LLMs work

### .NET inference landscape:
- LLamaSharp: Wraps llama.cpp (safest choice)
- dotLLM: Pure C#, 0.66–0.88× llama.cpp decode, 2–5× slower prefill
- TensorSharp: Shows promise on multi-GPU MoE, workload-specific
- **No .NET engine has gone viral** (C/C++ dominates)

### Fractal-BLT's niche:
- .NET shops wanting private MoE inference
- Blackwell-class GPUs (RTX 50-series) + NVMe
- Not trying to replace llama.cpp on CPU
- Target: air-gapped enterprise .NET deployments

---

**Next Steps:** Complete Milestone 0 (repository hygiene) and Milestone 1 (merge PR #1).

**Questions?** Open an issue: `https://github.com/Ctrl-Alt-Haze/Fractal-BLT/issues`
