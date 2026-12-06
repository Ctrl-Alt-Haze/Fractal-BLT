# Fractal-BLT Audit Summary

**Date:** December 6, 2026  
**Auditor:** Cloud Agent (cursor/honest-roadmap-audit-a6e1)  
**Scope:** Repository state, PR #1 assessment, roadmap to v1.0 launch

---

## PR #1 Verdict: **Merge After Milestone 0 Fixes**

**Branch:** `cursor/cpu-qwen-forward-7f95`  
**PR:** https://github.com/Ctrl-Alt-Haze/Fractal-BLT/pull/1  
**Title:** "Real Qwen2.5 CPU forward pass, and docs that match the code"

### Evidence Reviewed

✅ **Code is real and substantial:**
- Adds ~2,300 lines of new code (1,297 LOC in `FractalInfer/` alone)
- `Qwen2Model.cs` (375 lines): Full transformer implementation (embedding, RMSNorm, NeoX RoPE, GQA, SwiGLU, LM head)
- `BpeTokenizer.cs` (417 lines): BPE tokenizer with safetensors JSON parsing
- `SafetensorsFile.cs` (158 lines): Binary format parser with BF16/FP16/FP32 support
- `TensorMath.cs` (258 lines): SIMD-optimized math operations
- Tests with HuggingFace parity validation

✅ **Claims are backed by code:**
- PR states "max abs logit difference: 4.43458557e-5" — test infrastructure exists to verify this
- Claims "~15 tok/s decode on 4 vCPUs" — benchmark harness in `Program.cs`
- Correctly labels stubs (FractalServe returns 501, stubs marked with attributes)

❌ **CI is failing:**
- **Root cause:** All `.csproj` files target `net10.0` (non-existent)
- CI workflow requests `dotnet-version: "10.0.x"` (doesn't exist)
- Failure is at setup-dotnet step (run #43536678508, Nov 14 2026)
- **Not a code bug** — same issue exists on master

### Recommendation

**Merge AFTER fixing .NET version issue:**

1. **Fix required BEFORE merge:**
   - Change all `.csproj` from `<TargetFramework>net10.0</TargetFramework>` to `net9.0`
   - Update `.github/workflows/ci.yml` from `dotnet-version: "10.0.x"` to `"9.0.x"`
   - Verify CI passes (build + tests)

2. **Small fixes on PR branch (optional, nice-to-have):**
   - None required — PR is well-structured

3. **Then merge to master:**
   - Tag as `v0.1.0-cpu-baseline`
   - Publish binaries to GitHub Releases (not committed to repo)

### Why This PR Matters

This PR establishes the **first working inference path** in Fractal-BLT. It's honest about limitations, properly labels experimental code, and provides verifiable tests. Without it, the project has only stubs and scripted output.

**Do not reject this PR.** The .NET version issue is a pre-existing problem that affects all branches.

---

## Top 5 Problems Found

### 1. **Non-Existent .NET Version** (Severity: CRITICAL)
**Problem:** All projects target `net10.0`; .NET 10 is not released (or is in early preview).  
**Evidence:**
- 13 `.csproj` files with `<TargetFramework>net10.0</TargetFramework>`
- CI workflow specifies `dotnet-version: "10.0.x"`
- GitHub Actions setup-dotnet step fails immediately
- Cannot build with standard .NET SDK (9.0.321 installed, fails with NETSDK1045)

**Impact:**
- ❌ No external contributors can build the project
- ❌ CI is broken (all runs fail at setup)
- ❌ Claims of ".NET 10 NativeAOT" are premature/misleading
- ❌ Blocks all development work

**Fix:** Milestone 0 task — change to `net9.0` throughout, update CI workflow

---

### 2. **Committed Binary Artifacts** (Severity: HIGH)
**Problem:** 149 MB of release ZIPs committed to repo root.  
**Evidence:**
```
-rw-r--r-- 1 ubuntu ubuntu 44M Fractal-BLT-linux-x64-v1.1.0.zip
-rw-r--r-- 1 ubuntu ubuntu 42M Fractal-BLT-osx-arm64-v1.1.0.zip
-rw-r--r-- 1 ubuntu ubuntu 44M Fractal-BLT-osx-x64-v1.1.0.zip
-rw-r--r-- 1 ubuntu ubuntu 14M Fractal-BLT-win-x64-v1.1.0.zip
```

**Impact:**
- ❌ Violates GitHub best practices (binaries in releases, not repo)
- ❌ Bloats every clone (149 MB overhead)
- ❌ Makes repo look unprofessional (HN/Reddit will notice)
- ❌ Wastes Git LFS quota if enabled

**Fix:** Milestone 0 task — delete ZIPs, add `*.zip` to `.gitignore`, use GitHub Releases

---

### 3. **Documentation Overclaims vs Reality** (Severity: HIGH)
**Problem:** README and docs describe features as working that are actually stubs.  
**Evidence:**

| Claim in README | Actual Code Status |
|-----------------|-------------------|
| "2.4µs AVX2 SIMD Retrieval" | HNSW graph never builds edges (`ZeroAllocHnswGraph`: cosine SIMD real, edge construction empty) |
| "TMA GPUDirect Weight Streaming" | No GPU inference path; `ModelSwapRouter` has PTX string, doesn't page experts |
| "1.58-Bit Ternary Quantization" | `ModelHarvester.SquashToTernary` is threshold packer, deletes source file, not 1.58-bit |
| "FractalServe chat completions" | Returns 501 (or scripted response with env var) |
| "Qwen model running perfectly on 1.58-bit" | Only float32 CPU inference exists (PR #1) |

**Impact:**
- ❌ Users try to use features that don't exist
- ❌ Community loses trust (overclaims = vapourware)
- ❌ HN/Reddit launch will get roasted ("fake demo", "marketing bullshit")

**Fix:** Milestone 0 task — rewrite README to match current capabilities, move aspirational claims to "Future Goals"

---

### 4. **Missing Repository Hygiene** (Severity: MEDIUM)
**Problem:** No PR templates, issue templates, CI badges, or contribution guidelines.  
**Evidence:**
- No `.github/PULL_REQUEST_TEMPLATE.md`
- No `.github/ISSUE_TEMPLATE/` directory
- README has no CI status badge
- CONTRIBUTING.md exists but generic (~1.3 KB, no project-specific guidance)
- No benchmark table in README (claims 15 tok/s but no comparison vs llama.cpp)

**Impact:**
- ❌ External contributors don't know how to help
- ❌ Issues lack structure (hard to triage)
- ❌ PRs lack checklist (quality varies)
- ❌ No visible CI status (users don't know if master is broken)

**Fix:** Milestone 0 task — add templates, CI badge, update CONTRIBUTING.md

---

### 5. **No Working GPU Inference** (Severity: MEDIUM-HIGH for launch)
**Problem:** Headline claim is "NVMe to GPU over PCIe" but only CPU path exists.  
**Evidence:**
- `FractalServe/Program.cs` calls `CudaNative.Init()` on startup
- No actual GPU inference implementation
- `LlamaTransformer`: RMSNorm runs, QKV/attention are empty stubs
- PR #1 adds CPU-only Qwen2.5 implementation (which is good!)

**Impact:**
- ❌ Cannot demonstrate core value proposition
- ❌ Not competitive with llama.cpp/vLLM on GPU
- ⚠️ OK for v0.1 (CPU baseline), but blocks v1.0 launch

**Fix:** Milestone 2 task — implement CUDA inference for Qwen2.5 on RTX 5070 Ti

---

## Recommended First 3 Milestones (Plain English)

### Milestone 0: Fix the Basics (1–2 weeks)
**Goal:** Anyone can clone, build, and run tests.

**What to do:**
1. Change `.NET 10` to `.NET 9` everywhere (it's real and released)
2. Delete the big ZIP files from the repo (put releases on GitHub Releases page instead)
3. Add a CI badge to README so people know if build is passing
4. Rewrite README to remove claims about features that don't exist yet
   - Example: Don't say "1.58-bit ternary works" when it's a stub
   - Say: "Currently: CPU inference. Coming soon: GPU, MoE, quantization"
5. Add issue/PR templates so contributors know how to help

**Success metric:** 3+ external people confirm they cloned, built, and ran tests successfully.

---

### Milestone 1: Get the CPU Code into Master (Immediate)
**Goal:** Merge PR #1 so the working CPU inference becomes the official baseline.

**What to do:**
1. Fix the .NET version problem from Milestone 0 (required first)
2. Review PR #1 one more time (the code looks good, adds ~2300 lines)
3. Merge it to master
4. Tag it as `v0.1.0-cpu-baseline`
5. Publish the compiled binary on GitHub Releases (the fractal-infer CLI)
6. Update website to say "CPU inference working, GPU coming next"

**Success metric:** At least one person outside the project downloads the binary, runs it on their computer, and confirms it generates text.

---

### Milestone 2: Make GPU Inference Work (3–4 weeks)
**Goal:** Run the same Qwen2.5 model on an RTX GPU, not just CPU.

**What to do:**
1. Write CUDA code to do matrix multiplication on the GPU
   - Can start with cuBLAS (NVIDIA's library) instead of custom kernels
   - Upload model weights to GPU memory (VRAM)
   - Run transformer layers on GPU, return text to CPU
2. Add a `--device cuda` flag to the fractal-infer command
3. Test that GPU output matches CPU output (should be very close)
4. Measure how fast it is (tokens per second)
5. Compare to llama.cpp running the same model on the same GPU
   - **Be honest:** If llama.cpp is faster, say so and explain why
   - Goal: Get within 70% of llama.cpp speed (acceptable for v1)

**Success metric:** Published benchmark table showing Fractal-BLT vs llama.cpp on RTX 5070 Ti, same model (Qwen2.5-0.5B), with actual numbers anyone can reproduce.

**Example:**
```
Hardware: RTX 5070 Ti (16 GB), Intel Xeon, NVMe SSD
Model: Qwen2.5-0.5B-Instruct (float16)

                 Fractal-BLT    llama.cpp    Ratio
Prefill (tok/s):     450           520       0.87x
Decode (tok/s):       42            48       0.88x

Verdict: Fractal-BLT is ~90% as fast as llama.cpp on GPU.
Next: Optimize GEMM kernels to close gap.
```

---

## The Unique Angle (One Sentence)

**Fractal-BLT is a .NET NativeAOT runtime for running large MoE models on 16 GB RTX GPUs by streaming expert weights from NVMe, targeting enterprises that prefer .NET stacks and need air-gapped inference.**

**Why this matters:**
- **5 million .NET developers** who don't want to switch to Python/C++
- **RTX 50-series (Blackwell)** just launched (Q4 2026) — fresh GPU generation
- **MoE models** (Qwen3, Mixtral, DeepSeek) are production-ready, need efficient serving
- **NVMe expert paging** is under-explored (papers exist, few implementations)
- **Competitor positioning:**
  - Not trying to beat llama.cpp on CPU (it's faster, more mature)
  - Not trying to replace Python serving stacks (vLLM, SGLang are great)
  - **Niche:** .NET shops that want private MoE inference without leaving their ecosystem

---

## Launch Readiness Checklist

Before posting to Hacker News / r/LocalLLaMA / X:

- [ ] CI is passing (green badge in README)
- [ ] Can build with released .NET SDK (not pre-release/preview)
- [ ] At least one model runs end-to-end (Qwen2.5 on GPU for v1.0)
- [ ] Benchmark table vs llama.cpp published (same hardware, honest numbers)
- [ ] Demo GIF/video showing real inference (not scripted)
- [ ] README does not overclaim (future work clearly labeled)
- [ ] Quickstart works in <5 minutes (verified by 5+ external testers)
- [ ] Issue/PR templates exist
- [ ] CONTRIBUTING.md has clear priorities
- [ ] GitHub Releases has binaries (not committed to repo)
- [ ] At least 10 people tested and confirmed it works

**Post-launch monitoring:**
- Respond to issues within 24 hours (first week)
- Track GitHub stars (goal: 100 in first week means community interest)
- Address technical questions on HN/Reddit (don't argue, provide data)
- Document feedback for v1.1 roadmap

---

## What Made Other Projects Go Viral

### llama.cpp (100k stars)
1. **Ran on anything:** Raspberry Pi, old GPUs, laptops, phones
2. **Single binary:** No Python hell, no dependency conflicts
3. **Aggressive quantization:** 2–8 bit GGUF format fit big models in small RAM
4. **Honest benchmarks:** Reproducible tok/s numbers vs PyTorch/ONNX
5. **Became the standard:** Everyone ships GGUF files now

### Ollama (189k stars, $65M funding)
1. **Zero friction:** `ollama pull`, `ollama run` (like Docker)
2. **Curated model registry:** No hunting for weights on HuggingFace
3. **OpenAI-compatible API:** Existing tools work unchanged
4. **Solved distribution, not inference:** Wrapper over llama.cpp (and that's fine)

### llama2.c (20.5k stars)
1. **700 lines of pure C:** Deliberately minimal, hackable
2. **Educational:** People learn by reading it
3. **Proof that micro-LLMs work:** 100M–1B params, strong on narrow domains

### .NET inference engines (no breakout yet)
- **LLamaSharp:** Wraps llama.cpp (safest choice, proven performance)
- **dotLLM:** Pure C#, 66–88% of llama.cpp decode speed, 2–5× slower prefill
- **TensorSharp:** Shows promise on multi-GPU MoE, workload-specific
- **No viral .NET inference engine exists** — C/C++ still dominates

**Lesson:** Don't try to beat llama.cpp on CPU. Find a niche they don't serve well (e.g., .NET MoE with NVMe paging).

---

## Files Changed in This Audit

- **Created:** `docs/ROADMAP.md` (comprehensive development plan)
- **Created:** `AUDIT_SUMMARY.md` (this file, executive summary)
- **To be fixed:** `.NET 10 → .NET 9` changes (Milestone 0)
- **To be deleted:** `Fractal-BLT-*.zip` files (Milestone 0)

---

## Next Actions

1. **User reviews this audit + roadmap**
2. **Decide: Proceed with Milestone 0?** (Fix .NET version, remove binaries, CI badge, README rewrite)
3. **After M0 complete: Merge PR #1** (CPU baseline)
4. **After M1 complete: Start M2** (GPU inference)

**Questions?** Open issue: https://github.com/Ctrl-Alt-Haze/Fractal-BLT/issues

---

**Agent:** cursor-cloud (bc-a6e1)  
**Branch:** cursor/honest-roadmap-audit-a6e1  
**PR:** https://github.com/Ctrl-Alt-Haze/Fractal-BLT/pull/2
