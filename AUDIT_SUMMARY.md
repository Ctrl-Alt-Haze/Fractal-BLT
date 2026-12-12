# Fractal-BLT audit

**6 December 2026.** Correction of an earlier draft that said .NET 10 does not exist. That was a missing SDK on the audit machine. .NET 10.0.404 installed and built both trees.

## (a) PR #1 verdict

**Merge as-is.** https://github.com/Ctrl-Alt-Haze/Fractal-BLT/pull/1, commit `f75e0be`, branch `cursor/cpu-qwen-forward-7f95`.

No code change is required on that branch before merge. The .NET 10 target is valid. The README on that branch already matches the code.

Evidence, SDK 10.0.404, 4 vCPU Intel Xeon family 6 model 207, AVX-512, no GPU:

- `dotnet build Fractal-BLT.slnx -c Release` on `master` (`10a15cc`): succeeded, 0 warnings, 0 errors.
- Same build on PR #1: succeeded, 0 warnings, 0 errors.
- `master` tests: 10 passed. The CUDA tests return as soon as `libcuda.so` is missing, so they did not exercise a GPU. The CPU smoke test asserts `true`.
- PR #1 tests with no weights: 19 passed, of which the tokenizer golden and the Hugging Face parity test printed `SKIP` and still counted as passed.
- PR #1 with Qwen2.5-0.5B-Instruct downloaded and `FRACTAL_REQUIRE_HF_PARITY=1`: tokenizer goldens matched. Max abs logit difference **4.43458557e-5** at index 82956 (C# 6.38668203, HF 6.38672638). Greedy match **32/32**. Continuation starts `Paris. It is the largest city in Europe`. Those are the numbers in the PR description.
- NativeAOT `linux-x64` publish (`IlcInstructionSet=native`, warnings as errors) succeeded. Bench, weights resident, 128 prefill tokens, 32 decode steps: prefill **114.4 tok/s**, decode **18.3 tok/s**, `simd=avx512`. The JIT build on the same command was 106.4 / 18.8. The PR's "~15 tok/s decode" is the same class of result, from a slightly slower earlier run. The AVX2 (`x86-64-v3`) and Windows publishes were not re-run.
- GitHub Actions run 43536678508 failed because the account is locked for billing. The jobs never started. That is not a compile failure, and it is not evidence against the PR.

`FractalChat`, `FractalCore`, and `FractalBLT.SDK` are outside the solution. They build. `FractalChat` warns CA2024.

## (b) Revised top 5

1. **The public face is a finished product the code is not.** `master` README, https://ctrl-alt-haze.github.io/Fractal-BLT/ (`docs/index.html`, a CLI simulator, plus Q&A that states a 116 MB / 34 ms GPUDirect transfer and a complete Llama transformer), release [v2.0.0](https://github.com/Ctrl-Alt-Haze/Fractal-BLT/releases/tag/v2.0.0), and release [v1.1.0](https://github.com/Ctrl-Alt-Haze/Fractal-BLT/releases/tag/v1.1.0) ("all simulated outputs have been removed"). PR #1 fixes the README only.

2. **The headline is unimplemented.** No GPU forward pass, no expert paging, no real 1.58-bit quantizer. The only running model is float32 Qwen2.5-0.5B on CPU, on the unmerged branch.

3. **149 MB of stub-server zips are in git, and the release tags point at them.** `Fractal-BLT-{linux-x64,osx-arm64,osx-x64,win-x64}-v1.1.0.zip` sum to 149,042,379 bytes. The linux archive contains `FractalServe` from 7 September 2026. The same files are the v1.1.0 release assets. Deleting them at the tip leaves them in history.

4. **Tests and the chat route can succeed without doing the work.** CUDA tests return early and pass. The parity test skips and passes when the checkpoint is absent. `master`'s `/v1/chat/completions` answers from a keyword list. `SquashToTernary` deletes its input.

5. **CI has never run the new workflow, and there is no contribution scaffolding.** Actions is billing-locked. `master` has no build workflow. No issue template, no PR template. `CONTRIBUTING.md` requires a 10.06 MB footprint that was not measured on a model.

License is Apache-2.0 (`LICENSE`, confirmed by the GitHub license API). An earlier draft said MIT.

## (c) First three milestones

1. **Merge PR #1.** It is a real Qwen2.5 CPU decoder, the tests above pass, and its README tells the truth. Leave the target framework at `net10.0`. Tag it as a CPU-only release (the existing v1 and v2 tags already overclaim; do not reuse them).

2. **Take down the fake public surface.** Replace the Pages simulator, put a correction on the v1.1.0 and v2.0.0 release notes, delete the four zips from the tip, and restore GitHub Actions billing so the workflow can actually run.

3. **Run the same 0.5B model on the RTX 5070 Ti and publish the tok/s next to llama.cpp on that card.** No mixture-of-experts and no ternary format in this step. The CUDA driver P/Invoke is already in `FractalBridge`; the missing piece is a forward pass and a table of measured numbers.

Detail, commands, and the later milestones (NVMe expert paging, a real quant format, a real HTTP server, the launch post) are in `docs/ROADMAP.md`.

## (d) Unique angle

A .NET 10 NativeAOT runtime that pages mixture-of-experts weights from NVMe onto a 16 GB RTX 5070 Ti, so a .NET app can run a model that does not fit in that GPU. Today the repo can only claim a float32 CPU decoder for Qwen2.5-0.5B whose logits match Hugging Face. llama.cpp and LLamaSharp already cover ordinary .NET and CPU inference; this angle is the paging, and it is still ahead of the code.
