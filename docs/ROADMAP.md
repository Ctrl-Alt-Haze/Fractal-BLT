# Fractal-BLT roadmap

**Updated:** 6 December 2026, after a local .NET 10 build of `master` and of PR #1 (`f75e0be`).
**Status:** The first real decoder exists on an unmerged branch. The public site and the tagged releases still describe a finished GPU MoE runtime.

This is an ordered list of milestones. Each one has a definition of done and a command someone else can re-run. Nothing below is a claim that a later milestone already works.

## What was actually run

SDK: **.NET 10.0.404** (`dotnet --list-sdks` also showed 9.0.321). .NET 10 is a shipped LTS. An earlier draft of this file said it did not exist. That was wrong: the machine used for the draft only had the 9.0 SDK installed.

Machine: 4 vCPUs, Intel Xeon family 6 model 207, AVX-512, no GPU (`libcuda.so` absent). Same CPU class named in the PR #1 description.

| Tree | Commit | `dotnet build Fractal-BLT.slnx -c Release` | `dotnet test` |
| --- | --- | --- | --- |
| `master` | `10a15cc` | Succeeded. 0 warnings, 0 errors. | 10 passed. The two CUDA tests returned immediately because no driver was present, and the CPU smoke test only asserts `true`. |
| PR #1, no weights | `f75e0be` | Succeeded. 0 warnings, 0 errors. | 19 passed. The tokenizer golden and the Hugging Face parity test printed `SKIP` and still counted as passed. |
| PR #1, weights present, `FRACTAL_REQUIRE_HF_PARITY=1` | `f75e0be` | (already built) | Tokenizer goldens matched. Prefill max abs logit difference **4.43458557e-5** at index 82956 (C# 6.38668203, HF 6.38672638). Greedy decoding matched **32/32** tokens. Text starts `Paris. It is the largest city in Europe`. |

NativeAOT publish of `FractalInfer.Cli` (`linux-x64`, `/p:PublishAot=true`, `/p:IlcInstructionSet=native`, warnings as errors) produced a 2.4 MB ELF. Bench, weights already loaded, prompt `The capital of France is`, 128 prefill tokens, 32 decode steps, context 512:

| Build | Prefill | Decode |
| --- | --- | --- |
| JIT, `dotnet` test host, `simd=avx512`, 4 threads | 128 tokens in 1.203 s, **106.4 tok/s** | 32 forwards in 1.703 s, **18.8 tok/s** |
| NativeAOT, instruction set `native`, `simd=avx512` | 128 tokens in 1.119 s, **114.4 tok/s** | 32 forwards in 1.744 s, **18.3 tok/s** |

PR #1's own table, from an earlier run on this CPU class, was about 15 tok/s decode (15.4 NativeAOT AVX-512, 14.4 for the `x86-64-v3` publish CI is supposed to make). This re-run is faster, not slower. The `x86-64-v3` publish and the Windows publish were not repeated here. There is no GPU number, because this machine has no GPU.

GitHub Actions run 43536678508 (14 November 2026, PR #1) failed in about two seconds. The job annotation is: "The job was not started because your account is locked due to a billing issue." No compile step ran. `master` has no build workflow in the repo. The Pages deploys in October 2026 succeeded.

`FractalChat`, `FractalCore`, and `FractalBLT.SDK` are not in `Fractal-BLT.slnx`. They build on the PR branch. `FractalChat` emits warning CA2024.

## Where the code is

On PR #1, `FractalInfer` is a float32 CPU decoder for Qwen2.5-0.5B-Instruct: safetensors load, BPE, RMSNorm, NeoX RoPE, grouped-query attention, KV cache, SwiGLU, tied LM head, greedy and temperature sampling, and the `fractal-infer` CLI. That branch's README already says this, and it labels the rest as stubs.

Still stubs, on `master` and on PR #1 (the PR says so, and the sources match):

- `FractalServe` `/v1/chat/completions` returns 501 unless `FRACTAL_EXPERIMENTAL_STUB_CHAT=1`, which restores a fixed word list prefixed with `[experimental-stub, not model output]`. On `master` the same route returns that word list with no label.
- `LlamaTransformer`: RMSNorm runs. QKV and attention are empty. The output projection, SwiGLU, and LM head are comments.
- `ModelHarvester.SquashToTernary` is a threshold packer and deletes the source file. It is not 1.58-bit quantization.
- `ModelSwapRouter` holds a PTX string and copies a byte range. It does not page experts.
- `ZeroAllocHnswGraph`: the cosine SIMD path is real. Edges are never built.
- `HiveMindOrchestrator` and `SpeculativeDecoder` drafts are scripted.
- CUDA Driver and cuFile P/Invoke declarations exist. They are not a model runner.

`local-wip/qwen3-moe-squasher` is unmerged. Its splitter shards a full-precision Qwen3-30B-A3B checkpoint. It does not quantize, and that branch's server does not compile on its own. The private C/Vulkan engine in `Ctrl-Alt-Haze/OpureSovereign` was not available here and is not a dependency of this plan.

## The five problems that matter

1. **The public face describes a finished product.** `master`'s README, release `v2.0.0` ("Sovereign Apex", 6 October 2026), and release `v1.1.0` ("End-to-End Physical MoE Forward Pass", "all simulated outputs have been removed") describe TMA GPUDirect streaming, a 2.4 µs HNSW lookup, 1.58-bit quantization, and 30B MoE on a 16 GB RTX 5070 Ti. The live site at https://ctrl-alt-haze.github.io/Fractal-BLT/ is a CLI simulator. One table is marked "ILLUSTRATIVE TARGET". The Q&A is not: it says tests "routinely blast 116 MB ... in precisely 34 milliseconds" and that Phase 18 is a complete Llama transformer. PR #1 rewrites the README and some markdown. It does not replace `docs/index.html`, so merging it does not fix the site.

2. **The headline capability is not implemented.** There is no GPU forward pass, no expert paging, and no real ternary format. The only model that runs is float32 Qwen2.5-0.5B on CPU, and only on the unmerged branch.

3. **Old binaries are in the git tree, and the tags point at the stub server.** Four zips in the repo root total 149,042,379 bytes. The linux zip contains `FractalServe` dated 7 September 2026, not `fractal-infer`. The same four files are the assets of release v1.1.0. Deleting them from the tip does not remove them from history.

4. **Several "passes" do not run the thing they name.** CUDA tests `return` when the driver is missing and still pass. The CPU pipeline smoke test asserts `true`. Without weights, the parity test skips and passes. `master`'s chat route answers from a keyword list. `SquashToTernary` deletes the file it was given.

5. **GitHub Actions has never executed the new CI, and the repo has no contribution scaffolding.** The workflow file on PR #1 asks for `dotnet-version: 10.0.x`, which is a real SDK. The runs died on a billing lock before setup. There are no issue templates and no pull-request template. `CONTRIBUTING.md` tells contributors to preserve a 10.06 MB footprint that was never measured on a model runner.

## What similar projects actually got credit for

Checked against public pages on 6 December 2026. Star counts move. These are the figures those pages showed then, not a promise about today.

- **llama.cpp** (past 100k stars by a March 2026 community post). A small C/C++ runtime, one binary, quantization that fits useful models in ordinary RAM, and numbers other people could re-run. GGUF became a format other projects ship.
- **Ollama** (about 189k stars on its GitHub page). It did not invent the engine. `ollama pull` / `ollama run`, a model list, and an OpenAI-compatible API removed the setup work. A July 2026 secondary write-up attributed a $65M round to that distribution layer.
- **llama2.c** (about 20.5k stars). One short C file that infers a small Llama. People starred it because they could read it.
- **.NET engines.** LLamaSharp wraps llama.cpp. [dotLLM](https://kokosa.dev/blog/2026/dotllm/) is pure C# and, in that author's own CPU table, about 0.66–0.88× llama.cpp on decode and slower on prefill. TensorSharp publishes workload-specific GPU comparisons. None of them is the default way people run a local model.

The pattern that holds: a small thing that runs, a command someone else can copy, and no number the code cannot reproduce. Wrappers win when they remove a step. A second engine wins only when it does something the default engine does not.

## The angle that is still available

A .NET 10 NativeAOT runtime that keeps a large mixture-of-experts model on an RTX 5070 Ti (16 GB) by paging experts from NVMe, for people who want that in-process with the rest of a .NET app.

That sentence is a target. The code today can support only the first half of a smaller sentence: a .NET 10 NativeAOT float32 CPU decoder for Qwen2.5-0.5B that matches Hugging Face eager logits. llama.cpp already covers general CPU and GPU inference, and it is faster and more complete. LLamaSharp already embeds it in .NET. The opening, if the later milestones land, is NVMe expert paging on a 16 GB Blackwell card with the orchestration written in C#, not another CPU decoder.

## Launch bar

v1 is launch-ready when all of these are true:

- [ ] One model runs on the RTX 5070 Ti, and experts that do not fit in 16 GB are read from NVMe during generation.
- [ ] A table on the README compares Fractal-BLT and llama.cpp on that same machine, same model, same prompt lengths. Both commands are written down.
- [ ] README, release notes, and https://ctrl-alt-haze.github.io/Fractal-BLT/ describe only what that tag runs. Charts use labels or patterns, not red-versus-green alone.
- [ ] A new user reaches a generated sentence with one documented command.
- [ ] A short recording shows that command, not the scripted chat route and not the Pages terminal simulator.
- [ ] GitHub Actions runs the test job, including the parity test with weights (`FRACTAL_REQUIRE_HF_PARITY=1`), and the badge is on the README.
- [ ] Binaries are release assets. They are not files in the git tree.
- [ ] Issue templates, a pull-request template, and a CONTRIBUTING page that matches the code.
- [ ] The license stays Apache-2.0, which is what `LICENSE` and the GitHub license API already say.

Do not reuse the v1.0.0, v1.1.0, or v2.0.0 tags for this. Those tags already exist and their notes overclaim. The CPU decoder, when it is merged, wants its own tag whose notes say "float32 CPU, Qwen2.5-0.5B".

## Milestone 1 — Land the CPU decoder

Merge PR #1. Do not retarget the projects off `net10.0`. The SDK is real, the solution builds, and the parity test passes.

Done when:

- [ ] `master` contains `FractalInfer` at or after `f75e0be`.
- [ ] On a machine with the .NET 10 SDK, `dotnet build Fractal-BLT.slnx -c Release` succeeds.
- [ ] After `bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct` and `FRACTAL_REQUIRE_HF_PARITY=1`, `dotnet test FractalInfer.Tests -c Release` passes and prints a max abs logit difference under `1e-2`, plus 32 matching greedy tokens.
- [ ] A tag exists whose notes say the binary is float32 CPU only. Suggested name: `v0.3.0-cpu-qwen25`. Assets are uploaded to that GitHub Release, not committed.

Re-run:

```bash
bash scripts/download-qwen25-0.5b.sh models/Qwen2.5-0.5B-Instruct
FRACTAL_MODEL_DIR=models/Qwen2.5-0.5B-Instruct FRACTAL_REQUIRE_HF_PARITY=1 \
  dotnet test FractalInfer.Tests -c Release
dotnet publish FractalInfer.Cli/FractalInfer.Cli.csproj -c Release -r linux-x64 \
  --self-contained true /p:PublishAot=true /p:IlcInstructionSet=native
./bin/Release/net10.0/linux-x64/publish/fractal-infer bench \
  --model models/Qwen2.5-0.5B-Instruct --raw \
  --prompt "The capital of France is" \
  --prefill-tokens 128 --max-new-tokens 32 --context 512
```

Record the printed `prefill_tok_s` and `decode_tok_s` next to the CPU name. The 6 December 2026 numbers are in the table at the top of this file.

## Milestone 2 — Make the public repo match the code

This is the work that stops a Hacker News thread from being about the demo instead of the decoder.

Done when:

- [ ] `docs/index.html` no longer simulates GPUDirect, a 1.58-bit squasher, or a finished Llama forward pass. The Pages site shows the CPU quickstart and a link to this roadmap. Status is a word ("CPU only"), not a green dot by itself.
- [ ] `master`'s README is the PR #1 README, or something equally plain.
- [ ] The four `Fractal-BLT-*-v1.1.0.zip` files are gone from the tip, and `*.zip` is in `.gitignore`. History still contains them; say so if anyone asks why the pack stays large.
- [ ] Release notes for v1.1.0 and v2.0.0 gain a line at the top: those tags do not run a language model. The v1.1.0 sentence "all simulated outputs have been removed" is not left as the current description.
- [ ] GitHub Actions billing is unlocked, the PR #1 workflow runs, and a badge is on the README. If billing stays locked, the README says the checks are not running and points at the command in Milestone 1.
- [ ] `.github/PULL_REQUEST_TEMPLATE.md` and an issue template exist. `CONTRIBUTING.md` no longer requires a 10.06 MB footprint.

Check:

```bash
# tip of master has no zip archives
git ls-files '*.zip'   # prints nothing
# the site source no longer contains the fake transfer line
git grep -n "116 MB" docs || echo "site copy cleared"
```

## Milestone 3 — Same math on the RTX 5070 Ti

Keep Qwen2.5-0.5B. Do not start with a 30B MoE. `FractalBridge` already declares the CUDA Driver API; this milestone is a forward pass that uses it, then a comparison against llama.cpp on the same card.

Done when:

- [ ] `fractal-infer generate --device cuda` prints text for Qwen2.5-0.5B on the 5070 Ti.
- [ ] A test compares GPU logits to the CPU logits (or to the same Hugging Face eager dump) and records the max abs difference. Agree the tolerance in the test name before collecting the number. `1e-3` is a reasonable starting bar for float16 GPU versus float32 CPU; change it if the run shows a different gap, and write down why.
- [ ] The README table has Fractal-BLT and llama.cpp, same GPU, same model file family, same prompt lengths. Both commands are in the table. There is no target tok/s in this document, because none has been measured on that GPU.

Re-run, and fill the table with whatever it prints:

```bash
./fractal-infer bench --model models/Qwen2.5-0.5B-Instruct --device cuda \
  --raw --prompt "The capital of France is" \
  --prefill-tokens 128 --max-new-tokens 32 --context 512
```

Run llama.cpp's `llama-bench` (or `llama-cli`) on the same prompt lengths and put both command lines under the table.

## Milestone 4 — A MoE that does not fit in 16 GB

Use the Qwen3-30B-A3B checkpoint the repo already talks about. `local-wip/qwen3-moe-squasher` can shard the full-precision file. It is not the serving path. Read the expert count from that model's `config.json` when the file is on disk; do not copy a count from memory into the README.

Done when:

- [ ] Generation runs on the 5070 Ti with only a subset of experts resident.
- [ ] The run prints resident experts, VRAM used, and bytes read from the NVMe device per generated token.
- [ ] A cold run and a warm run are both in the notes, so cache hits are visible.
- [ ] The README says this is expert paging, and it links the command.

The benchmark is that command's own log. Publish the tok/s it measures.

## Milestone 5 — A real smaller weight format

Start with a format that already has a known comparison point (int8, or a GGUF-style int4), on Qwen2.5-0.5B, where the float32 parity test already exists. Ternary 1.58-bit stays later. `SquashToTernary` must stop deleting the source file as soon as anyone touches that class.

Done when:

- [ ] A command writes a quantized file and `fractal-infer` loads it.
- [ ] The same parity prompt reports the logit gap against the float32 run, and a short generation is kept so quality is visible.
- [ ] File size of the float32 (or BF16) weights and of the quantized file are both in the README.

Theoretical "4× smaller" is not a result. The result is the two file sizes.

## Milestone 6 — The HTTP server returns model tokens

Replace the 501 / keyword route with the decoder from Milestone 3 or 4.

Done when:

- [ ] `POST /v1/chat/completions` streams tokens from the loaded model.
- [ ] An integration test fails if the body contains `[experimental-stub` or the old fixed sentence.
- [ ] A curl example in the README is the one that was run.

## Milestone 7 — Launch

Done when the launch bar above is checked, and:

- [ ] The recording shows the one-command quickstart producing text.
- [ ] Five people who are not the author have run that command and said where it failed.
- [ ] The post for Hacker News, r/LocalLLaMA, and X links the benchmark table and states the CPU-only and GPU limits in the first paragraph. Draft it. Do not post it until the bar is met.

Suggested first paragraph, fill in the measured numbers:

> Fractal-BLT is a .NET 10 NativeAOT decoder. On an RTX 5070 Ti it runs \<model\> at \<tok/s\> decode, against llama.cpp at \<tok/s\> on the same box. Experts that do not fit in 16 GB are read from NVMe (\<bytes/token\>). It does not do \<list the gaps\>.

## After v1

Only after the launch bar is true:

- Faster GPU kernels, if the Milestone 3 table says they are needed.
- More architectures (Llama, Mistral, Mixtral, DeepSeek), one at a time, each with the same parity test.
- A 1.58-bit experiment, compared with the int4 file from Milestone 5 on the same prompts. The OpureSovereign C/Vulkan sources are the intended reference for that kernel, if access exists then. They are not required to ship v1.
- Batching, a second GPU, GGUF import.
- A NuGet package so a .NET app can call the runner in-process. That is the distribution step Ollama showed is worth more than another kernel.

## Risks

| Risk | What to do |
| --- | --- |
| The GPU path is much slower than llama.cpp | Publish the table anyway. The project is still a .NET in-process runner. Do not hide the ratio. |
| NVMe paging is too slow to be useful | Milestone 4 is the test. If bytes/token dominate, say so and keep the resident-expert design. |
| CUDA work stalls | Milestone 3 stays on one dense model and the existing driver P/Invoke. No second architecture until that bench exists. |
| LLamaSharp already covers .NET | Do not compete on CPU tok/s. The milestone list is the difference: paging on a 16 GB card. |
| The public site stays up while the code is unfinished | Milestone 2 is before any announcement. It is a small edit, and it is the one that prevents the roast. |

## For contributors

1. Re-run the Milestone 1 commands and paste the output on your CPU.
2. If you have an RTX 5070 Ti, Milestone 3 is the useful bench. Other GPUs are welcome as extra rows, labeled with the card name.
3. Documentation fixes that delete an unsupported number are in scope.
4. A pull request that adds a feature not in this list needs a parity check and a command. A rewrite of the CPU math needs a bench that beats the table at the top of this file.

## Charts

The owner is colourblind. Any figure uses a label or a pattern as well as a colour.

- Blue / orange, blue / yellow, or blue / grey are fine.
- Red versus green as the only difference is not.
- A status is the word "pass" or "fail", or a check mark, not a coloured dot alone.
- The current Pages header uses a green "SYS.STATUS: NOMINAL" pulse. Milestone 2 removes that.

```
Fractal-BLT (●─●─●)    llama.cpp (■---■---■)
Prefill tok/s:  <measured> (●)     <measured> (■)
Decode tok/s:   <measured> (●)     <measured> (■)
```

## Next action

Merge PR #1. Then do Milestone 2 before writing any GPU code that would be announced.
