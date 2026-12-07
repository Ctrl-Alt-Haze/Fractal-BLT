using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using FractalInfer;

namespace FractalInfer.Cli;

/// <summary>
/// Qwen2.5 inference. The CPU path is float32. The GPU path is fp16 weights with fp32 accumulate.
/// FractalServe's HTTP chat route is a labeled stub and is not this program.
/// </summary>
public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintUsage();
            return args.Length == 0 ? 1 : 0;
        }

        string command = args[0];
        if (command is not ("generate" or "bench"))
        {
            Console.Error.WriteLine($"Unknown command '{command}'.");
            PrintUsage();
            return 1;
        }

        var options = Parse(args.AsSpan(1));
        if (!options.TryGetValue("model", out string? modelDir))
        {
            Console.Error.WriteLine("Missing --model <directory with config.json, tokenizer.json, and model.safetensors>.");
            return 1;
        }

        string backend = options.TryGetValue("backend", out string? givenBackend) ? givenBackend : "cpu";
        if (backend is not ("cpu" or "gpu" or "both"))
        {
            Console.Error.WriteLine("--backend must be cpu, gpu, or both.");
            return 1;
        }
        if (command == "generate" && backend == "both")
        {
            Console.Error.WriteLine("generate accepts --backend cpu or gpu.");
            return 1;
        }

        string prompt = options.TryGetValue("prompt", out string? given)
            ? given
            : command == "bench"
                ? "The quick brown fox jumps over the lazy dog. "
                : "";
        if (prompt.Length == 0)
        {
            Console.Error.WriteLine("Missing --prompt.");
            return 1;
        }

        int maxNew = GetInt(options, "max-new-tokens", command == "bench" ? 32 : 64);
        int context = GetInt(options, "context", 2048);
        float temperature = GetFloat(options, "temperature", 0f);
        int seed = GetInt(options, "seed", 1);
        bool raw = options.ContainsKey("raw");
        bool noEos = options.ContainsKey("no-eos") || command == "bench";
        int prefillTarget = GetInt(options, "prefill-tokens", command == "bench" ? 128 : 0);
        int measuredRuns = GetInt(options, "runs", command == "bench" ? 5 : 1);
        int warmupRuns = GetInt(options, "warmup", command == "bench" ? 2 : 0);
        if (measuredRuns < 1)
            throw new ArgumentException("--runs must be at least 1.");
        if (warmupRuns < 0)
            throw new ArgumentException("--warmup must be zero or more.");
        string? outPath = options.TryGetValue("out", out string? givenOut) ? givenOut : null;
        string? llamaLog = options.TryGetValue("llama-log", out string? givenLog) ? givenLog : null;

        if ((backend is "gpu" or "both") && !GpuProbe.TryProbe(out string probeReason))
        {
            if (backend == "gpu")
            {
                Console.Error.WriteLine(probeReason);
                return 1;
            }
            Console.Error.WriteLine("GPU backend skipped: " + probeReason);
        }

        var tokenizer = BpeTokenizer.Load(Path.Combine(modelDir, "tokenizer.json"));
        string text = raw ? prompt : BpeTokenizer.ApplyQwen25Instruct(prompt, options.GetValueOrDefault("system"));
        int[] promptIds = tokenizer.Encode(text);
        if (command == "bench" && prefillTarget > 0 && promptIds.Length < prefillTarget)
        {
            var repeated = new List<int>(prefillTarget);
            while (repeated.Count < prefillTarget)
                repeated.AddRange(promptIds);
            promptIds = repeated.Take(prefillTarget).ToArray();
        }

        if (promptIds.Length == 0)
        {
            Console.Error.WriteLine("Prompt tokenized to zero tokens.");
            return 1;
        }
        if (promptIds.Length >= context)
        {
            Console.Error.WriteLine($"Prompt is {promptIds.Length} tokens and context is {context}.");
            return 1;
        }

        var rng = temperature > 0f ? new Random(seed) : null;
        if (command == "generate")
        {
            if (backend == "gpu")
            {
                using var gpu = Qwen2GpuModel.Load(modelDir, context, Console.Error.WriteLine);
                var stop = new HashSet<int>(gpu.Config.StopTokenIds);
                return Generate(tokenizer, promptIds, maxNew, temperature, rng, stop, noEos, gpu.NextToken, "fp16", gpu.DeviceName);
            }

            var model = Qwen2Model.Load(modelDir, context, Console.Error.WriteLine);
            var cpuStop = new HashSet<int>(model.Config.StopTokenIds);
            return Generate(tokenizer, promptIds, maxNew, temperature, rng, cpuStop, noEos, model.NextToken, "fp32", TensorMath.SimdKind);
        }

        var runs = new List<BenchmarkRun>();
        int exit = 0;
        if (backend is "cpu" or "both")
        {
            {
                var model = Qwen2Model.Load(modelDir, context, Console.Error.WriteLine);
                runs.Add(Measure("cpu", "fp32", TensorMath.SimdKind, promptIds, maxNew, tokenizer, model.Forward, () => TensorMath.ArgMax(model.Logits), model.Reset, null, null, null, warmupRuns, measuredRuns, null));
            }
            GC.Collect();
        }

        if (backend is "gpu" or "both")
        {
            if (!GpuProbe.TryProbe(out string reason))
            {
                runs.Add(new BenchmarkRun { Backend = "gpu", Status = "skipped", Reason = reason, Note = "No GPU numbers. FRACTAL_REQUIRE_GPU is not set, so this is a skip and not a measurement." });
            }
            else
            {
                try
                {
                    using var gpu = Qwen2GpuModel.Load(modelDir, context, Console.Error.WriteLine);
                    long free = gpu.Session.VramFreeBytes;
                    runs.Add(Measure("gpu", "fp16", gpu.DeviceName, promptIds, maxNew, tokenizer, gpu.Forward, () => TensorMath.ArgMax(gpu.Logits), gpu.Reset, gpu.VramAllocatedBytes, free, gpu.VramTotalBytes, warmupRuns, measuredRuns, () => gpu.DecodeLaunch));
                }
                catch (Exception ex)
                {
                    runs.Add(new BenchmarkRun { Backend = "gpu", Status = "failed", Reason = ex.Message });
                    exit = 1;
                }
            }
        }

        PrintRuns(runs);
        if (outPath != null)
            WriteReport(outPath, prompt, seed, temperature, raw, promptIds.Length, maxNew, runs, llamaLog, string.Join(' ', args));
        return exit;
    }

    private delegate int NextTokenFn(ReadOnlySpan<int> tokenIds, float temperature, Random? random);
    private delegate void ForwardFn(ReadOnlySpan<int> tokenIds);

    private static int Generate(BpeTokenizer tokenizer, int[] promptIds, int maxNew, float temperature, Random? rng, HashSet<int> stop, bool noEos, NextTokenFn nextToken, string dtype, string device)
    {
        var produced = new List<int>(maxNew);
        var clock = Stopwatch.StartNew();
        int first = nextToken(promptIds, temperature, rng);
        clock.Stop();
        double prefillSeconds = clock.Elapsed.TotalSeconds;
        produced.Add(first);
        clock.Restart();
        while (produced.Count < maxNew)
        {
            if (!noEos && stop.Contains(produced[^1]))
                break;
            int next = nextToken(new[] { produced[^1] }, temperature, rng);
            if (!noEos && stop.Contains(next))
            {
                produced.Add(next);
                break;
            }
            produced.Add(next);
        }
        clock.Stop();
        int decodeForwards = Math.Max(0, produced.Count - 1);
        double decodeSeconds = clock.Elapsed.TotalSeconds;

        Console.WriteLine(tokenizer.Decode(CollectionsMarshal.AsSpan(produced)));
        Console.Error.WriteLine(
            $"prefill_tokens={promptIds.Length} prefill_s={prefillSeconds.ToString("F4", CultureInfo.InvariantCulture)} prefill_tok_s={Rate(promptIds.Length, prefillSeconds)}");
        Console.Error.WriteLine(
            $"decode_tokens={decodeForwards} decode_s={decodeSeconds.ToString("F4", CultureInfo.InvariantCulture)} decode_tok_s={Rate(decodeForwards, decodeSeconds)} device={device} dtype={dtype}");
        Console.Error.WriteLine("decode_tokens counts one-token forwards after the prefill. The first sampled token comes from the prefill logits and is not included.");
        return 0;
    }

    private static BenchmarkRun Measure(
        string backend,
        string dtype,
        string device,
        int[] promptIds,
        int decodeForwards,
        BpeTokenizer tokenizer,
        ForwardFn forward,
        Func<int> argmax,
        Action reset,
        long? vramAllocated,
        long? vramFree,
        long? vramTotal,
        int warmupRuns,
        int measuredRuns,
        Func<string>? detail)
    {
        int[] one = new int[1];
        var warmup = Stopwatch.StartNew();
        one[0] = promptIds[0];
        forward(one);
        one[0] = argmax();
        forward(one);
        reset();
        for (int pass = 0; pass < warmupRuns; pass++)
        {
            forward(promptIds);
            int token = argmax();
            for (int i = 0; i < decodeForwards; i++)
            {
                one[0] = token;
                forward(one);
                token = argmax();
            }
            reset();
        }
        warmup.Stop();

        var prefillRates = new double[measuredRuns];
        var decodeRates = new double[measuredRuns];
        var ttfts = new double[measuredRuns];
        var decodeDurations = new double[measuredRuns];
        string preview = "";
        for (int run = 0; run < measuredRuns; run++)
        {
            var clock = Stopwatch.StartNew();
            forward(promptIds);
            clock.Stop();
            double prefillSeconds = clock.Elapsed.TotalSeconds;
            if (prefillSeconds <= 0d)
                prefillSeconds = double.Epsilon;
            ttfts[run] = prefillSeconds;
            prefillRates[run] = promptIds.Length / prefillSeconds;
            int next = argmax();
            var generated = new List<int> { next };
            clock.Restart();
            for (int i = 0; i < decodeForwards; i++)
            {
                one[0] = next;
                forward(one);
                next = argmax();
                generated.Add(next);
            }
            clock.Stop();
            double decodeSeconds = clock.Elapsed.TotalSeconds;
            if (decodeSeconds <= 0d)
                decodeSeconds = double.Epsilon;
            decodeDurations[run] = decodeSeconds;
            decodeRates[run] = decodeForwards / decodeSeconds;
            if (run == 0)
            {
                preview = tokenizer.Decode(CollectionsMarshal.AsSpan(generated));
                if (preview.Length > 240)
                    preview = preview[..240];
            }
            reset();
        }

        (double Median, double Min, double Max) prefill = BenchmarkReport.Summarize(prefillRates);
        (double Median, double Min, double Max) decode = BenchmarkReport.Summarize(decodeRates);
        (double Median, double Min, double Max) ttft = BenchmarkReport.Summarize(ttfts);
        string? launch = detail?.Invoke();
        string note = $"Median of {measuredRuns} runs after {warmupRuns} discarded full passes, plus one priming token and one priming decode. GPU clocks and the power state move between runs; min and max are that spread. The greedy preview repeats when the prefill is the prompt repeated out to the token count. That is not a chat answer.";
        if (!string.IsNullOrEmpty(launch))
            note += " Decode launch: " + launch + ".";

        return new BenchmarkRun
        {
            Backend = backend,
            Status = "measured",
            Dtype = dtype,
            Device = device,
            WarmupSeconds = warmup.Elapsed.TotalSeconds,
            WarmupRuns = warmupRuns,
            Repeats = measuredRuns,
            TtftSeconds = ttft.Median,
            TtftSecondsMin = ttft.Min,
            TtftSecondsMax = ttft.Max,
            PrefillTokPerSec = prefill.Median,
            PrefillTokPerSecMin = prefill.Min,
            PrefillTokPerSecMax = prefill.Max,
            DecodeSeconds = BenchmarkReport.Summarize(decodeDurations).Median,
            DecodeTokPerSec = decode.Median,
            DecodeTokPerSecMin = decode.Min,
            DecodeTokPerSecMax = decode.Max,
            PrefillSamples = prefillRates,
            DecodeSamples = decodeRates,
            TtftSamples = ttfts,
            PrefillTokens = promptIds.Length,
            DecodeTokens = decodeForwards,
            VramAllocatedBytes = vramAllocated,
            VramFreeBytes = vramFree,
            VramTotalBytes = vramTotal,
            HostWorkingSetBytes = Process.GetCurrentProcess().WorkingSet64,
            GreedyPreview = preview,
            Note = note,
        };
    }

    private static void PrintRuns(List<BenchmarkRun> runs)
    {
        foreach (BenchmarkRun run in runs)
        {
            if (run.Status != "measured")
            {
                Console.Error.WriteLine($"{run.Backend} {run.Status}: {run.Reason}");
                continue;
            }

            Console.Error.WriteLine(
                $"backend={run.Backend} warmup_s={run.WarmupSeconds?.ToString("F4", CultureInfo.InvariantCulture)} device={run.Device} threads={Environment.ProcessorCount} dtype={run.Dtype}");
            Console.Error.WriteLine(
                $"prefill_tokens={run.PrefillTokens} repeats={run.Repeats} prefill_tok_s_median={run.PrefillTokPerSec?.ToString("F3", CultureInfo.InvariantCulture)} min={run.PrefillTokPerSecMin?.ToString("F3", CultureInfo.InvariantCulture)} max={run.PrefillTokPerSecMax?.ToString("F3", CultureInfo.InvariantCulture)}");
            Console.Error.WriteLine(
                $"decode_tokens={run.DecodeTokens} decode_tok_s_median={run.DecodeTokPerSec?.ToString("F3", CultureInfo.InvariantCulture)} min={run.DecodeTokPerSecMin?.ToString("F3", CultureInfo.InvariantCulture)} max={run.DecodeTokPerSecMax?.ToString("F3", CultureInfo.InvariantCulture)} ttft_s_median={run.TtftSeconds?.ToString("F4", CultureInfo.InvariantCulture)}");
            if (run.VramAllocatedBytes is long vram)
                Console.Error.WriteLine($"vram_allocated_bytes={vram} vram_free_bytes={run.VramFreeBytes} vram_total_bytes={run.VramTotalBytes}");
        }
        Console.Error.WriteLine("Bench is greedy. Figures are medians. Warmup is one priming token, one priming decode, then --warmup full passes, then --runs measured passes. GPU clocks and the power state move between runs.");
    }

    private static void WriteReport(string path, string prompt, int seed, float temperature, bool raw, int prefillTokens, int decodeTokens, List<BenchmarkRun> runs, string? llamaLog, string command)
    {
        string status = "pending";
        string detail = "Not measured on this machine. See docs/BENCHMARK.md. Do not copy numbers from another run.";
        string? rawLog = null;
        if (!string.IsNullOrEmpty(llamaLog))
        {
            if (File.Exists(llamaLog))
            {
                rawLog = File.ReadAllText(llamaLog);
                status = "raw-output";
                detail = "llama-bench output from this machine is included and was not parsed into tok/s. The table cells stay pending on purpose.";
            }
            else
            {
                detail = $"llama-bench log was not found at {llamaLog}. Pending, not measured.";
            }
        }

        var report = new BenchmarkReport
        {
            Prompt = prompt,
            Seed = seed,
            Temperature = temperature,
            RawPrompt = raw,
            PrefillTokens = prefillTokens,
            DecodeTokens = decodeTokens,
            Command = command,
            OperatingSystem = RuntimeInformation.OSDescription,
            CpuThreads = Environment.ProcessorCount,
            Runs = runs,
            LlamaStatus = status,
            LlamaDetail = detail,
            LlamaRaw = rawLog,
        };

        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        File.WriteAllText(path, report.ToJson());
        string markdown = Path.ChangeExtension(path, ".md");
        File.WriteAllText(markdown, report.ToMarkdown());
        Console.Error.WriteLine($"wrote {path}");
        Console.Error.WriteLine($"wrote {markdown}");
    }

    private static string Rate(int tokens, double seconds)
    {
        if (seconds <= 0d || tokens <= 0)
            return "0";
        return (tokens / seconds).ToString("F3", CultureInfo.InvariantCulture);
    }

    private static Dictionary<string, string> Parse(ReadOnlySpan<string> args)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (!arg.StartsWith("--", StringComparison.Ordinal) || arg.Length < 3)
                throw new ArgumentException($"Unexpected argument '{arg}'.");
            string name = arg[2..];
            if (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                map[name] = args[++i];
            else
                map[name] = "true";
        }
        return map;
    }

    private static int GetInt(Dictionary<string, string> options, string name, int fallback)
    {
        if (!options.TryGetValue(name, out string? text))
            return fallback;
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
            throw new ArgumentException($"--{name} must be an integer.");
        return value;
    }

    private static float GetFloat(Dictionary<string, string> options, string name, float fallback)
    {
        if (!options.TryGetValue(name, out string? text))
            return fallback;
        if (!float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value))
            throw new ArgumentException($"--{name} must be a number.");
        return value;
    }

    private static void PrintUsage()
    {
        Console.WriteLine(
            """
            fractal-infer generate --model <dir> --prompt <text> [--system <text>] [--raw] [--backend cpu|gpu] [--max-new-tokens 64] [--temperature 0] [--seed 1] [--context 2048] [--no-eos]
            fractal-infer bench --model <dir> [--backend cpu|gpu|both] [--prompt <text>] [--raw] [--prefill-tokens 128] [--max-new-tokens 32] [--seed 1] [--context 2048] [--warmup 2] [--runs 5] [--out results/benchmark.json] [--llama-log results/llama-bench.txt]

            --raw skips the Qwen2.5-Instruct chat template. temperature 0 is greedy argmax.
            --backend defaults to cpu. gpu needs an NVIDIA driver and the CUDA Toolkit 12.8 or newer.
            bench reports the median of --runs passes after --warmup discarded passes. See docs/BENCHMARK.md.
            Weights are not committed. Download them with scripts/download-qwen25-0.5b.sh.
            """);
    }
}
