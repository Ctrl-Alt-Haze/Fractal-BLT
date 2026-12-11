using System.Globalization;
using System.Text;

namespace FractalInfer;

public sealed class BenchmarkRun
{
    public required string Backend { get; init; }
    public required string Status { get; init; }
    public string? Reason { get; init; }
    public string? Dtype { get; init; }
    public string? Device { get; init; }
    public double? WarmupSeconds { get; init; }
    public int? WarmupRuns { get; init; }
    public int? Repeats { get; init; }
    public double? TtftSeconds { get; init; }
    public double? TtftSecondsMin { get; init; }
    public double? TtftSecondsMax { get; init; }
    public double? PrefillTokPerSec { get; init; }
    public double? PrefillTokPerSecMin { get; init; }
    public double? PrefillTokPerSecMax { get; init; }
    public double? DecodeSeconds { get; init; }
    public double? DecodeTokPerSec { get; init; }
    public double? DecodeTokPerSecMin { get; init; }
    public double? DecodeTokPerSecMax { get; init; }
    public double[]? PrefillSamples { get; init; }
    public double[]? DecodeSamples { get; init; }
    public double[]? TtftSamples { get; init; }
    public int? PrefillTokens { get; init; }
    public int? DecodeTokens { get; init; }
    public long? VramAllocatedBytes { get; init; }
    public long? VramFreeBytes { get; init; }
    public long? VramTotalBytes { get; init; }
    public long? HostWorkingSetBytes { get; init; }
    public string? GreedyPreview { get; init; }
    public string? Note { get; init; }
}

/// <summary>
/// Writes the benchmark file. Measured cells are filled only from a run on this machine.
/// llama.cpp stays "pending" until a log file from that machine is passed in.
/// </summary>
public sealed class BenchmarkReport
{
    public const string FixedPrompt = "The capital of France is";
    public const int FixedSeed = 1;
    public const int FixedPrefillTokens = 128;
    public const int FixedDecodeTokens = 32;

    public string Model { get; init; } = "Qwen2.5-0.5B-Instruct";
    public string Prompt { get; init; } = FixedPrompt;
    public int Seed { get; init; } = FixedSeed;
    public float Temperature { get; init; }
    public bool RawPrompt { get; init; } = true;
    public int PrefillTokens { get; init; } = FixedPrefillTokens;
    public int DecodeTokens { get; init; } = FixedDecodeTokens;
    public string Command { get; init; } = "";
    public string OperatingSystem { get; init; } = "";
    public int CpuThreads { get; init; }
    public List<BenchmarkRun> Runs { get; init; } = [];
    public string LlamaStatus { get; init; } = "pending";
    public string LlamaDetail { get; init; } = "Not measured on this machine. See docs/BENCHMARK.md. Do not copy numbers from another run.";
    public string? LlamaRaw { get; init; }

    public string ToJson()
    {
        var sb = new StringBuilder();
        sb.AppendLine("{");
        Field(sb, "schema", "1", true);
        Field(sb, "model", Model, true);
        Field(sb, "prompt", Prompt, true);
        Field(sb, "seed", Seed.ToString(CultureInfo.InvariantCulture), false);
        Field(sb, "temperature", Temperature.ToString("G9", CultureInfo.InvariantCulture), false);
        Field(sb, "raw_prompt", RawPrompt ? "true" : "false", false);
        Field(sb, "prefill_tokens", PrefillTokens.ToString(CultureInfo.InvariantCulture), false);
        Field(sb, "decode_tokens", DecodeTokens.ToString(CultureInfo.InvariantCulture), false);
        Field(sb, "command", Command, true);
        Field(sb, "os", OperatingSystem, true);
        Field(sb, "cpu_threads", CpuThreads.ToString(CultureInfo.InvariantCulture), false);
        Field(sb, "note", "Measured on the machine that ran the command. This repository does not publish GPU speeds. llama.cpp stays pending until that machine runs it.", true);
        sb.AppendLine("  \"runs\": [");
        for (int i = 0; i < Runs.Count; i++)
        {
            AppendRun(sb, Runs[i]);
            sb.AppendLine(i + 1 < Runs.Count ? "," : "");
        }
        sb.AppendLine("  ],");
        sb.AppendLine("  \"llama_cpp\": {");
        Field(sb, "status", LlamaStatus, true, 2);
        Field(sb, "detail", LlamaDetail, true, 2);
        if (string.IsNullOrEmpty(LlamaRaw))
            sb.AppendLine("    \"raw\": null");
        else
            sb.AppendLine("    \"raw\": \"" + Escape(LlamaRaw) + "\"");
        sb.AppendLine("  }");
        sb.AppendLine("}");
        return sb.ToString();
    }

    public string ToMarkdown()
    {
        var sb = new StringBuilder();
        sb.AppendLine("# Qwen2.5-0.5B-Instruct benchmark");
        sb.AppendLine();
        sb.AppendLine("Numbers below were measured by the command on this machine. Cells that say **pending** were not measured. Do not fill them in from another machine.");
        sb.AppendLine();
        sb.AppendLine("Prompt tok/s, decode tok/s, and TTFT are medians. Min and max are the spread across the repeated runs. GPU clocks and the power state move between runs, so one sample is not a stable number.");
        sb.AppendLine("The greedy preview repeats when the prefill is the prompt repeated until it fills the token count. That continuation is not a chat answer.");
        sb.AppendLine();
        sb.AppendLine($"- Model: `{Model}`");
        sb.AppendLine($"- Prompt: `{Prompt}`");
        sb.AppendLine($"- Raw prompt (no chat template): {(RawPrompt ? "yes" : "no")}");
        sb.AppendLine($"- Seed: {Seed} (temperature {Temperature.ToString("G9", CultureInfo.InvariantCulture)}; greedy argmax does not use the seed)");
        sb.AppendLine($"- Prefill tokens: {PrefillTokens}");
        sb.AppendLine($"- Decode forwards after the first token: {DecodeTokens}");
        sb.AppendLine($"- OS: {OperatingSystem}");
        sb.AppendLine($"- CPU threads: {CpuThreads}");
        if (Command.Length > 0)
            sb.AppendLine($"- Command: `{Command}`");
        sb.AppendLine();
        sb.AppendLine("| Backend | Status | Prompt tok/s | Decode tok/s | TTFT (s) | Prompt min–max | Decode min–max | VRAM allocated | Device |");
        sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- |");
        foreach (BenchmarkRun run in Runs)
        {
            sb.Append("| ").Append(run.Backend);
            sb.Append(" | ").Append(run.Status);
            sb.Append(" | ").Append(Num(run.PrefillTokPerSec));
            sb.Append(" | ").Append(Num(run.DecodeTokPerSec));
            sb.Append(" | ").Append(Num(run.TtftSeconds));
            sb.Append(" | ").Append(Spread(run.PrefillTokPerSecMin, run.PrefillTokPerSecMax));
            sb.Append(" | ").Append(Spread(run.DecodeTokPerSecMin, run.DecodeTokPerSecMax));
            sb.Append(" | ").Append(VramCell(run));
            sb.Append(" | ").Append(run.Device ?? run.Reason ?? "");
            sb.AppendLine(" |");
        }

        string llamaNumbers = string.IsNullOrEmpty(LlamaRaw) ? "pending" : "see raw";
        sb.AppendLine("| llama.cpp fp16 | " + LlamaStatus + " | " + llamaNumbers + " | " + llamaNumbers + " | " + llamaNumbers + " | " + llamaNumbers + " | " + llamaNumbers + " | " + llamaNumbers + " | see docs/BENCHMARK.md |");
        sb.AppendLine();
        sb.AppendLine("TTFT is the prefill forward that produces the first new token. Decode tok/s counts the single-token forwards after that, not the first token. VRAM allocated is the sum of `cuMemAlloc` bytes for the GPU run, including weights, activations, and the cuBLAS workspace. It is not a colour-coded chart.");
        sb.AppendLine();
        sb.AppendLine("## llama.cpp");
        sb.AppendLine();
        sb.AppendLine(LlamaDetail);
        if (!string.IsNullOrEmpty(LlamaRaw))
        {
            sb.AppendLine();
            sb.AppendLine("Raw output from this machine, not parsed:");
            sb.AppendLine();
            sb.AppendLine("```");
            sb.AppendLine(LlamaRaw.Replace("```", "'''"));
            sb.AppendLine("```");
        }

        sb.AppendLine();
        foreach (BenchmarkRun run in Runs)
        {
            if (run.Status != "measured")
            {
                sb.AppendLine($"**{run.Backend}**: {run.Status}. {run.Reason}");
                sb.AppendLine();
                continue;
            }

            sb.AppendLine($"**{run.Backend}** ({run.Dtype}, {run.Device}): warmup {Num(run.WarmupSeconds)} s, host working set {run.HostWorkingSetBytes?.ToString(CultureInfo.InvariantCulture) ?? "n/a"} bytes.");
            if (!string.IsNullOrEmpty(run.GreedyPreview))
                sb.AppendLine("Greedy preview: " + run.GreedyPreview);
            if (!string.IsNullOrEmpty(run.Note))
                sb.AppendLine(run.Note);
            sb.AppendLine();
        }

        return sb.ToString();
    }

    private static void AppendRun(StringBuilder sb, BenchmarkRun run)
    {
        sb.AppendLine("    {");
        Field(sb, "backend", run.Backend, true, 3);
        Field(sb, "status", run.Status, true, 3);
        Field(sb, "reason", run.Reason, true, 3);
        Field(sb, "dtype", run.Dtype, true, 3);
        Field(sb, "device", run.Device, true, 3);
        Field(sb, "warmup_s", NumOrNull(run.WarmupSeconds), false, 3);
        Field(sb, "warmup_runs", run.WarmupRuns?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "repeats", run.Repeats?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "ttft_s", NumOrNull(run.TtftSeconds), false, 3);
        Field(sb, "ttft_s_min", NumOrNull(run.TtftSecondsMin), false, 3);
        Field(sb, "ttft_s_max", NumOrNull(run.TtftSecondsMax), false, 3);
        Field(sb, "prefill_tok_s", NumOrNull(run.PrefillTokPerSec), false, 3);
        Field(sb, "prefill_tok_s_min", NumOrNull(run.PrefillTokPerSecMin), false, 3);
        Field(sb, "prefill_tok_s_max", NumOrNull(run.PrefillTokPerSecMax), false, 3);
        Field(sb, "decode_s", NumOrNull(run.DecodeSeconds), false, 3);
        Field(sb, "decode_tok_s", NumOrNull(run.DecodeTokPerSec), false, 3);
        Field(sb, "decode_tok_s_min", NumOrNull(run.DecodeTokPerSecMin), false, 3);
        Field(sb, "decode_tok_s_max", NumOrNull(run.DecodeTokPerSecMax), false, 3);
        sb.Append("      \"prefill_tok_s_samples\": ").Append(JsonArray(run.PrefillSamples)).AppendLine(",");
        sb.Append("      \"decode_tok_s_samples\": ").Append(JsonArray(run.DecodeSamples)).AppendLine(",");
        Field(sb, "prefill_tokens", run.PrefillTokens?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "decode_tokens", run.DecodeTokens?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "vram_allocated_bytes", run.VramAllocatedBytes?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "vram_free_bytes", run.VramFreeBytes?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "vram_total_bytes", run.VramTotalBytes?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "host_working_set_bytes", run.HostWorkingSetBytes?.ToString(CultureInfo.InvariantCulture) ?? "null", false, 3);
        Field(sb, "greedy_preview", run.GreedyPreview, true, 3);
        sb.Append("      \"note\": ");
        sb.Append(run.Note is null ? "null" : "\"" + Escape(run.Note) + "\"");
        sb.AppendLine();
        sb.Append("    }");
    }

    private static void Field(StringBuilder sb, string name, string? value, bool quote, int depth = 1)
    {
        sb.Append(' ', depth * 2);
        sb.Append('"').Append(name).Append("\": ");
        if (value is null)
            sb.Append("null");
        else if (quote)
            sb.Append('"').Append(Escape(value)).Append('"');
        else
            sb.Append(value);
        sb.AppendLine(",");
    }

    private static string VramCell(BenchmarkRun run)
    {
        if (run.VramAllocatedBytes is long vram)
            return vram.ToString(CultureInfo.InvariantCulture);
        return run.Status == "measured" ? "n/a" : "pending";
    }

    public static (double Median, double Min, double Max) Summarize(IReadOnlyList<double> values)
    {
        if (values.Count == 0)
            throw new ArgumentException("Need at least one sample.", nameof(values));
        var sorted = new double[values.Count];
        for (int i = 0; i < values.Count; i++)
            sorted[i] = values[i];
        Array.Sort(sorted);
        double median = sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2d;
        return (median, sorted[0], sorted[^1]);
    }

    private static string Spread(double? min, double? max)
    {
        if (min is not double low || max is not double high)
            return "pending";
        return Num(low) + "–" + Num(high);
    }

    private static string JsonArray(double[]? values)
    {
        if (values is null)
            return "null";
        var parts = new string[values.Length];
        for (int i = 0; i < values.Length; i++)
            parts[i] = values[i].ToString("G9", CultureInfo.InvariantCulture);
        return "[" + string.Join(", ", parts) + "]";
    }

    private static string Num(double? value) =>
        value is double number ? number.ToString("G6", CultureInfo.InvariantCulture) : "pending";

    private static string NumOrNull(double? value) =>
        value is double number ? number.ToString("G9", CultureInfo.InvariantCulture) : "null";

    private static string Escape(string value)
    {
        var sb = new StringBuilder(value.Length);
        foreach (char c in value)
        {
            switch (c)
            {
                case '\\': sb.Append("\\\\"); break;
                case '"': sb.Append("\\\""); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20)
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else
                        sb.Append(c);
                    break;
            }
        }
        return sb.ToString();
    }
}
