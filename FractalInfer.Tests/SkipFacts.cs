using FractalInfer;

namespace FractalInfer.Tests;

/// <summary>
/// xUnit 2.9 records a test as skipped when <see cref="FactAttribute.Skip"/> is set
/// during discovery. Throwing the dynamic-skip token shows up as a failure under
/// <c>dotnet test</c>.
/// </summary>
internal sealed class RequiresModelWeightsFactAttribute : FactAttribute
{
    public RequiresModelWeightsFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("FRACTAL_REQUIRE_HF_PARITY") == "1")
            return;
        string? dir = TokenizerTests.ModelDirectory();
        bool weights = dir != null && File.Exists(Path.Combine(dir, "model.safetensors"));
        if (!weights)
            Skip = "model.safetensors is not downloaded. Run scripts/download-qwen25-0.5b.sh. FRACTAL_REQUIRE_HF_PARITY=1 fails instead of skipping.";
    }
}

internal sealed class RequiresGpuFactAttribute : FactAttribute
{
    public RequiresGpuFactAttribute()
    {
        if (Environment.GetEnvironmentVariable(GpuProbe.RequireVariable) == "1")
            return;
        if (!GpuProbe.TryProbe(out string reason))
            Skip = reason + " " + GpuProbe.RequireVariable + "=1 fails instead of skipping.";
    }
}

internal sealed class RequiresGpuAndWeightsFactAttribute : FactAttribute
{
    public RequiresGpuAndWeightsFactAttribute()
    {
        if (Environment.GetEnvironmentVariable(GpuProbe.RequireVariable) == "1")
            return;
        if (!GpuProbe.TryProbe(out string reason))
        {
            Skip = reason + " " + GpuProbe.RequireVariable + "=1 fails instead of skipping.";
            return;
        }

        string? dir = TokenizerTests.ModelDirectory();
        bool weights = dir != null && File.Exists(Path.Combine(dir, "model.safetensors"));
        if (!weights)
            Skip = "model.safetensors is not downloaded. " + GpuProbe.RequireVariable + "=1 fails instead of skipping.";
    }
}

internal sealed class RequiresTokenizerFactAttribute : FactAttribute
{
    public RequiresTokenizerFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("CI") == "true")
            return;
        if (TokenizerTests.ModelDirectory() is null)
            Skip = "tokenizer.json is not downloaded. Run scripts/download-qwen25-0.5b.sh.";
    }
}
