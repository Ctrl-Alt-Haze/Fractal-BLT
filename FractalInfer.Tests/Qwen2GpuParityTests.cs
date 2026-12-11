using FractalInfer;

namespace FractalInfer.Tests;

[Collection("gpu")]
public class Qwen2GpuParityTests
{
    [RequiresGpuAndWeightsFact]
    public void LogitsStayWithinTolerance_AndGreedyTokensMatch()
    {
        GpuProbe.ThrowIfRequired();
        string? dir = TokenizerTests.ModelDirectory();
        bool weights = dir != null && File.Exists(Path.Combine(dir!, "model.safetensors"));
        if (!weights)
            throw new FileNotFoundException(GpuProbe.RequireVariable + "=1 but model.safetensors is missing. Run scripts/download-qwen25-0.5b.sh.");
        if (!GpuProbe.TryProbe(out string reason))
            throw new InvalidOperationException(GpuProbe.RequireVariable + "=1 but no GPU backend is available. " + reason);

        var tokenizer = BpeTokenizer.Load(Path.Combine(dir!, "tokenizer.json"));
        int[] prompt = tokenizer.Encode("The capital of France is");
        var cpu = Qwen2Model.Load(dir!, maxContext: 128);
        using var gpu = Qwen2GpuModel.Load(dir!, maxContext: 128);

        float[] cpuEmbed = new float[cpu.Config.HiddenSize];
        float[] gpuEmbed = new float[cpu.Config.HiddenSize];
        cpu.CopyTokenEmbedding(prompt[0], cpuEmbed);
        gpu.CopyTokenEmbedding(prompt[0], gpuEmbed);
        for (int i = 0; i < cpuEmbed.Length; i++)
        {
            float expected = (float)(Half)cpuEmbed[i];
            float diff = MathF.Abs(expected - gpuEmbed[i]);
            Assert.True(diff <= 1e-3f, $"embedding {i}: half {expected} gpu {gpuEmbed[i]}");
        }

        cpu.Forward(prompt);
        gpu.Forward(prompt);
        float maxAbs = 0f;
        int at = 0;
        for (int i = 0; i < cpu.VocabSize; i++)
        {
            float diff = MathF.Abs(cpu.Logits[i] - gpu.Logits[i]);
            if (diff > maxAbs)
            {
                maxAbs = diff;
                at = i;
            }
        }

        Console.WriteLine($"GPU vs CPU max abs logit diff: {maxAbs:G9} at {at} cpu={cpu.Logits[at]:G9} gpu={gpu.Logits[at]:G9} tolerance={Qwen2GpuModel.LogitTolerance}");
        Assert.True(maxAbs < Qwen2GpuModel.LogitTolerance, $"max abs logit diff {maxAbs:G9} is not < {Qwen2GpuModel.LogitTolerance} (index {at}).");

        var cpuIds = new int[Qwen2GpuModel.GreedySteps];
        var gpuIds = new int[Qwen2GpuModel.GreedySteps];
        cpuIds[0] = TensorMath.ArgMax(cpu.Logits);
        gpuIds[0] = TensorMath.ArgMax(gpu.Logits);
        for (int i = 1; i < Qwen2GpuModel.GreedySteps; i++)
        {
            cpu.Forward(new[] { cpuIds[i - 1] });
            gpu.Forward(new[] { gpuIds[i - 1] });
            cpuIds[i] = TensorMath.ArgMax(cpu.Logits);
            gpuIds[i] = TensorMath.ArgMax(gpu.Logits);
        }

        int matched = 0;
        for (; matched < Qwen2GpuModel.GreedySteps && cpuIds[matched] == gpuIds[matched]; matched++)
        {
        }

        Console.WriteLine($"GPU vs CPU greedy tokens matched: {matched} of {Qwen2GpuModel.GreedySteps}");
        Assert.True(matched == Qwen2GpuModel.GreedySteps, matched >= Qwen2GpuModel.GreedySteps
            ? "ok"
            : $"Greedy diverged at step {matched}. CPU={cpuIds[matched]} GPU={gpuIds[matched]}.");
    }
}
