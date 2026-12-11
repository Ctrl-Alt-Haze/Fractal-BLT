using FractalInfer;

namespace FractalInfer.Tests;

[CollectionDefinition("gpu", DisableParallelization = true)]
public sealed class GpuCollection;

[Collection("gpu")]
public class GpuKernelTests
{
    [Fact]
    public void KernelSource_DefinesEveryLaunchName()
    {
        foreach (string name in QwenKernelSource.Names)
            Assert.Contains("__global__ void " + name + "(", QwenKernelSource.Cuda);
    }

    [Fact]
    public void HalfRoundTrip_IsNotTheOriginalFloat()
    {
        float value = 0.1f;
        float roundTrip = (float)(Half)value;
        Assert.NotEqual(value, roundTrip);
        Assert.True(MathF.Abs(value - roundTrip) < 1e-4f);
    }

    [Fact]
    public void RequireGpu_FailsWhenTheVariableIsSetAndNoDeviceIsPresent()
    {
        if (GpuProbe.TryProbe(out _))
            return;

        string? previous = Environment.GetEnvironmentVariable(GpuProbe.RequireVariable);
        try
        {
            Environment.SetEnvironmentVariable(GpuProbe.RequireVariable, "1");
            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(GpuProbe.ThrowIfRequired);
            Assert.Contains(GpuProbe.RequireVariable, ex.Message);
        }
        finally
        {
            Environment.SetEnvironmentVariable(GpuProbe.RequireVariable, previous);
        }
    }

    [RequiresGpuFact]
    public void Gemm_MatchesCpuLayoutIncludingBias()
    {
        GpuProbe.ThrowIfRequired();
        float[] weight =
        [
            1f, 0f, 0f, 0f,
            0f, 1f, 0f, 0f,
        ];
        float[] input =
        [
            1f, 2f, 3f, 4f,
            5f, 6f, 7f, 8f,
        ];
        float[] bias = [10f, 20f];
        float[] expected = new float[4];
        TensorMath.Gemm(input, weight, expected, seq: 2, inDim: 4, outDim: 2, bias);

        using var session = CudaSession.Create();
        DeviceBuffer x = session.Allocate(input.Length * sizeof(float));
        DeviceBuffer w = session.Allocate(weight.Length * 2);
        DeviceBuffer y = session.Allocate(expected.Length * sizeof(float));
        DeviceBuffer b = session.Allocate(bias.Length * sizeof(float));
        session.Upload(x, input);
        session.UploadHalf(w, weight);
        session.Upload(b, bias);
        session.Gemm(x, w, y, seq: 2, inDim: 4, outDim: 2, b);
        float[] got = new float[4];
        session.Download(y, got);
        for (int i = 0; i < got.Length; i++)
            Assert.Equal(expected[i], got[i], precision: 3);
    }

    [RequiresGpuFact]
    public void RmsNorm_Rope_AndSwiGlu_MatchCpu()
    {
        GpuProbe.ThrowIfRequired();
        float[] input = [1f, 2f, 3f, 4f];
        float[] weight = [1f, 0.5f, 1.5f, 1f];
        float[] rms = new float[4];
        const float eps = 1e-6f;
        TensorMath.RmsNorm(input, weight, rms, eps);

        float[] head = [1f, 2f, 3f, 4f];
        float[] inv = [0.5f, 0.25f];
        float[] ropeExpected = (float[])head.Clone();
        TensorMath.ApplyNeoXRope(ropeExpected, position: 3, inv);

        float[] gate = [1f, -2f, 0f, 4f];
        float[] up = [3f, 4f, 5f, -1f];
        float[] swiglu = (float[])gate.Clone();
        unsafe
        {
            fixed (float* g = swiglu, u = up)
                TensorMath.SwiGluInPlace(g, u, swiglu.Length);
        }

        using var session = CudaSession.Create();
        DeviceBuffer x = Upload(session, input);
        DeviceBuffer w = Upload(session, weight);
        DeviceBuffer y = session.Allocate(input.Length * sizeof(float));
        session.RmsNorm(x, w, y, rows: 1, dim: 4, eps);
        AssertClose(rms, Download(session, y), 2e-4f);

        DeviceBuffer states = Upload(session, head);
        DeviceBuffer freq = Upload(session, inv);
        session.Rope(states, freq, tokens: 1, heads: 1, dim: 4, position0: 3);
        AssertClose(ropeExpected, Download(session, states), 2e-4f);

        DeviceBuffer gateBuf = Upload(session, gate);
        DeviceBuffer upBuf = Upload(session, up);
        session.SwiGlu(gateBuf, upBuf, gate.Length);
        AssertClose(swiglu, Download(session, gateBuf), 2e-4f);
    }

    [RequiresGpuFact]
    public void Embed_MatchesHalfRoundTrip()
    {
        GpuProbe.ThrowIfRequired();
        float[] table = [0.1f, -1.5f, 2f, 3f, 4f, 5f, 6f, 7f];
        using var session = CudaSession.Create();
        DeviceBuffer weights = session.Allocate(table.Length * 2);
        session.UploadHalf(weights, table);
        DeviceBuffer ids = session.Allocate(2 * sizeof(int));
        session.Upload(ids, new[] { 1, 0 });
        DeviceBuffer hidden = session.Allocate(8 * sizeof(float));
        session.Embed(weights, ids, hidden, tokens: 2, dim: 4);
        float[] got = Download(session, hidden);
        float[] expected =
        [
            (float)(Half)4f, (float)(Half)5f, (float)(Half)6f, (float)(Half)7f,
            (float)(Half)0.1f, (float)(Half)(-1.5f), (float)(Half)2f, (float)(Half)3f,
        ];
        AssertClose(expected, got, 1e-4f);
    }

    [RequiresGpuFact]
    public void Attention_MatchesCpuWithACachePrefix()
    {
        GpuProbe.ThrowIfRequired();
        const int seq = 2;
        const int heads = 2;
        const int kvHeads = 1;
        const int dim = 4;
        const int maxContext = 6;
        const int position0 = 1;
        float[] query = new float[seq * heads * dim];
        float[] key = new float[kvHeads * maxContext * dim];
        float[] value = new float[key.Length];
        for (int i = 0; i < query.Length; i++)
            query[i] = ((i * 3) % 7) - 3;
        for (int i = 0; i < key.Length; i++)
        {
            key[i] = ((i * 5) % 9) / 4f;
            value[i] = ((i * 2) % 5) - 2;
        }

        float[] expected = new float[query.Length];
        CpuAttention(query, key, value, expected, seq, heads, kvHeads, dim, maxContext, position0);

        using var session = CudaSession.Create();
        DeviceBuffer q = Upload(session, query);
        DeviceBuffer k = Upload(session, key);
        DeviceBuffer v = Upload(session, value);
        DeviceBuffer attn = session.Allocate(expected.Length * sizeof(float));
        DeviceBuffer scores = session.Allocate(heads * maxContext * sizeof(float));
        session.Attention(q, k, v, attn, scores, seq, heads, kvHeads, dim, maxContext, position0);
        AssertClose(expected, Download(session, attn), 2e-4f);
    }

    private static void CpuAttention(float[] q, float[] key, float[] value, float[] attn, int seq, int heads, int kvHeads, int dim, int maxContext, int position0)
    {
        int group = heads / kvHeads;
        float scale = 1f / MathF.Sqrt(dim);
        var scores = new float[maxContext];
        for (int s = 0; s < seq; s++)
        {
            int length = position0 + s + 1;
            for (int h = 0; h < heads; h++)
            {
                int kvHead = h / group;
                int qBase = (s * heads + h) * dim;
                float max = float.NegativeInfinity;
                for (int t = 0; t < length; t++)
                {
                    float score = 0f;
                    int kBase = (kvHead * maxContext + t) * dim;
                    for (int d = 0; d < dim; d++)
                        score += q[qBase + d] * key[kBase + d];
                    score *= scale;
                    scores[t] = score;
                    if (score > max)
                        max = score;
                }

                float sum = 0f;
                for (int t = 0; t < length; t++)
                {
                    scores[t] = MathF.Exp(scores[t] - max);
                    sum += scores[t];
                }

                int oBase = qBase;
                for (int d = 0; d < dim; d++)
                    attn[oBase + d] = 0f;
                for (int t = 0; t < length; t++)
                {
                    float p = scores[t] / sum;
                    int vBase = (kvHead * maxContext + t) * dim;
                    for (int d = 0; d < dim; d++)
                        attn[oBase + d] += p * value[vBase + d];
                }
            }
        }
    }

    private static DeviceBuffer Upload(CudaSession session, float[] values)
    {
        DeviceBuffer buffer = session.Allocate(values.Length * sizeof(float));
        session.Upload(buffer, values);
        return buffer;
    }

    private static float[] Download(CudaSession session, DeviceBuffer buffer)
    {
        var values = new float[buffer.Bytes / sizeof(float)];
        session.Download(buffer, values);
        return values;
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tolerance, $"index {i}: expected {expected[i]} actual {actual[i]} diff {diff}");
        }
    }
}
