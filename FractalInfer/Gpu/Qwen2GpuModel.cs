namespace FractalInfer;

/// <summary>
/// Qwen2 forward on the GPU. The math matches <see cref="Qwen2Model"/>:
/// embedding, RMSNorm, NeoX RoPE, grouped-query attention with a KV cache,
/// SwiGLU, and a tied or separate LM head. Matrix products go through cuBLAS
/// as fp16×fp16 with fp32 accumulate. The other kernels stay fp32.
/// One instance is not safe for concurrent <see cref="Forward"/> calls.
/// </summary>
public sealed class Qwen2GpuModel : IDisposable
{
    /// <summary>
    /// Max absolute logit gap accepted by the GPU-vs-CPU parity test.
    /// fp16 weights and fp16 GEMM inputs are not the fp32 CPU reference.
    /// </summary>
    public const float LogitTolerance = 1.5f;

    public const int GreedySteps = 32;

    private readonly Qwen2Config _config;
    private readonly CudaSession _session;
    private readonly DeviceBuffer _embed;
    private readonly DeviceBuffer _lmHead;
    private readonly DeviceBuffer _finalNorm;
    private readonly GpuLayer[] _layers;
    private readonly DeviceBuffer _invFreq;
    private readonly DeviceBuffer _tokenIds;
    private readonly DeviceBuffer _hidden;
    private readonly DeviceBuffer _normed;
    private readonly DeviceBuffer _q;
    private readonly DeviceBuffer _k;
    private readonly DeviceBuffer _v;
    private readonly DeviceBuffer _attn;
    private readonly DeviceBuffer _projected;
    private readonly DeviceBuffer _gate;
    private readonly DeviceBuffer _up;
    private readonly DeviceBuffer _scores;
    private readonly DeviceBuffer _last;
    private readonly DeviceBuffer _logitsDevice;
    private readonly float[] _logits;
    private readonly float[] _sampleScratch;
    private readonly int[] _idScratch;

    private Qwen2GpuModel(Qwen2Config config, CudaSession session, DeviceBuffer embed, DeviceBuffer lmHead, DeviceBuffer finalNorm, GpuLayer[] layers, int maxContext)
    {
        _config = config;
        _session = session;
        _embed = embed;
        _lmHead = lmHead;
        _finalNorm = finalNorm;
        _layers = layers;
        MaxContext = maxContext;
        _logits = new float[config.VocabSize];
        _sampleScratch = new float[config.VocabSize];
        _idScratch = new int[maxContext];

        int half = config.HeadDim / 2;
        float[] invFreq = new float[half];
        for (int i = 0; i < half; i++)
            invFreq[i] = 1f / MathF.Pow(config.RopeTheta, (2f * i) / config.HeadDim);
        _invFreq = session.Allocate(invFreq.Length * sizeof(float));
        session.Upload(_invFreq, invFreq);

        _tokenIds = session.Allocate(maxContext * sizeof(int));
        _hidden = session.Allocate((long)maxContext * config.HiddenSize * sizeof(float));
        _normed = session.Allocate((long)maxContext * config.HiddenSize * sizeof(float));
        _q = session.Allocate((long)maxContext * config.QueryDim * sizeof(float));
        _k = session.Allocate((long)maxContext * config.KeyValueDim * sizeof(float));
        _v = session.Allocate((long)maxContext * config.KeyValueDim * sizeof(float));
        _attn = session.Allocate((long)maxContext * config.QueryDim * sizeof(float));
        _projected = session.Allocate((long)maxContext * config.HiddenSize * sizeof(float));
        _gate = session.Allocate((long)maxContext * config.IntermediateSize * sizeof(float));
        _up = session.Allocate((long)maxContext * config.IntermediateSize * sizeof(float));
        _scores = session.Allocate((long)config.NumAttentionHeads * maxContext * sizeof(float));
        _last = session.Allocate(config.HiddenSize * sizeof(float));
        _logitsDevice = session.Allocate((long)config.VocabSize * sizeof(float));
        long widest = Math.Max(config.HiddenSize, Math.Max(config.QueryDim, Math.Max(config.KeyValueDim, config.IntermediateSize)));
        session.ReserveGemmScratch(checked((long)maxContext * widest));
    }

    public Qwen2Config Config => _config;
    public int VocabSize => _config.VocabSize;
    public int MaxContext { get; }
    public int CacheLength { get; private set; }
    public ReadOnlySpan<float> Logits => _logits;
    public CudaSession Session => _session;
    public string DeviceName => _session.DeviceName;
    public long VramAllocatedBytes => _session.AllocatedBytes;
    public long VramTotalBytes => _session.VramTotalBytes;

    public static Qwen2GpuModel Load(string modelDirectory, int maxContext = 2048, Action<string>? log = null)
    {
        if (maxContext <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxContext));
        string configPath = Path.Combine(modelDirectory, "config.json");
        string weightsPath = Path.Combine(modelDirectory, "model.safetensors");
        string generationPath = Path.Combine(modelDirectory, "generation_config.json");
        if (!File.Exists(configPath) || !File.Exists(weightsPath))
            throw new FileNotFoundException($"Expected config.json and model.safetensors in {modelDirectory}.");

        Qwen2Config config = Qwen2Config.Load(configPath, File.Exists(generationPath) ? generationPath : null);
        long scoreBytes = (long)config.NumAttentionHeads * maxContext * sizeof(float);
        log?.Invoke($"GPU load {config.NumHiddenLayers}-layer Qwen2 ({config.HiddenSize} hidden, vocab {config.VocabSize}), fp16 weights, fp32 accumulate.");
        var session = CudaSession.Create(log);
        try
        {
            var file = SafetensorsFile.Open(weightsPath);
            DeviceBuffer embed = LoadHalf(session, file, "model.embed_tokens.weight", config.VocabSize, config.HiddenSize);
            DeviceBuffer lmHead;
            if (file.Names.Contains("lm_head.weight"))
                lmHead = LoadHalf(session, file, "lm_head.weight", config.VocabSize, config.HiddenSize);
            else if (config.TieWordEmbeddings)
                lmHead = embed;
            else
                throw new InvalidDataException("lm_head.weight is missing and tie_word_embeddings is false.");

            DeviceBuffer finalNorm = LoadFloat(session, file, "model.norm.weight", config.HiddenSize);
            var layers = new GpuLayer[config.NumHiddenLayers];
            for (int i = 0; i < layers.Length; i++)
            {
                string prefix = $"model.layers.{i}";
                layers[i] = new GpuLayer
                {
                    InputNorm = LoadFloat(session, file, $"{prefix}.input_layernorm.weight", config.HiddenSize),
                    PostNorm = LoadFloat(session, file, $"{prefix}.post_attention_layernorm.weight", config.HiddenSize),
                    Wq = LoadHalf(session, file, $"{prefix}.self_attn.q_proj.weight", config.QueryDim, config.HiddenSize),
                    Wk = LoadHalf(session, file, $"{prefix}.self_attn.k_proj.weight", config.KeyValueDim, config.HiddenSize),
                    Wv = LoadHalf(session, file, $"{prefix}.self_attn.v_proj.weight", config.KeyValueDim, config.HiddenSize),
                    Wo = LoadHalf(session, file, $"{prefix}.self_attn.o_proj.weight", config.HiddenSize, config.QueryDim),
                    Bq = LoadFloat(session, file, $"{prefix}.self_attn.q_proj.bias", config.QueryDim),
                    Bk = LoadFloat(session, file, $"{prefix}.self_attn.k_proj.bias", config.KeyValueDim),
                    Bv = LoadFloat(session, file, $"{prefix}.self_attn.v_proj.bias", config.KeyValueDim),
                    Gate = LoadHalf(session, file, $"{prefix}.mlp.gate_proj.weight", config.IntermediateSize, config.HiddenSize),
                    Up = LoadHalf(session, file, $"{prefix}.mlp.up_proj.weight", config.IntermediateSize, config.HiddenSize),
                    Down = LoadHalf(session, file, $"{prefix}.mlp.down_proj.weight", config.HiddenSize, config.IntermediateSize),
                    KeyCache = session.Allocate((long)config.NumKeyValueHeads * maxContext * config.HeadDim * sizeof(float)),
                    ValueCache = session.Allocate((long)config.NumKeyValueHeads * maxContext * config.HeadDim * sizeof(float)),
                };
                if ((i + 1) % 8 == 0)
                    log?.Invoke($"  uploaded layers 0..{i}");
            }

            log?.Invoke($"Weights on {session.DeviceName}. Allocated {session.AllocatedBytes / (1024 * 1024)} MiB. Attention scratch {scoreBytes / 1024} KiB.");
            return new Qwen2GpuModel(config, session, embed, lmHead, finalNorm, layers, maxContext);
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    public void Reset() => CacheLength = 0;

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        if ((uint)tokenId >= (uint)_config.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId));
        if (destination.Length < _config.HiddenSize)
            throw new ArgumentException("Destination is shorter than the hidden size.", nameof(destination));
        _idScratch[0] = tokenId;
        _session.Upload(_tokenIds, _idScratch.AsSpan(0, 1));
        _session.LaunchEmbed(_embed, _tokenIds, _hidden, 1, _config.HiddenSize);
        float[] row = new float[_config.HiddenSize];
        _session.Download(_hidden, row);
        row.AsSpan(0, _config.HiddenSize).CopyTo(destination);
    }

    public void Forward(ReadOnlySpan<int> tokenIds)
    {
        int seq = tokenIds.Length;
        if (seq == 0)
            throw new ArgumentException("Forward requires at least one token.", nameof(tokenIds));
        if (CacheLength + seq > MaxContext)
            throw new InvalidOperationException($"Context length {MaxContext} exceeded ({CacheLength} cached + {seq} new).");

        int hidden = _config.HiddenSize;
        int qDim = _config.QueryDim;
        int kvDim = _config.KeyValueDim;
        int inter = _config.IntermediateSize;
        int position0 = CacheLength;
        for (int t = 0; t < seq; t++)
        {
            int token = tokenIds[t];
            if ((uint)token >= (uint)_config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token {token} is outside vocab {_config.VocabSize}.");
            _idScratch[t] = token;
        }

        _session.Upload(_tokenIds, _idScratch.AsSpan(0, seq));
        _session.LaunchEmbed(_embed, _tokenIds, _hidden, seq, hidden);

        for (int layerIndex = 0; layerIndex < _layers.Length; layerIndex++)
        {
            GpuLayer layer = _layers[layerIndex];
            _session.LaunchRmsNorm(_hidden, layer.InputNorm, _normed, seq, hidden, _config.RmsNormEps);
            _session.LaunchGemm(_normed, layer.Wq, _q, seq, hidden, qDim, layer.Bq);
            _session.LaunchGemm(_normed, layer.Wk, _k, seq, hidden, kvDim, layer.Bk);
            _session.LaunchGemm(_normed, layer.Wv, _v, seq, hidden, kvDim, layer.Bv);
            _session.LaunchRope(_q, _invFreq, seq, _config.NumAttentionHeads, _config.HeadDim, position0);
            _session.LaunchRope(_k, _invFreq, seq, _config.NumKeyValueHeads, _config.HeadDim, position0);
            _session.LaunchWriteKv(_k, _v, layer.KeyCache, layer.ValueCache, seq, _config.NumKeyValueHeads, _config.HeadDim, MaxContext, position0);
            _session.LaunchAttention(_q, layer.KeyCache, layer.ValueCache, _attn, _scores, seq, _config.NumAttentionHeads, _config.NumKeyValueHeads, _config.HeadDim, MaxContext, position0);
            _session.LaunchGemm(_attn, layer.Wo, _projected, seq, qDim, hidden, null);
            _session.LaunchAdd(_hidden, _projected, seq * hidden);
            _session.LaunchRmsNorm(_hidden, layer.PostNorm, _normed, seq, hidden, _config.RmsNormEps);
            _session.LaunchGemm(_normed, layer.Gate, _gate, seq, hidden, inter, null);
            _session.LaunchGemm(_normed, layer.Up, _up, seq, hidden, inter, null);
            _session.LaunchSwiGlu(_gate, _up, seq * inter);
            _session.LaunchGemm(_gate, layer.Down, _projected, seq, inter, hidden, null);
            _session.LaunchAdd(_hidden, _projected, seq * hidden);
        }

        _session.LaunchRmsNorm(_hidden, _finalNorm, _normed, seq, hidden, _config.RmsNormEps);
        _session.LaunchCopyRow(_normed, _last, seq - 1, hidden);
        _session.LaunchGemm(_last, _lmHead, _logitsDevice, 1, hidden, _config.VocabSize, null);
        _session.Download(_logitsDevice, _logits);
        CacheLength = position0 + seq;
    }

    public int NextToken(ReadOnlySpan<int> tokenIds, float temperature, Random? random)
    {
        Forward(tokenIds);
        if (temperature <= 0f)
            return TensorMath.ArgMax(_logits);
        if (random is null)
            throw new ArgumentNullException(nameof(random), "Temperature sampling requires a Random.");
        return TensorMath.SampleTemperature(_logits, temperature, random, _sampleScratch);
    }

    public void Dispose() => _session.Dispose();

    private static DeviceBuffer LoadHalf(CudaSession session, SafetensorsFile file, string name, int rows, int cols)
    {
        float[] values = file.ReadFloat32(name);
        Expect(values, name, rows, cols);
        DeviceBuffer buffer = session.Allocate((long)values.Length * 2);
        session.UploadHalf(buffer, values);
        return buffer;
    }

    private static DeviceBuffer LoadFloat(CudaSession session, SafetensorsFile file, string name, int count)
    {
        float[] values = file.ReadFloat32(name);
        Expect(values, name, count);
        DeviceBuffer buffer = session.Allocate((long)values.Length * sizeof(float));
        session.Upload(buffer, values);
        return buffer;
    }

    private static void Expect(float[] values, string name, int rows, int cols = 1)
    {
        long expected = (long)rows * cols;
        if (values.LongLength != expected)
            throw new InvalidDataException($"{name} has {values.LongLength} values, expected {rows}x{cols} ({expected}).");
    }

    private sealed class GpuLayer
    {
        public required DeviceBuffer InputNorm { get; init; }
        public required DeviceBuffer PostNorm { get; init; }
        public required DeviceBuffer Wq { get; init; }
        public required DeviceBuffer Wk { get; init; }
        public required DeviceBuffer Wv { get; init; }
        public required DeviceBuffer Wo { get; init; }
        public required DeviceBuffer Bq { get; init; }
        public required DeviceBuffer Bk { get; init; }
        public required DeviceBuffer Bv { get; init; }
        public required DeviceBuffer Gate { get; init; }
        public required DeviceBuffer Up { get; init; }
        public required DeviceBuffer Down { get; init; }
        public required DeviceBuffer KeyCache { get; init; }
        public required DeviceBuffer ValueCache { get; init; }
    }
}
