using FractalBridge;

namespace FractalInfer;

/// <summary>
/// One primary CUDA context, one stream, the Qwen kernels, and a cuBLAS handle.
/// Weights are fp16. GEMM is <c>cublasGemmEx</c> with fp32 accumulate.
/// Activations outside GEMM stay fp32. Not safe for concurrent use.
/// </summary>
public sealed class CudaSession : IDisposable
{
    private const long WorkspaceBytes = 64L * 1024 * 1024;
    private readonly int _device;
    private readonly IntPtr _context;
    private readonly IntPtr _stream;
    private readonly IntPtr _module;
    private readonly CublasApi _cublas;
    private readonly IntPtr _cublasHandle;
    private readonly int _computeType;
    private readonly Dictionary<string, IntPtr> _functions;
    private readonly List<DeviceBuffer> _buffers = [];
    private DeviceBuffer? _scratch;
    private bool _disposed;

    private CudaSession(Action<string>? log)
    {
        CudaNative.Init(0);
        CudaNative.DeviceGet(out _device, 0);
        CudaNative.PrimaryCtxRetain(out _context, _device);
        CudaNative.CtxSetCurrent(_context);
        CudaNative.DeviceGetAttribute(out int major, CudaNative.AttributeComputeCapabilityMajor, _device);
        CudaNative.DeviceGetAttribute(out int minor, CudaNative.AttributeComputeCapabilityMinor, _device);
        ComputeMajor = major;
        ComputeMinor = minor;
        DeviceName = ReadDeviceName(_device);
        CudaNative.MemGetInfo(out nuint free, out nuint total);
        VramTotalBytes = (long)total;
        log?.Invoke($"CUDA {DeviceName}, compute {major}.{minor}, free {free / (1024 * 1024)} MiB / {total / (1024 * 1024)} MiB.");

        CudaNative.StreamCreate(out _stream, 0);
        if (!GpuLibraries.TryLoadCublas(out IntPtr cublasLib, out string cublasReason))
            throw new InvalidOperationException(cublasReason);
        _cublas = CublasApi.Load(cublasLib);
        _cublas.Create(out _cublasHandle);
        _cublas.SetStream(_cublasHandle, _stream);
        DeviceBuffer workspace = Allocate(WorkspaceBytes);
        _cublas.SetWorkspace(_cublasHandle, workspace.Pointer, (nuint)workspace.Bytes);
        _computeType = Environment.GetEnvironmentVariable("FRACTAL_GPU_PEDANTIC") == "1"
            ? CublasApi.Compute32FPedantic
            : CublasApi.Compute32F;
        log?.Invoke(_computeType == CublasApi.Compute32FPedantic
            ? "cuBLAS compute is fp32 pedantic (tensor cores off)."
            : "cuBLAS compute is fp32 accumulate of fp16 inputs (tensor cores allowed).");

        if (!GpuLibraries.TryLoadNvrtc(out IntPtr nvrtc, out string nvrtcReason))
            throw new InvalidOperationException(nvrtcReason);
        byte[] ptx = NvrtcCompiler.Compile(nvrtc, QwenKernelSource.Cuda, major, minor, log);
        unsafe
        {
            fixed (byte* ptxPtr = ptx)
                CudaNative.ModuleLoadData(out _module, (IntPtr)ptxPtr);
        }

        _functions = new Dictionary<string, IntPtr>(QwenKernelSource.Names.Length, StringComparer.Ordinal);
        foreach (string name in QwenKernelSource.Names)
        {
            CudaNative.ModuleGetFunction(out IntPtr function, _module, name);
            _functions.Add(name, function);
        }
    }

    public string DeviceName { get; }
    public int ComputeMajor { get; }
    public int ComputeMinor { get; }
    public long VramTotalBytes { get; }
    public long AllocatedBytes { get; private set; }

    public long VramFreeBytes
    {
        get
        {
            Bind();
            CudaNative.MemGetInfo(out nuint free, out _);
            return (long)free;
        }
    }

    public static CudaSession Create(Action<string>? log = null)
    {
        if (!GpuProbe.TryProbe(out string reason))
            throw new InvalidOperationException(reason);
        return new CudaSession(log);
    }

    public DeviceBuffer Allocate(long bytes)
    {
        if (bytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(bytes));
        Bind();
        CudaNative.MemAlloc(out IntPtr pointer, (nuint)bytes);
        var buffer = new DeviceBuffer(pointer, bytes);
        _buffers.Add(buffer);
        AllocatedBytes += bytes;
        return buffer;
    }

    public unsafe void Upload(DeviceBuffer destination, ReadOnlySpan<float> source)
    {
        Require(destination, (long)source.Length * sizeof(float));
        if (source.Length == 0)
            return;
        Bind();
        fixed (float* p = source)
            CudaNative.MemcpyHtoD(destination.Pointer, (IntPtr)p, (nuint)(source.Length * sizeof(float)));
    }

    public unsafe void UploadHalf(DeviceBuffer destination, ReadOnlySpan<float> source)
    {
        Require(destination, (long)source.Length * 2);
        if (source.Length == 0)
            return;
        Bind();
        const int chunk = 1 << 20;
        Half[] half = new Half[Math.Min(chunk, source.Length)];
        long offset = 0;
        for (int i = 0; i < source.Length; i += chunk)
        {
            int n = Math.Min(chunk, source.Length - i);
            for (int j = 0; j < n; j++)
                half[j] = (Half)source[i + j];
            fixed (Half* p = half)
                CudaNative.MemcpyHtoD(Offset(destination, offset), (IntPtr)p, (nuint)(n * 2));
            offset += n * 2;
        }
    }

    public unsafe void Upload(DeviceBuffer destination, ReadOnlySpan<int> source)
    {
        Require(destination, (long)source.Length * sizeof(int));
        if (source.Length == 0)
            return;
        Bind();
        fixed (int* p = source)
            CudaNative.MemcpyHtoD(destination.Pointer, (IntPtr)p, (nuint)(source.Length * sizeof(int)));
    }

    public unsafe void Download(DeviceBuffer source, Span<float> destination)
    {
        Require(source, (long)destination.Length * sizeof(float));
        if (destination.Length == 0)
            return;
        Bind();
        Synchronize();
        fixed (float* p = destination)
        {
            CudaNative.MemcpyDtoHAsync((IntPtr)p, source.Pointer, (nuint)(destination.Length * sizeof(float)), _stream);
            CudaNative.StreamSynchronize(_stream);
        }
    }

    public void Synchronize()
    {
        Bind();
        CudaNative.StreamSynchronize(_stream);
    }

    public void RmsNorm(DeviceBuffer input, DeviceBuffer weight, DeviceBuffer output, int rows, int dim, float eps)
    {
        LaunchRmsNorm(input, weight, output, rows, dim, eps);
        Synchronize();
    }

    public void AddInPlace(DeviceBuffer destination, DeviceBuffer other, int n)
    {
        LaunchAdd(destination, other, n);
        Synchronize();
    }

    public void SwiGlu(DeviceBuffer gate, DeviceBuffer up, int n)
    {
        LaunchSwiGlu(gate, up, n);
        Synchronize();
    }

    public void Rope(DeviceBuffer states, DeviceBuffer invFreq, int tokens, int heads, int dim, int position0)
    {
        LaunchRope(states, invFreq, tokens, heads, dim, position0);
        Synchronize();
    }

    public void Gemm(DeviceBuffer activation, DeviceBuffer weight, DeviceBuffer output, int seq, int inDim, int outDim, DeviceBuffer? bias)
    {
        LaunchGemm(activation, weight, output, seq, inDim, outDim, bias);
        Synchronize();
    }

    public void Embed(DeviceBuffer table, DeviceBuffer tokenIds, DeviceBuffer hidden, int tokens, int dim)
    {
        LaunchEmbed(table, tokenIds, hidden, tokens, dim);
        Synchronize();
    }

    public void WriteKv(DeviceBuffer key, DeviceBuffer value, DeviceBuffer keyCache, DeviceBuffer valueCache, int seq, int kvHeads, int dim, int maxContext, int position0)
    {
        LaunchWriteKv(key, value, keyCache, valueCache, seq, kvHeads, dim, maxContext, position0);
        Synchronize();
    }

    public void Attention(DeviceBuffer query, DeviceBuffer keyCache, DeviceBuffer valueCache, DeviceBuffer attn, DeviceBuffer scores, int seq, int heads, int kvHeads, int dim, int maxContext, int position0)
    {
        LaunchAttention(query, keyCache, valueCache, attn, scores, seq, heads, kvHeads, dim, maxContext, position0);
        Synchronize();
    }

    internal void LaunchRmsNorm(DeviceBuffer input, DeviceBuffer weight, DeviceBuffer output, int rows, int dim, float eps)
    {
        Require(input, (long)rows * dim * sizeof(float));
        Require(weight, (long)dim * sizeof(float));
        Require(output, (long)rows * dim * sizeof(float));
        if (rows == 0)
            return;
        Bind();
        unsafe
        {
            IntPtr x = input.Pointer, w = weight.Pointer, y = output.Pointer;
            IntPtr* args = stackalloc IntPtr[6];
            args[0] = (IntPtr)(&x);
            args[1] = (IntPtr)(&w);
            args[2] = (IntPtr)(&y);
            args[3] = (IntPtr)(&rows);
            args[4] = (IntPtr)(&dim);
            args[5] = (IntPtr)(&eps);
            Launch(QwenKernelSource.RmsNorm, rows, 256, args);
        }
    }

    internal void LaunchAdd(DeviceBuffer destination, DeviceBuffer other, int n)
    {
        Require(destination, (long)n * sizeof(float));
        Require(other, (long)n * sizeof(float));
        LaunchLinear(QwenKernelSource.AddInPlace, n, destination.Pointer, other.Pointer);
    }

    internal void LaunchSwiGlu(DeviceBuffer gate, DeviceBuffer up, int n)
    {
        Require(gate, (long)n * sizeof(float));
        Require(up, (long)n * sizeof(float));
        LaunchLinear(QwenKernelSource.SwiGlu, n, gate.Pointer, up.Pointer);
    }

    internal void LaunchRope(DeviceBuffer states, DeviceBuffer invFreq, int tokens, int heads, int dim, int position0)
    {
        Require(states, (long)tokens * heads * dim * sizeof(float));
        Require(invFreq, (long)(dim / 2) * sizeof(float));
        int total = tokens * heads;
        if (total == 0)
            return;
        Bind();
        unsafe
        {
            IntPtr s = states.Pointer, freq = invFreq.Pointer;
            IntPtr* args = stackalloc IntPtr[6];
            args[0] = (IntPtr)(&s);
            args[1] = (IntPtr)(&freq);
            args[2] = (IntPtr)(&tokens);
            args[3] = (IntPtr)(&heads);
            args[4] = (IntPtr)(&dim);
            args[5] = (IntPtr)(&position0);
            Launch(QwenKernelSource.RopeNeoX, Grid(total, 128), 128, args);
        }
    }

    internal void LaunchGemm(DeviceBuffer activation, DeviceBuffer weight, DeviceBuffer output, int seq, int inDim, int outDim, DeviceBuffer? bias)
    {
        if (seq == 0 || outDim == 0)
            return;
        if (inDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(inDim));
        Require(activation, (long)seq * inDim * sizeof(float));
        Require(weight, (long)outDim * inDim * 2);
        Require(output, (long)seq * outDim * sizeof(float));
        if (bias != null)
            Require(bias, (long)outDim * sizeof(float));
        Bind();
        EnsureScratch((long)seq * inDim);
        ConvertToHalf(activation.Pointer, _scratch!.Pointer, seq * inDim);
        // Row-major Y[seq, out] = X[seq, in] * W[out, in]^T.
        // cuBLAS is column-major, so this is C = W^T * X^T with the operands swapped:
        // gemm(T, N, m=out, n=seq, k=in, A=W, lda=in, B=X, ldb=in, C=Y, ldc=out).
        float alpha = 1f;
        float beta = 0f;
        unsafe
        {
            _cublas.GemmEx(
                _cublasHandle,
                CublasApi.OpT,
                CublasApi.OpN,
                outDim,
                seq,
                inDim,
                &alpha,
                weight.Pointer,
                CublasApi.DataR16F,
                inDim,
                _scratch.Pointer,
                CublasApi.DataR16F,
                inDim,
                &beta,
                output.Pointer,
                CublasApi.DataR32F,
                outDim,
                _computeType,
                CublasApi.GemmDefault);
        }

        if (bias != null)
            LaunchBias(output.Pointer, bias.Pointer, seq * outDim, outDim);
    }

    internal void LaunchEmbed(DeviceBuffer table, DeviceBuffer tokenIds, DeviceBuffer hidden, int tokens, int dim)
    {
        Require(tokenIds, (long)tokens * sizeof(int));
        Require(hidden, (long)tokens * dim * sizeof(float));
        if (tokens == 0)
            return;
        Bind();
        unsafe
        {
            IntPtr tablePtr = table.Pointer, ids = tokenIds.Pointer, dst = hidden.Pointer;
            IntPtr* args = stackalloc IntPtr[5];
            args[0] = (IntPtr)(&tablePtr);
            args[1] = (IntPtr)(&ids);
            args[2] = (IntPtr)(&dst);
            args[3] = (IntPtr)(&tokens);
            args[4] = (IntPtr)(&dim);
            Launch(QwenKernelSource.EmbedTokens, tokens, 256, args);
        }
    }

    internal void LaunchWriteKv(DeviceBuffer key, DeviceBuffer value, DeviceBuffer keyCache, DeviceBuffer valueCache, int seq, int kvHeads, int dim, int maxContext, int position0)
    {
        int total = seq * kvHeads * dim;
        Require(key, (long)total * sizeof(float));
        Require(value, (long)total * sizeof(float));
        if (total == 0)
            return;
        Bind();
        unsafe
        {
            IntPtr k = key.Pointer, v = value.Pointer, kc = keyCache.Pointer, vc = valueCache.Pointer;
            IntPtr* args = stackalloc IntPtr[9];
            args[0] = (IntPtr)(&k);
            args[1] = (IntPtr)(&v);
            args[2] = (IntPtr)(&kc);
            args[3] = (IntPtr)(&vc);
            args[4] = (IntPtr)(&seq);
            args[5] = (IntPtr)(&kvHeads);
            args[6] = (IntPtr)(&dim);
            args[7] = (IntPtr)(&maxContext);
            args[8] = (IntPtr)(&position0);
            Launch(QwenKernelSource.WriteKv, Grid(total, 256), 256, args);
        }
    }

    internal void LaunchAttention(DeviceBuffer query, DeviceBuffer keyCache, DeviceBuffer valueCache, DeviceBuffer attn, DeviceBuffer scores, int seq, int heads, int kvHeads, int dim, int maxContext, int position0)
    {
        if (heads % kvHeads != 0)
            throw new ArgumentException("Query heads must divide into KV heads.");
        Require(query, (long)seq * heads * dim * sizeof(float));
        Require(attn, (long)seq * heads * dim * sizeof(float));
        Require(scores, (long)heads * maxContext * sizeof(float));
        long cacheBytes = (long)kvHeads * maxContext * dim * sizeof(float);
        Require(keyCache, cacheBytes);
        Require(valueCache, cacheBytes);
        float scale = 1f / MathF.Sqrt(dim);
        for (int s = 0; s < seq; s++)
        {
            int length = position0 + s + 1;
            if (length > maxContext)
                throw new InvalidOperationException($"Attention length {length} exceeds the cache {maxContext}.");
            long byteOffset = (long)s * heads * dim * sizeof(float);
            LaunchAttentionToken(Offset(query, byteOffset), keyCache.Pointer, valueCache.Pointer, Offset(attn, byteOffset), scores.Pointer, heads, kvHeads, dim, maxContext, length, scale);
        }
    }

    internal void LaunchCopyRow(DeviceBuffer source, DeviceBuffer destination, int row, int dim)
    {
        Require(destination, (long)dim * sizeof(float));
        Require(source, (long)(row + 1) * dim * sizeof(float));
        Bind();
        unsafe
        {
            IntPtr src = source.Pointer, dst = destination.Pointer;
            IntPtr* args = stackalloc IntPtr[4];
            args[0] = (IntPtr)(&src);
            args[1] = (IntPtr)(&dst);
            args[2] = (IntPtr)(&row);
            args[3] = (IntPtr)(&dim);
            Launch(QwenKernelSource.CopyRow, Grid(dim, 256), 256, args);
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        try
        {
            CudaNative.CtxSetCurrent(_context);
            if (_cublasHandle != IntPtr.Zero)
                _cublas.Destroy(_cublasHandle);
            foreach (DeviceBuffer buffer in _buffers)
                CudaNative.MemFree(buffer.Pointer);
            if (_module != IntPtr.Zero)
                CudaNative.ModuleUnload(_module);
            if (_stream != IntPtr.Zero)
                CudaNative.StreamDestroy(_stream);
        }
        finally
        {
            CudaNative.PrimaryCtxRelease(_device);
        }
    }

    private void LaunchAttentionToken(IntPtr query, IntPtr keyCache, IntPtr valueCache, IntPtr attn, IntPtr scores, int heads, int kvHeads, int dim, int maxContext, int length, float scale)
    {
        Bind();
        unsafe
        {
            IntPtr q = query, k = keyCache, v = valueCache, a = attn, s = scores;
            IntPtr* args = stackalloc IntPtr[11];
            args[0] = (IntPtr)(&q);
            args[1] = (IntPtr)(&k);
            args[2] = (IntPtr)(&v);
            args[3] = (IntPtr)(&a);
            args[4] = (IntPtr)(&s);
            args[5] = (IntPtr)(&heads);
            args[6] = (IntPtr)(&kvHeads);
            args[7] = (IntPtr)(&dim);
            args[8] = (IntPtr)(&maxContext);
            args[9] = (IntPtr)(&length);
            args[10] = (IntPtr)(&scale);
            Launch(QwenKernelSource.AttentionGqa, heads, 128, args);
        }
    }

    private unsafe void LaunchLinear(string name, int n, IntPtr first, IntPtr second)
    {
        if (n == 0)
            return;
        Bind();
        IntPtr a = first, b = second;
        IntPtr* args = stackalloc IntPtr[3];
        args[0] = (IntPtr)(&a);
        args[1] = (IntPtr)(&b);
        args[2] = (IntPtr)(&n);
        Launch(name, Grid(n, 256), 256, args);
    }

    private unsafe void LaunchBias(IntPtr output, IntPtr bias, int n, int cols)
    {
        IntPtr y = output, b = bias;
        IntPtr* args = stackalloc IntPtr[4];
        args[0] = (IntPtr)(&y);
        args[1] = (IntPtr)(&b);
        args[2] = (IntPtr)(&n);
        args[3] = (IntPtr)(&cols);
        Launch(QwenKernelSource.BiasAdd, Grid(n, 256), 256, args);
    }

    private unsafe void ConvertToHalf(IntPtr source, IntPtr destination, int n)
    {
        IntPtr src = source, dst = destination;
        IntPtr* args = stackalloc IntPtr[3];
        args[0] = (IntPtr)(&src);
        args[1] = (IntPtr)(&dst);
        args[2] = (IntPtr)(&n);
        Launch(QwenKernelSource.F32ToF16, Grid(n, 256), 256, args);
    }

    internal void ReserveGemmScratch(long elements) => EnsureScratch(elements);

    private void EnsureScratch(long elements)
    {
        if (elements <= 0)
            return;
        long bytes = checked(elements * 2);
        if (_scratch != null && _scratch.Bytes >= bytes)
            return;
        Synchronize();
        _scratch = Allocate(bytes);
    }

    private unsafe void Launch(string name, int grid, int block, IntPtr* args)
    {
        if (grid <= 0)
            return;
        if ((block % 32) != 0)
            throw new InvalidOperationException($"Block size {block} must be a multiple of 32.");
        CudaNative.LaunchKernel(_functions[name], (uint)grid, 1, 1, (uint)block, 1, 1, 0, _stream, (IntPtr)args, IntPtr.Zero);
    }

    private void Bind()
    {
        if (_disposed)
            throw new ObjectDisposedException(nameof(CudaSession));
        CudaNative.CtxSetCurrent(_context);
    }

    private static int Grid(int n, int block) => (n + block - 1) / block;

    private static void Require(DeviceBuffer buffer, long bytes)
    {
        if (bytes < 0)
            throw new ArgumentOutOfRangeException(nameof(bytes));
        if (buffer.Bytes < bytes)
            throw new ArgumentException($"Device buffer is {buffer.Bytes} bytes and the call needs {bytes}.");
    }

    private static IntPtr Offset(DeviceBuffer buffer, long byteOffset)
    {
        if (byteOffset < 0 || byteOffset > buffer.Bytes)
            throw new ArgumentOutOfRangeException(nameof(byteOffset));
        return new IntPtr(buffer.Pointer.ToInt64() + byteOffset);
    }

    private static string ReadDeviceName(int device)
    {
        byte[] buffer = new byte[256];
        unsafe
        {
            fixed (byte* p = buffer)
                CudaNative.cuDeviceGetName((IntPtr)p, buffer.Length, device);
        }

        int end = Array.IndexOf(buffer, (byte)0);
        string name = System.Text.Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end);
        return name.Length == 0 ? "CUDA device 0" : name;
    }
}

public sealed class DeviceBuffer
{
    internal DeviceBuffer(IntPtr pointer, long bytes)
    {
        Pointer = pointer;
        Bytes = bytes;
    }

    public IntPtr Pointer { get; }
    public long Bytes { get; }
}
