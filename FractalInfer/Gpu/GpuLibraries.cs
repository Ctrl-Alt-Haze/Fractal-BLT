using System.Runtime.InteropServices;
using System.Text;

namespace FractalInfer;

/// <summary>
/// Loads the CUDA driver, cuBLAS, and NVRTC by name. The build does not link them,
/// so NativeAOT publish works on a machine with no CUDA SDK.
/// </summary>
internal static class GpuLibraries
{
    public static bool TryLoadDriver(out string reason)
    {
        string[] names = OperatingSystem.IsWindows()
            ? ["nvcuda.dll"]
            : ["libcuda.so.1", "libcuda.so"];
        if (TryLoad(names, out _))
        {
            reason = "";
            return true;
        }

        reason = OperatingSystem.IsWindows()
            ? "nvcuda.dll did not load. Install a current NVIDIA driver."
            : "libcuda.so did not load. Install a current NVIDIA driver.";
        return false;
    }

    public static bool TryLoadCublas(out IntPtr handle, out string reason)
    {
        string[] names = OperatingSystem.IsWindows()
            ? ["cublas64_13.dll", "cublas64_12.dll"]
            : ["libcublas.so.13", "libcublas.so.12", "libcublas.so"];
        if (TryLoad(names, out handle))
        {
            reason = "";
            return true;
        }

        handle = IntPtr.Zero;
        reason = "cuBLAS did not load (tried " + string.Join(", ", names) + "). Install the CUDA Toolkit 12.8 or newer and open a new terminal so CUDA_PATH is set.";
        return false;
    }

    public static bool TryLoadNvrtc(out IntPtr handle, out string reason)
    {
        string[] names = OperatingSystem.IsWindows()
            ? ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll"]
            : ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"];
        if (TryLoad(names, out handle))
        {
            reason = "";
            return true;
        }

        handle = IntPtr.Zero;
        reason = "NVRTC did not load (tried " + string.Join(", ", names) + "). Install the CUDA Toolkit 12.8 or newer. The driver alone cannot compile the Qwen kernels.";
        return false;
    }

    private static bool TryLoad(string[] names, out IntPtr handle)
    {
        foreach (string candidate in Candidates(names))
        {
            if (NativeLibrary.TryLoad(candidate, out handle))
                return true;
        }

        handle = IntPtr.Zero;
        return false;
    }

    private static IEnumerable<string> Candidates(string[] names)
    {
        foreach (string name in names)
            yield return name;

        string? cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrEmpty(cudaPath))
        {
            foreach (string name in names)
            {
                yield return Path.Combine(cudaPath, "bin", name);
                yield return Path.Combine(cudaPath, "lib64", name);
                yield return Path.Combine(cudaPath, "lib", name);
            }
        }

        if (OperatingSystem.IsWindows())
        {
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "NVIDIA GPU Computing Toolkit", "CUDA");
            if (Directory.Exists(root))
            {
                foreach (string dir in Directory.GetDirectories(root).OrderByDescending(static path => Path.GetFileName(path), StringComparer.OrdinalIgnoreCase))
                {
                    foreach (string name in names)
                        yield return Path.Combine(dir, "bin", name);
                }
            }
        }
        else
        {
            string[] dirs = ["/usr/local/cuda/lib64", "/usr/local/cuda/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/wsl/lib"];
            foreach (string dir in dirs)
            {
                foreach (string name in names)
                    yield return Path.Combine(dir, name);
            }
        }
    }
}

/// <summary>
/// cuBLAS is stdcall on Windows and cdecl on Linux. The symbols are the _v2 exports.
/// </summary>
internal sealed class CublasApi
{
    public const int OpN = 0;
    public const int OpT = 1;
    public const int DataR32F = 0;
    public const int DataR16F = 2;
    public const int Compute32F = 68;
    public const int Compute32FPedantic = 69;
    public const int GemmDefault = -1;

    private readonly CublasThunks _api;

    private CublasApi(CublasThunks api) => _api = api;

    public static CublasApi Load(IntPtr library)
    {
        if (OperatingSystem.IsWindows())
            return new CublasApi(new StdcallCublas(library));
        return new CublasApi(new CdeclCublas(library));
    }

    public void Create(out IntPtr handle) => Check(nameof(Create), _api.Create(out handle));
    public void Destroy(IntPtr handle) => Check(nameof(Destroy), _api.Destroy(handle));
    public void SetStream(IntPtr handle, IntPtr stream) => Check(nameof(SetStream), _api.SetStream(handle, stream));
    public void SetWorkspace(IntPtr handle, IntPtr workspace, nuint bytes) => Check(nameof(SetWorkspace), _api.SetWorkspace(handle, workspace, bytes));

    public unsafe void GemmEx(
        IntPtr handle,
        int transa,
        int transb,
        int m,
        int n,
        int k,
        float* alpha,
        IntPtr a,
        int aType,
        int lda,
        IntPtr b,
        int bType,
        int ldb,
        float* beta,
        IntPtr c,
        int cType,
        int ldc,
        int compute,
        int algo)
    {
        Check("cublasGemmEx", _api.GemmEx(handle, transa, transb, m, n, k, alpha, a, aType, lda, b, bType, ldb, beta, c, cType, ldc, compute, algo));
    }

    private void Check(string call, int status)
    {
        if (status == 0)
            return;
        string message = "unknown";
        IntPtr text = _api.StatusString(status);
        if (text != IntPtr.Zero)
            message = Marshal.PtrToStringUTF8(text) ?? message;
        throw new InvalidOperationException($"cuBLAS {call} failed with status {status} ({message}).");
    }

    private abstract class CublasThunks
    {
        public abstract int Create(out IntPtr handle);
        public abstract int Destroy(IntPtr handle);
        public abstract int SetStream(IntPtr handle, IntPtr stream);
        public abstract int SetWorkspace(IntPtr handle, IntPtr workspace, nuint bytes);
        public abstract unsafe int GemmEx(IntPtr handle, int transa, int transb, int m, int n, int k, float* alpha, IntPtr a, int aType, int lda, IntPtr b, int bType, int ldb, float* beta, IntPtr c, int cType, int ldc, int compute, int algo);
        public abstract IntPtr StatusString(int status);
    }

    private sealed unsafe class CdeclCublas : CublasThunks
    {
        private readonly delegate* unmanaged[Cdecl]<IntPtr*, int> _create;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, int> _destroy;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int> _setStream;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, IntPtr, nuint, int> _setWorkspace;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, int, int, int, int, int, float*, IntPtr, int, int, IntPtr, int, int, float*, IntPtr, int, int, int, int, int> _gemm;
        private readonly delegate* unmanaged[Cdecl]<int, IntPtr> _status;

        public CdeclCublas(IntPtr library)
        {
            _create = (delegate* unmanaged[Cdecl]<IntPtr*, int>)NativeLibrary.GetExport(library, "cublasCreate_v2");
            _destroy = (delegate* unmanaged[Cdecl]<IntPtr, int>)NativeLibrary.GetExport(library, "cublasDestroy_v2");
            _setStream = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, int>)NativeLibrary.GetExport(library, "cublasSetStream_v2");
            _setWorkspace = (delegate* unmanaged[Cdecl]<IntPtr, IntPtr, nuint, int>)NativeLibrary.GetExport(library, "cublasSetWorkspace_v2");
            _gemm = (delegate* unmanaged[Cdecl]<IntPtr, int, int, int, int, int, float*, IntPtr, int, int, IntPtr, int, int, float*, IntPtr, int, int, int, int, int>)NativeLibrary.GetExport(library, "cublasGemmEx");
            _status = (delegate* unmanaged[Cdecl]<int, IntPtr>)NativeLibrary.GetExport(library, "cublasGetStatusString");
        }

        public override int Create(out IntPtr handle)
        {
            IntPtr local;
            int status = _create(&local);
            handle = local;
            return status;
        }

        public override int Destroy(IntPtr handle) => _destroy(handle);
        public override int SetStream(IntPtr handle, IntPtr stream) => _setStream(handle, stream);
        public override int SetWorkspace(IntPtr handle, IntPtr workspace, nuint bytes) => _setWorkspace(handle, workspace, bytes);
        public override int GemmEx(IntPtr handle, int transa, int transb, int m, int n, int k, float* alpha, IntPtr a, int aType, int lda, IntPtr b, int bType, int ldb, float* beta, IntPtr c, int cType, int ldc, int compute, int algo)
            => _gemm(handle, transa, transb, m, n, k, alpha, a, aType, lda, b, bType, ldb, beta, c, cType, ldc, compute, algo);
        public override IntPtr StatusString(int status) => _status(status);
    }

    private sealed unsafe class StdcallCublas : CublasThunks
    {
        private readonly delegate* unmanaged[Stdcall]<IntPtr*, int> _create;
        private readonly delegate* unmanaged[Stdcall]<IntPtr, int> _destroy;
        private readonly delegate* unmanaged[Stdcall]<IntPtr, IntPtr, int> _setStream;
        private readonly delegate* unmanaged[Stdcall]<IntPtr, IntPtr, nuint, int> _setWorkspace;
        private readonly delegate* unmanaged[Stdcall]<IntPtr, int, int, int, int, int, float*, IntPtr, int, int, IntPtr, int, int, float*, IntPtr, int, int, int, int, int> _gemm;
        private readonly delegate* unmanaged[Stdcall]<int, IntPtr> _status;

        public StdcallCublas(IntPtr library)
        {
            _create = (delegate* unmanaged[Stdcall]<IntPtr*, int>)NativeLibrary.GetExport(library, "cublasCreate_v2");
            _destroy = (delegate* unmanaged[Stdcall]<IntPtr, int>)NativeLibrary.GetExport(library, "cublasDestroy_v2");
            _setStream = (delegate* unmanaged[Stdcall]<IntPtr, IntPtr, int>)NativeLibrary.GetExport(library, "cublasSetStream_v2");
            _setWorkspace = (delegate* unmanaged[Stdcall]<IntPtr, IntPtr, nuint, int>)NativeLibrary.GetExport(library, "cublasSetWorkspace_v2");
            _gemm = (delegate* unmanaged[Stdcall]<IntPtr, int, int, int, int, int, float*, IntPtr, int, int, IntPtr, int, int, float*, IntPtr, int, int, int, int, int>)NativeLibrary.GetExport(library, "cublasGemmEx");
            _status = (delegate* unmanaged[Stdcall]<int, IntPtr>)NativeLibrary.GetExport(library, "cublasGetStatusString");
        }

        public override int Create(out IntPtr handle)
        {
            IntPtr local;
            int status = _create(&local);
            handle = local;
            return status;
        }

        public override int Destroy(IntPtr handle) => _destroy(handle);
        public override int SetStream(IntPtr handle, IntPtr stream) => _setStream(handle, stream);
        public override int SetWorkspace(IntPtr handle, IntPtr workspace, nuint bytes) => _setWorkspace(handle, workspace, bytes);
        public override int GemmEx(IntPtr handle, int transa, int transb, int m, int n, int k, float* alpha, IntPtr a, int aType, int lda, IntPtr b, int bType, int ldb, float* beta, IntPtr c, int cType, int ldc, int compute, int algo)
            => _gemm(handle, transa, transb, m, n, k, alpha, a, aType, lda, b, bType, ldb, beta, c, cType, ldc, compute, algo);
        public override IntPtr StatusString(int status) => _status(status);
    }
}

internal static class NvrtcCompiler
{
    public static byte[] Compile(IntPtr library, string source, int major, int minor, Action<string>? log)
    {
        var api = new NvrtcApi(library);
        IntPtr program = IntPtr.Zero;
        byte[] src = Encoding.UTF8.GetBytes(source + "\0");
        byte[] name = "qwen_kernels.cu\0"u8.ToArray();
        try
        {
            unsafe
            {
                fixed (byte* srcPtr = src)
                fixed (byte* namePtr = name)
                {
                    int created = api.Create(&program, srcPtr, namePtr);
                    if (created != 0)
                        throw new InvalidOperationException("nvrtcCreateProgram failed: " + api.Error(created));
                }
            }

            string arch = $"compute_{major}{minor}";
            string[] includes = CudaIncludePaths.Resolve();
            log?.Invoke("NVRTC include " + string.Join(", ", includes));
            byte[] optArch = Encoding.UTF8.GetBytes("--gpu-architecture=" + arch + "\0");
            byte[] optFmad = "--fmad=true\0"u8.ToArray();
            byte[] optInc = Encoding.UTF8.GetBytes("--include-path=" + includes[0] + "\0");
            byte[]? optCccl = includes.Length > 1 ? Encoding.UTF8.GetBytes("--include-path=" + includes[1] + "\0") : null;
            int optionCount = optCccl is null ? 3 : 4;
            int compiled;
            unsafe
            {
                fixed (byte* archPtr = optArch)
                fixed (byte* fmadPtr = optFmad)
                fixed (byte* incPtr = optInc)
                fixed (byte* ccclPtr = optCccl)
                {
                    byte*[] opts = optCccl is null
                        ? new byte*[] { archPtr, fmadPtr, incPtr }
                        : new byte*[] { archPtr, fmadPtr, incPtr, ccclPtr };
                    fixed (byte** optPtr = opts)
                        compiled = api.Compile(program, optionCount, optPtr);
                }
            }

            string compilerLog = api.ReadLog(program);
            if (compilerLog.Length > 0)
                log?.Invoke("NVRTC: " + compilerLog.Trim());
            if (compiled != 0)
                throw new InvalidOperationException(CompileFailure(arch, compilerLog));

            return api.ReadPtx(program);
        }
        finally
        {
            if (program != IntPtr.Zero)
                api.Destroy(ref program);
        }
    }

    private static string CompileFailure(string arch, string compilerLog)
    {
        if (compilerLog.Contains("cuda_fp16.h", StringComparison.Ordinal))
            return "NVRTC could not open cuda_fp16.h. Set CUDA_PATH to the toolkit root so include/cuda_fp16.h is on the NVRTC include path. This is not a compute-capability error. " + compilerLog;
        if (compilerLog.Contains(arch, StringComparison.Ordinal) || compilerLog.Contains("gpu-architecture", StringComparison.OrdinalIgnoreCase))
            return $"NVRTC does not know {arch}. An RTX 5070 Ti (sm_120) needs the CUDA Toolkit 12.8 or newer. {compilerLog}";
        return $"NVRTC could not compile for {arch}. {compilerLog}";
    }

    private sealed unsafe class NvrtcApi
    {
        private readonly delegate* unmanaged[Cdecl]<IntPtr*, byte*, byte*, int, IntPtr, IntPtr, int> _create;
        private readonly delegate* unmanaged[Cdecl]<IntPtr*, int> _destroy;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, int, byte**, int> _compile;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, nuint*, int> _ptxSize;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, byte*, int> _ptx;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, nuint*, int> _logSize;
        private readonly delegate* unmanaged[Cdecl]<IntPtr, byte*, int> _log;
        private readonly delegate* unmanaged[Cdecl]<int, IntPtr> _error;

        public NvrtcApi(IntPtr library)
        {
            _create = (delegate* unmanaged[Cdecl]<IntPtr*, byte*, byte*, int, IntPtr, IntPtr, int>)NativeLibrary.GetExport(library, "nvrtcCreateProgram");
            _destroy = (delegate* unmanaged[Cdecl]<IntPtr*, int>)NativeLibrary.GetExport(library, "nvrtcDestroyProgram");
            _compile = (delegate* unmanaged[Cdecl]<IntPtr, int, byte**, int>)NativeLibrary.GetExport(library, "nvrtcCompileProgram");
            _ptxSize = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)NativeLibrary.GetExport(library, "nvrtcGetPTXSize");
            _ptx = (delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)NativeLibrary.GetExport(library, "nvrtcGetPTX");
            _logSize = (delegate* unmanaged[Cdecl]<IntPtr, nuint*, int>)NativeLibrary.GetExport(library, "nvrtcGetProgramLogSize");
            _log = (delegate* unmanaged[Cdecl]<IntPtr, byte*, int>)NativeLibrary.GetExport(library, "nvrtcGetProgramLog");
            _error = (delegate* unmanaged[Cdecl]<int, IntPtr>)NativeLibrary.GetExport(library, "nvrtcGetErrorString");
        }

        public int Create(IntPtr* program, byte* source, byte* name) => _create(program, source, name, 0, IntPtr.Zero, IntPtr.Zero);
        public int Compile(IntPtr program, int count, byte** options) => _compile(program, count, options);
        public void Destroy(ref IntPtr program)
        {
            IntPtr local = program;
            _destroy(&local);
            program = local;
        }

        public string Error(int code)
        {
            IntPtr text = _error(code);
            return text == IntPtr.Zero ? code.ToString() : Marshal.PtrToStringUTF8(text) ?? code.ToString();
        }

        public string ReadLog(IntPtr program)
        {
            nuint size = 0;
            if (_logSize(program, &size) != 0 || size <= 1)
                return "";
            byte[] buffer = new byte[(int)size];
            fixed (byte* p = buffer)
            {
                if (_log(program, p) != 0)
                    return "";
            }
            return Encoding.UTF8.GetString(buffer).TrimEnd('\0');
        }

        public byte[] ReadPtx(IntPtr program)
        {
            nuint size = 0;
            if (_ptxSize(program, &size) != 0 || size == 0)
                throw new InvalidOperationException("nvrtcGetPTXSize failed.");
            byte[] buffer = new byte[(int)size];
            fixed (byte* p = buffer)
            {
                int status = _ptx(program, p);
                if (status != 0)
                    throw new InvalidOperationException("nvrtcGetPTX failed: " + Error(status));
            }
            return buffer;
        }
    }
}
