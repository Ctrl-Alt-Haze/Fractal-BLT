using System.Runtime.InteropServices;
using System.Text;
using FractalBridge;

namespace FractalInfer;

/// <summary>
/// Reports whether a CUDA device, cuBLAS, and NVRTC are all present.
/// Does not compile kernels and does not allocate device memory.
/// </summary>
public static class GpuProbe
{
    public const string RequireVariable = "FRACTAL_REQUIRE_GPU";

    private static readonly object Gate = new();
    private static bool _cached;
    private static bool _ok;
    private static string _reason = "";

    public static bool IsRequired => Environment.GetEnvironmentVariable(RequireVariable) == "1";

    public static bool TryProbe(out string reason)
    {
        lock (Gate)
        {
            if (_cached)
            {
                reason = _reason;
                return _ok;
            }

            _ok = Probe(out _reason);
            _cached = true;
            reason = _reason;
            return _ok;
        }
    }

    /// <summary>
    /// When <c>FRACTAL_REQUIRE_GPU=1</c> and no device is available, throws.
    /// Otherwise returns without changing the skip/pass decision.
    /// </summary>
    public static void ThrowIfRequired()
    {
        if (!IsRequired)
            return;
        if (!TryProbe(out string reason))
            throw new InvalidOperationException(RequireVariable + "=1 but no GPU backend is available. " + reason);
    }

    private static bool Probe(out string reason)
    {
        if (!GpuLibraries.TryLoadDriver(out reason))
            return false;

        try
        {
            CudaNative.CUresult init = CudaNative.cuInit(0);
            if (init != CudaNative.CUresult.CUDA_SUCCESS)
            {
                reason = "cuInit failed (" + init + "). The NVIDIA driver is installed but did not start.";
                return false;
            }

            CudaNative.CUresult countResult = CudaNative.cuDeviceGetCount(out int count);
            if (countResult != CudaNative.CUresult.CUDA_SUCCESS || count <= 0)
            {
                reason = "The CUDA driver loaded and reported no device.";
                return false;
            }

            CudaNative.CUresult deviceResult = CudaNative.cuDeviceGet(out int device, 0);
            if (deviceResult != CudaNative.CUresult.CUDA_SUCCESS)
            {
                reason = "cuDeviceGet failed (" + deviceResult + ").";
                return false;
            }

            string name = ReadName(device);
            CudaNative.cuDeviceGetAttribute(out int major, CudaNative.AttributeComputeCapabilityMajor, device);
            CudaNative.cuDeviceGetAttribute(out int minor, CudaNative.AttributeComputeCapabilityMinor, device);
            if (!GpuLibraries.TryLoadCublas(out _, out string cublasReason))
            {
                reason = $"CUDA device {name} (compute {major}.{minor}) is present, but {cublasReason}";
                return false;
            }

            if (!GpuLibraries.TryLoadNvrtc(out _, out string nvrtcReason))
            {
                reason = $"CUDA device {name} (compute {major}.{minor}) is present, but {nvrtcReason}";
                return false;
            }

            reason = $"{name}, compute {major}.{minor}";
            return true;
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException or CudaException)
        {
            reason = "CUDA driver call failed (" + ex.GetType().Name + ": " + ex.Message + ").";
            return false;
        }
    }

    private static string ReadName(int device)
    {
        byte[] buffer = new byte[256];
        unsafe
        {
            fixed (byte* p = buffer)
            {
                if (CudaNative.cuDeviceGetName((IntPtr)p, buffer.Length, device) != CudaNative.CUresult.CUDA_SUCCESS)
                    return "CUDA device 0";
            }
        }

        int end = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, end < 0 ? buffer.Length : end);
    }
}
