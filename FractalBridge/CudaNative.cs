using System;
using System.Runtime.InteropServices;
using System.Runtime.Loader;

namespace FractalBridge;

/// <summary>
/// Raw P/Invoke definitions for the CUDA Driver API.
/// Requires nvcuda.dll on Windows or libcuda.so on Linux.
/// </summary>
public static partial class CudaNative
{
    private const string CudaLib = "nvcuda"; // On Linux, use NativeLibrary.SetDllImportResolver to map to libcuda.so

    static CudaNative()
    {
        CudaResolver.Init();
    }

    public enum CUresult
    {
        CUDA_SUCCESS = 0,
        // (Other error codes omitted for scaffolding brevity)
    }

    [LibraryImport(CudaLib)]
    public static partial CUresult cuInit(uint flags);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuDeviceGet(out int device, int ordinal);

    // Size-taking driver entry points must be the _v2 exports. On driver 621.40 the
    // unsuffixed symbols return CUDA_ERROR_INVALID_CONTEXT (201); the _v2 symbols return 0.
    [LibraryImport(CudaLib, EntryPoint = "cuCtxCreate_v2")]
    public static partial CUresult cuCtxCreate(out IntPtr pctx, uint flags, int dev);

    // Convenience wrappers that invoke Check()
    public static void Init(uint flags) => Check(cuInit(flags));
    public static void DeviceGet(out int device, int ordinal) => Check(cuDeviceGet(out device, ordinal));
    public static void CtxCreate(out IntPtr pctx, uint flags, int dev) => Check(cuCtxCreate(out pctx, flags, dev));
    public static void StreamCreate(out IntPtr phStream, uint flags) => Check(cuStreamCreate(out phStream, flags));
    public static void StreamDestroy(IntPtr hStream) => Check(cuStreamDestroy(hStream));
    public static void CtxDestroy(IntPtr ctx) => Check(cuCtxDestroy(ctx));
    public static void CtxPushCurrent(IntPtr ctx) => Check(cuCtxPushCurrent(ctx));
    public static void CtxPopCurrent(out IntPtr ctx) => Check(cuCtxPopCurrent(out ctx));
    public static void MemHostRegister(IntPtr p, nuint bytesize, uint Flags) => Check(cuMemHostRegister(p, bytesize, Flags));
    public static void MemHostUnregister(IntPtr p) => Check(cuMemHostUnregister(p));
    public static void MemAlloc(out IntPtr dptr, nuint bytesize) => Check(cuMemAlloc(out dptr, bytesize));
    public static void MemFree(IntPtr dptr) => Check(cuMemFree(dptr));
    public static void StreamSynchronize(IntPtr hStream) => Check(cuStreamSynchronize(hStream));
    public static void MemcpyHtoDAsync(IntPtr dstDevice, IntPtr srcHost, nuint byteCount, IntPtr hStream) => Check(cuMemcpyHtoDAsync(dstDevice, srcHost, byteCount, hStream));
    public static void MemcpyDtoHAsync(IntPtr dstHost, IntPtr srcDevice, nuint byteCount, IntPtr hStream) => Check(cuMemcpyDtoHAsync(dstHost, srcDevice, byteCount, hStream));
    public static void ModuleLoadData(out IntPtr module, IntPtr image) => Check(cuModuleLoadData(out module, image));
    public static void ModuleGetFunction(out IntPtr hfunc, IntPtr hmod, string name) => Check(cuModuleGetFunction(out hfunc, hmod, name));
    public static void LaunchKernel(IntPtr f, uint gridDimX, uint gridDimY, uint gridDimZ, uint blockDimX, uint blockDimY, uint blockDimZ, uint sharedMemBytes, IntPtr hStream, IntPtr kernelParams, IntPtr extra) => Check(cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes, hStream, kernelParams, extra));

    [LibraryImport(CudaLib, EntryPoint = "cuMemAlloc_v2")]
    public static partial CUresult cuMemAlloc(out IntPtr dptr, nuint bytesize);

    [LibraryImport(CudaLib, EntryPoint = "cuMemFree_v2")]
    public static partial CUresult cuMemFree(IntPtr dptr);

    [LibraryImport(CudaLib, EntryPoint = "cuMemHostRegister_v2")]
    public static partial CUresult cuMemHostRegister(IntPtr p, nuint bytesize, uint Flags);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuMemHostUnregister(IntPtr p);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuStreamCreate(out IntPtr phStream, uint flags);

    [LibraryImport(CudaLib, EntryPoint = "cuStreamDestroy_v2")]
    public static partial CUresult cuStreamDestroy(IntPtr hStream);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuStreamSynchronize(IntPtr hStream);

    [LibraryImport(CudaLib, EntryPoint = "cuCtxDestroy_v2")]
    public static partial CUresult cuCtxDestroy(IntPtr ctx);

    [LibraryImport(CudaLib, EntryPoint = "cuCtxPushCurrent_v2")]
    public static partial CUresult cuCtxPushCurrent(IntPtr ctx);

    [LibraryImport(CudaLib, EntryPoint = "cuCtxPopCurrent_v2")]
    public static partial CUresult cuCtxPopCurrent(out IntPtr ctx);

    [LibraryImport(CudaLib, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    public static partial CUresult cuMemcpyHtoDAsync(nint dstDevice, nint srcHost, nuint byteCount, nint hStream);

    [LibraryImport(CudaLib, EntryPoint = "cuMemcpyHtoD_v2")]
    public static partial CUresult cuMemcpyHtoD(nint dstDevice, nint srcHost, nuint byteCount);

    public static void MemcpyHtoD(IntPtr dstDevice, IntPtr srcHost, nuint byteCount) => Check(cuMemcpyHtoD(dstDevice, srcHost, byteCount));

    [LibraryImport(CudaLib, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    public static partial CUresult cuMemcpyDtoHAsync(nint dstHost, nint srcDevice, nuint byteCount, nint hStream);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuModuleLoadData(out nint module, nint image);

    [LibraryImport(CudaLib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial CUresult cuModuleGetFunction(out nint hfunc, nint hmod, string name);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuLaunchKernel(nint f, uint gridDimX, uint gridDimY, uint gridDimZ, uint blockDimX, uint blockDimY, uint blockDimZ, uint sharedMemBytes, nint hStream, nint kernelParams, nint extra);

    // These values are from cuda.h and have been stable across CUDA 11–13.
    public const int AttributeComputeCapabilityMajor = 75;
    public const int AttributeComputeCapabilityMinor = 76;

    [LibraryImport(CudaLib)]
    public static partial CUresult cuDeviceGetCount(out int count);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuDevicePrimaryCtxRetain(out nint ctx, int dev);

    [LibraryImport(CudaLib, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    public static partial CUresult cuDevicePrimaryCtxRelease(int dev);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuCtxSetCurrent(nint ctx);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuCtxGetCurrent(out nint ctx);

    [LibraryImport(CudaLib, EntryPoint = "cuMemGetInfo_v2")]
    public static partial CUresult cuMemGetInfo(out nuint free, out nuint total);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuDeviceGetAttribute(out int value, int attribute, int dev);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuDeviceGetName(nint name, int len, int dev);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuModuleUnload(nint hmod);

    public static void DeviceGetCount(out int count) => Check(cuDeviceGetCount(out count));
    public static void PrimaryCtxRetain(out nint ctx, int dev) => Check(cuDevicePrimaryCtxRetain(out ctx, dev));
    public static void PrimaryCtxRelease(int dev) => Check(cuDevicePrimaryCtxRelease(dev));
    public static void CtxSetCurrent(nint ctx) => Require(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    public static void CtxGetCurrent(out nint ctx) => Require(cuCtxGetCurrent(out ctx), "cuCtxGetCurrent");
    public static void MemGetInfo(out nuint free, out nuint total) => Check(cuMemGetInfo(out free, out total));
    public static void DeviceGetAttribute(out int value, int attribute, int dev) => Check(cuDeviceGetAttribute(out value, attribute, dev));
    public static void ModuleUnload(nint module) => Check(cuModuleUnload(module));

    public const int StreamCaptureThreadLocal = 1;

    [LibraryImport(CudaLib)]
    public static partial CUresult cuStreamBeginCapture(nint stream, int mode);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuStreamEndCapture(nint stream, out nint graph);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuGraphInstantiateWithFlags(out nint graphExec, nint graph, ulong flags);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuGraphLaunch(nint graphExec, nint stream);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuGraphDestroy(nint graph);

    [LibraryImport(CudaLib)]
    public static partial CUresult cuGraphExecDestroy(nint graphExec);

    public static void StreamBeginCapture(IntPtr stream, int mode) => Check(cuStreamBeginCapture(stream, mode));
    public static void StreamEndCapture(IntPtr stream, out IntPtr graph) => Check(cuStreamEndCapture(stream, out graph));
    public static void GraphInstantiateWithFlags(out IntPtr graphExec, IntPtr graph, ulong flags) => Check(cuGraphInstantiateWithFlags(out graphExec, graph, flags));
    public static void GraphLaunch(IntPtr graphExec, IntPtr stream) => Check(cuGraphLaunch(graphExec, stream));
    public static void GraphDestroy(IntPtr graph) => Check(cuGraphDestroy(graph));
    public static void GraphExecDestroy(IntPtr graphExec) => Check(cuGraphExecDestroy(graphExec));

    [LibraryImport(CudaLib)]
    public static partial CUresult cuGetErrorString(CUresult error, out nint pStr);

    /// <summary>
    /// Evaluates a CUDA result code and throws a detailed CudaException if it indicates failure.
    /// </summary>
    /// <param name="result">The CUresult from a CUDA Driver API call.</param>
    public static void Check(CUresult result) => Require(result, null);

    public static void Require(CUresult result, string? call)
    {
        if (result == CUresult.CUDA_SUCCESS)
            return;

        string errorMessage = "Unknown Error";
        if (cuGetErrorString(result, out nint pStr) == CUresult.CUDA_SUCCESS && pStr != 0)
            errorMessage = Marshal.PtrToStringUTF8(pStr) ?? errorMessage;
        if (!string.IsNullOrEmpty(call))
            errorMessage = call + ": " + errorMessage;
        throw new CudaException(result, errorMessage);
    }
}
