using System;
using System.Runtime.InteropServices;

namespace FractalBridge;

public enum BlockState
{
    Empty,
    Filling,
    ReadyForGPU,
    Copying
}

public unsafe class MoEBlock : IDisposable
{
    public void* HostPtr { get; private set; }
    public IntPtr DevicePtr { get; private set; }
    public long Capacity { get; }
    public BlockState State { get; set; }
    public long ValidBytes { get; set; }
    private readonly bool _useCuda;
    private CudaPrimaryContext? _context;
    private bool _hostRegistered;
    private bool _disposed;

    public MoEBlock(long capacity, bool useCuda = true)
    {
        Capacity = capacity;
        State = BlockState.Empty;
        ValidBytes = 0;
        _useCuda = useCuda;

        int pageSize = Environment.SystemPageSize;
        long allocSize = (capacity + pageSize - 1) & ~(pageSize - 1);

        // Pre-allocate page-aligned unmanaged host memory
        HostPtr = NativeMemory.AlignedAlloc((nuint)allocSize, (nuint)pageSize);

        if (!useCuda)
            return;

        // cuMemHostRegister and cuMemAlloc need a current context. The staging
        // buffer is constructed before the pipeline creates its stream, so the
        // block retains the primary context itself and releases that retain on dispose.
        CudaPrimaryContext? context = null;
        try
        {
            context = new CudaPrimaryContext();
            CudaNative.MemHostRegister((IntPtr)HostPtr, (nuint)allocSize, 0);
            _hostRegistered = true;
            CudaNative.MemAlloc(out IntPtr dPtr, (nuint)allocSize);
            DevicePtr = dPtr;
            _context = context;
            context = null;
        }
        catch
        {
            _context ??= context;
            context = null;
            try
            {
                CleanupCuda();
            }
            finally
            {
                _context?.Dispose();
                _context = null;
                if (HostPtr != null)
                {
                    NativeMemory.AlignedFree(HostPtr);
                    HostPtr = null;
                }
            }
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;

        if (HostPtr != null)
        {
            CleanupCuda();
            NativeMemory.AlignedFree(HostPtr);
            HostPtr = null;
        }

        _context?.Dispose();
        _context = null;
    }

    private void CleanupCuda()
    {
        if (!_useCuda)
            return;

        if (_context == null)
            return;

        try
        {
            _context.MakeCurrent();
        }
        catch (CudaException)
        {
            return;
        }

        if (_hostRegistered && HostPtr != null)
        {
            try
            {
                CudaNative.MemHostUnregister((IntPtr)HostPtr);
                _hostRegistered = false;
            }
            catch (CudaException)
            {
                // The retain is still released by the caller.
            }
        }

        if (DevicePtr != IntPtr.Zero)
        {
            try
            {
                CudaNative.MemFree(DevicePtr);
                DevicePtr = IntPtr.Zero;
            }
            catch (CudaException)
            {
            }
        }
    }
}

/// <summary>
/// Manages a staging ring of pre-allocated blocks for double/triple buffering.
/// </summary>
public class MoEStagingBuffer : IDisposable
{
    public MoEBlock[] Blocks { get; }

    public MoEStagingBuffer(int ringSize, long blockCapacity, bool useCuda = true)
    {
        Blocks = new MoEBlock[ringSize];
        for (int i = 0; i < ringSize; i++)
        {
            try
            {
                Blocks[i] = new MoEBlock(blockCapacity, useCuda);
            }
            catch
            {
                for (int made = 0; made < i; made++)
                    Blocks[made].Dispose();
                throw;
            }
        }
    }

    public void Dispose()
    {
        foreach (MoEBlock block in Blocks)
            block?.Dispose();
    }
}
