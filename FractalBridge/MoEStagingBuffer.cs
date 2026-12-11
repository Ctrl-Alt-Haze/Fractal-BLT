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
    private readonly CudaContext? _context;
    private readonly bool _ownsContext;
    private bool _hostRegistered;
    private bool _disposed;

    public MoEBlock(long capacity, bool useCuda = true)
        : this(capacity, useCuda ? new CudaContext() : null, ownsContext: useCuda)
    {
    }

    internal MoEBlock(long capacity, CudaContext context)
        : this(capacity, context, ownsContext: false)
    {
    }

    private MoEBlock(long capacity, CudaContext? context, bool ownsContext)
    {
        Capacity = capacity;
        State = BlockState.Empty;
        ValidBytes = 0;
        _context = context;
        _ownsContext = ownsContext;

        int pageSize = Environment.SystemPageSize;
        long allocSize = (capacity + pageSize - 1) & ~(pageSize - 1);
        HostPtr = NativeMemory.AlignedAlloc((nuint)allocSize, (nuint)pageSize);
        if (context == null)
            return;

        try
        {
            // cuMemHostRegister returns 201 when this thread has no current context.
            // cuCtxCreate above (or the shared context) is made current on this thread first.
            context.MakeCurrent();
            CudaNative.Require(CudaNative.cuMemHostRegister((IntPtr)HostPtr, (nuint)allocSize, 0), "cuMemHostRegister_v2");
            _hostRegistered = true;
            CudaNative.Require(CudaNative.cuMemAlloc(out IntPtr dPtr, (nuint)allocSize), "cuMemAlloc_v2");
            DevicePtr = dPtr;
        }
        catch
        {
            CleanupCuda();
            if (_ownsContext)
                context.Dispose();
            NativeMemory.AlignedFree(HostPtr);
            HostPtr = null;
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

        if (_ownsContext)
            _context?.Dispose();
    }

    private void CleanupCuda()
    {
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
        catch (ObjectDisposedException)
        {
            return;
        }

        if (_hostRegistered && HostPtr != null)
        {
            try
            {
                CudaNative.Require(CudaNative.cuMemHostUnregister((IntPtr)HostPtr), "cuMemHostUnregister");
                _hostRegistered = false;
            }
            catch (CudaException)
            {
            }
        }

        if (DevicePtr != IntPtr.Zero)
        {
            try
            {
                CudaNative.Require(CudaNative.cuMemFree(DevicePtr), "cuMemFree_v2");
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
/// When CUDA is on, one <see cref="CudaContext"/> is created before any block and
/// destroyed after every block has freed its device memory.
/// </summary>
public class MoEStagingBuffer : IDisposable
{
    private readonly CudaContext? _context;
    public MoEBlock[] Blocks { get; }

    public MoEStagingBuffer(int ringSize, long blockCapacity, bool useCuda = true)
    {
        if (useCuda)
            _context = new CudaContext();

        Blocks = new MoEBlock[ringSize];
        try
        {
            for (int i = 0; i < ringSize; i++)
                Blocks[i] = _context == null
                    ? new MoEBlock(blockCapacity, useCuda: false)
                    : new MoEBlock(blockCapacity, _context);
        }
        catch
        {
            foreach (MoEBlock block in Blocks)
                block?.Dispose();
            _context?.Dispose();
            throw;
        }
    }

    public void MakeCurrent()
    {
        if (_context == null)
            throw new InvalidOperationException("This staging buffer was created with useCuda: false.");
        _context.MakeCurrent();
    }

    public void Dispose()
    {
        foreach (MoEBlock block in Blocks)
            block?.Dispose();
        _context?.Dispose();
    }
}
