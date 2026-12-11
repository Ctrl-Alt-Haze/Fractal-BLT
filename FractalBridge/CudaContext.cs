namespace FractalBridge;

/// <summary>
/// One non-primary context from <c>cuCtxCreate</c>, destroyed by <see cref="Dispose"/>.
/// <c>cuCtxCreate</c> makes the context current on the creating thread and pushes it.
/// The current context is per thread, so every other thread calls <see cref="MakeCurrent"/>
/// before it uses memory or a stream from this context. This is not the primary context:
/// the Qwen model retains that one, and releasing it from here would drop it.
/// </summary>
public sealed class CudaContext : IDisposable
{
    private bool _alive;

    public IntPtr Handle { get; }

    public CudaContext()
    {
        CudaNative.Require(CudaNative.cuInit(0), "cuInit");
        CudaNative.Require(CudaNative.cuDeviceGet(out int device, 0), "cuDeviceGet");
        CudaNative.Require(CudaNative.cuCtxCreate(out nint ctx, 0, device), "cuCtxCreate_v2");
        Handle = ctx;
        _alive = true;
        MakeCurrent();
    }

    public void MakeCurrent()
    {
        ObjectDisposedException.ThrowIf(!_alive, this);
        CudaNative.Require(CudaNative.cuCtxSetCurrent(Handle), "cuCtxSetCurrent");
        CudaNative.Require(CudaNative.cuCtxGetCurrent(out nint current), "cuCtxGetCurrent");
        if (current == Handle)
            return;

        CudaNative.Require(CudaNative.cuCtxPushCurrent(Handle), "cuCtxPushCurrent_v2");
        CudaNative.Require(CudaNative.cuCtxGetCurrent(out current), "cuCtxGetCurrent");
        if (current != Handle)
            throw new InvalidOperationException($"CUDA context 0x{Handle:X} is not current on this thread (current is 0x{current:X}).");
    }

    public void Dispose()
    {
        if (!_alive)
            return;
        _alive = false;
        try
        {
            CudaNative.Require(CudaNative.cuCtxSetCurrent(Handle), "cuCtxSetCurrent");
            CudaNative.Require(CudaNative.cuCtxDestroy(Handle), "cuCtxDestroy_v2");
        }
        catch (CudaException)
        {
            // A second dispose, or a context another thread already destroyed, must not throw out of Dispose.
        }
    }
}
