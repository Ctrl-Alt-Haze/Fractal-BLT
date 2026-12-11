namespace FractalBridge;

/// <summary>
/// One retain of the device-0 primary context. The driver reference-counts retains,
/// so several owners share one context and the last <see cref="Dispose"/> drops it.
/// This is not <c>cuCtxCreate</c>, which would be a second context and a leak if
/// destroyed while another owner still used the primary one.
/// The current context is per thread. Call <see cref="MakeCurrent"/> on every thread
/// that issues CUDA calls, including after an await.
/// </summary>
public sealed class CudaPrimaryContext : IDisposable
{
    private readonly int _device;
    private bool _retained;

    public IntPtr Handle { get; }

    public CudaPrimaryContext()
    {
        CudaNative.Init(0);
        CudaNative.DeviceGet(out _device, 0);
        CudaNative.PrimaryCtxRetain(out nint ctx, _device);
        _retained = true;
        Handle = ctx;
        try
        {
            CudaNative.CtxSetCurrent(ctx);
        }
        catch
        {
            Release();
            throw;
        }
    }

    public void MakeCurrent()
    {
        ObjectDisposedException.ThrowIf(!_retained, this);
        CudaNative.CtxSetCurrent(Handle);
    }

    public void Dispose() => Release();

    private void Release()
    {
        if (!_retained)
            return;
        _retained = false;
        CudaNative.PrimaryCtxRelease(_device);
    }
}
