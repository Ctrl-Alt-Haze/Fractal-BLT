using FractalBridge;

namespace FractalStreamer.Tests;

[CollectionDefinition("streamer-cuda", DisableParallelization = true)]
public sealed class StreamerCudaCollection
{
}

/// <summary>
/// Sets <see cref="FactAttribute.Skip"/> when libcuda cannot be loaded, so
/// <c>dotnet test</c> reports the test as skipped.
/// </summary>
internal sealed class RequiresCudaFactAttribute : FactAttribute
{
    public RequiresCudaFactAttribute()
    {
        try
        {
            CudaNative.cuInit(0);
            CudaNative.cuDeviceGet(out int _, 0);
        }
        catch (Exception ex)
        {
            Skip = "No CUDA device on this machine (" + ex.GetType().Name + ").";
        }
    }
}
