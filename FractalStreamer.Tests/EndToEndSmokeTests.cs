using System;
using System.IO;
using System.Threading.Tasks;
using FractalBridge;
using Xunit;

namespace FractalStreamer.Tests;

[Collection("streamer-cuda")]
public class EndToEndSmokeTests : IDisposable
{
    private readonly string _tempFilePath;
    private readonly int _pageSize;

    public EndToEndSmokeTests()
    {
        _pageSize = Environment.SystemPageSize;
        _tempFilePath = Path.GetTempFileName();
        
        // Write some dummy data for testing offsets
        byte[] data = new byte[_pageSize * 4];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = (byte)(i % 256);
        }
        File.WriteAllBytes(_tempFilePath, data);
    }

    public void Dispose()
    {
        if (File.Exists(_tempFilePath))
        {
            File.Delete(_tempFilePath);
        }
    }

    [Fact]
    public void MoEBlock_CpuPath_AllocatesHostMemoryWithoutCuda()
    {
        using var block = new MoEBlock(_pageSize, useCuda: false);
        Assert.Equal(IntPtr.Zero, block.DevicePtr);
        unsafe
        {
            Assert.True(block.HostPtr != null);
            var span = new Span<byte>(block.HostPtr, 4);
            span[0] = 7;
            Assert.Equal(7, span[0]);
        }

        block.Dispose();
    }

    [Fact]
    public async Task AsyncPipelineCoordinator_CpuPath_CopiesFileBytesIntoHostBlocks()
    {
        long[] offsets = { _pageSize, _pageSize + 42 };
        long[] sizes = { 100, 100 };

        using var stagingBuffer = new MoEStagingBuffer(ringSize: 2, blockCapacity: _pageSize, useCuda: false);
        using var streamer = new TensorReader();
        using var coordinator = new AsyncPipelineCoordinator(stagingBuffer, streamer, channelCapacity: 2, useCuda: false);

        await coordinator.RunAsync(_tempFilePath, offsets, sizes);
        AssertStagingBytesMatchFile(stagingBuffer, offsets, sizes);
    }

    [RequiresCudaFact]
    public async Task AsyncPipelineCoordinator_GpuPath_CopiesFileBytesIntoHostBlocks()
    {
        long[] offsets = { _pageSize, _pageSize + 42 };
        long[] sizes = { 100, 100 };

        using var stagingBuffer = new MoEStagingBuffer(ringSize: 2, blockCapacity: _pageSize, useCuda: true);
        using var streamer = new TensorReader();
        using var coordinator = new AsyncPipelineCoordinator(stagingBuffer, streamer, channelCapacity: 2, useCuda: true);

        await coordinator.RunAsync(_tempFilePath, offsets, sizes);
        AssertStagingBytesMatchFile(stagingBuffer, offsets, sizes);
    }

    private void AssertStagingBytesMatchFile(MoEStagingBuffer staging, long[] offsets, long[] sizes)
    {
        byte[] file = File.ReadAllBytes(_tempFilePath);
        Assert.Equal(offsets.Length, staging.Blocks.Length);
        for (int i = 0; i < offsets.Length; i++)
        {
            MoEBlock block = staging.Blocks[i];
            Assert.Equal(BlockState.Empty, block.State);
            Assert.Equal(sizes[i], block.ValidBytes);
            int count = (int)sizes[i];
            int start = (int)offsets[i];
            byte[] actual = new byte[count];
            unsafe
            {
                new ReadOnlySpan<byte>(block.HostPtr, count).CopyTo(actual);
            }
            for (int b = 0; b < count; b++)
                Assert.Equal(file[start + b], actual[b]);
        }
    }
}
