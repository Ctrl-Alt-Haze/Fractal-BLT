using System.Reflection;
using System.Runtime.InteropServices;
using FractalBridge;
using FractalInfer;

namespace FractalInfer.Tests;

public class CudaContractTests
{
    [Fact]
    public void SizeDependentDriverImportsUseV2EntryPoints()
    {
        var expected = new Dictionary<string, string>
        {
            ["cuCtxCreate"] = "cuCtxCreate_v2",
            ["cuMemAlloc"] = "cuMemAlloc_v2",
            ["cuMemFree"] = "cuMemFree_v2",
            ["cuMemHostRegister"] = "cuMemHostRegister_v2",
            ["cuStreamDestroy"] = "cuStreamDestroy_v2",
            ["cuCtxDestroy"] = "cuCtxDestroy_v2",
            ["cuCtxPushCurrent"] = "cuCtxPushCurrent_v2",
            ["cuCtxPopCurrent"] = "cuCtxPopCurrent_v2",
            ["cuMemcpyHtoDAsync"] = "cuMemcpyHtoDAsync_v2",
            ["cuMemcpyHtoD"] = "cuMemcpyHtoD_v2",
            ["cuMemcpyDtoHAsync"] = "cuMemcpyDtoHAsync_v2",
            ["cuDevicePrimaryCtxRelease"] = "cuDevicePrimaryCtxRelease_v2",
            ["cuMemGetInfo"] = "cuMemGetInfo_v2",
        };

        foreach ((string methodName, string entry) in expected)
        {
            MethodInfo? method = typeof(CudaNative).GetMethod(methodName);
            Assert.NotNull(method);
            var import = method!.GetCustomAttribute<LibraryImportAttribute>();
            Assert.NotNull(import);
            Assert.Equal(entry, import!.EntryPoint);
        }
    }

    [Fact]
    public void IncludePath_PrefersCudaPathThenNewestVersionedVariable()
    {
        string root = Directory.CreateTempSubdirectory("fractal-cuda-include").FullName;
        try
        {
            string include = Path.Combine(root, "include");
            Directory.CreateDirectory(Path.Combine(include, "cccl"));
            File.WriteAllText(Path.Combine(include, "cuda_fp16.h"), "// test header\n");
            string older = Directory.CreateTempSubdirectory("fractal-cuda-old").FullName;
            try
            {
                var variables = new Dictionary<string, string?>
                {
                    ["CUDA_PATH_V12_0"] = older,
                    ["CUDA_PATH_V13_0"] = root,
                };

                string[] paths = CudaIncludePaths.Resolve(variables, [], out string detail);
                Assert.Equal(include, paths[0]);
                Assert.Contains(Path.Combine(include, "cccl"), paths);
                Assert.Contains("Using", detail);

                variables["CUDA_PATH"] = older;
                paths = CudaIncludePaths.Resolve(variables, [], out _);
                Assert.Equal(include, paths[0]);

                InvalidOperationException missing = Assert.Throws<InvalidOperationException>(() =>
                    CudaIncludePaths.Resolve(new Dictionary<string, string?> { ["CUDA_PATH"] = older }, [], out _));
                Assert.Contains("cuda_fp16.h", missing.Message);
                Assert.DoesNotContain("12.8", missing.Message);
            }
            finally
            {
                Directory.Delete(older, recursive: true);
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void IncludePath_NamesTheHeaderWhenNothingIsInstalled()
    {
        InvalidOperationException missing = Assert.Throws<InvalidOperationException>(() => CudaIncludePaths.Resolve(new Dictionary<string, string?>(), [], out _));
        Assert.Contains("cuda_fp16.h", missing.Message);
        Assert.Contains("CUDA_PATH", missing.Message);
        Assert.DoesNotContain("12.8", missing.Message);
        Assert.DoesNotContain("older than", missing.Message);
    }

    [Fact]
    public void IncludePath_UsesSelectedCudaThenNewestVersionedDirectory()
    {
        string scratch = Directory.CreateTempSubdirectory("fractal-cuda-rank").FullName;
        try
        {
            string selected = Path.Combine(scratch, "cuda");
            string older = Path.Combine(scratch, "cuda-12.8");
            string newest = Path.Combine(scratch, "v13.0");
            string usr = Path.Combine(scratch, "usr");
            foreach (string dir in new[] { selected, older, newest, usr })
            {
                Directory.CreateDirectory(Path.Combine(dir, "include"));
                File.WriteAllText(Path.Combine(dir, "include", "cuda_fp16.h"), "// test header\n");
            }

            string[] paths = CudaIncludePaths.Resolve(
                new Dictionary<string, string?>(),
                [usr, older, newest, selected],
                out _);
            Assert.Equal(Path.Combine(selected, "include"), paths[0]);

            paths = CudaIncludePaths.Resolve(
                new Dictionary<string, string?>(),
                [usr, older, newest],
                out _);
            Assert.Equal(Path.Combine(newest, "include"), paths[0]);
        }
        finally
        {
            Directory.Delete(scratch, recursive: true);
        }
    }

    [Fact]
    public void Summarize_ReportsMedianMinAndMax()
    {
        (double median, double min, double max) = BenchmarkReport.Summarize([10d, 30d, 20d, 40d, 50d]);
        Assert.Equal(30d, median);
        Assert.Equal(10d, min);
        Assert.Equal(50d, max);

        (median, min, max) = BenchmarkReport.Summarize([1d, 3d]);
        Assert.Equal(2d, median);
        Assert.Equal(1d, min);
        Assert.Equal(3d, max);
    }
}
