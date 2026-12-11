using System.Text.Json;
using FractalInfer;

namespace FractalInfer.Tests;

public class BenchmarkReportTests
{
    [Fact]
    public void Report_LeavesLlamaCppPendingUntilALogIsSupplied()
    {
        var report = new BenchmarkReport
        {
            OperatingSystem = "test",
            CpuThreads = 1,
            Runs =
            [
                new BenchmarkRun
                {
                    Backend = "gpu",
                    Status = "skipped",
                    Reason = "no device",
                },
            ],
        };

        string markdown = report.ToMarkdown();
        Assert.Contains("pending", markdown, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("no device", markdown);
        Assert.Contains("Not measured on this machine", markdown);
        Assert.Contains("llama.cpp fp16", markdown);

        using JsonDocument json = JsonDocument.Parse(report.ToJson());
        Assert.Equal("pending", json.RootElement.GetProperty("llama_cpp").GetProperty("status").GetString());
        Assert.Equal("skipped", json.RootElement.GetProperty("runs")[0].GetProperty("status").GetString());
        Assert.Equal(JsonValueKind.Null, json.RootElement.GetProperty("runs")[0].GetProperty("prefill_tok_s").ValueKind);
    }
}
