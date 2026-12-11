namespace FractalInfer;

/// <summary>
/// Finds the CUDA toolkit include directory that contains cuda_fp16.h.
/// NVRTC does not search the toolkit on its own.
/// </summary>
public static class CudaIncludePaths
{
    public static string[] Resolve()
    {
        var variables = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        foreach (System.Collections.DictionaryEntry entry in Environment.GetEnvironmentVariables())
        {
            if (entry.Key is string key && entry.Value is string value)
                variables[key] = value;
        }

        return Resolve(variables, DefaultDirectories(), out _);
    }

    public static string[] Resolve(IReadOnlyDictionary<string, string?> variables, IEnumerable<string> extraDirectories, out string detail)
    {
        var searched = new List<string>();
        variables.TryGetValue("CUDA_PATH", out string? cudaPath);
        if (TryInclude(cudaPath, "CUDA_PATH", searched, out string? chosen))
            return Finish(chosen!, out detail);

        var versioned = new List<(Version Version, string Root)>();
        foreach (KeyValuePair<string, string?> entry in variables)
        {
            if (entry.Value is null || !entry.Key.StartsWith("CUDA_PATH_V", StringComparison.OrdinalIgnoreCase))
                continue;
            if (TryParseVersion(entry.Key["CUDA_PATH_V".Length..], out Version? version) && version != null)
                versioned.Add((version, entry.Value));
        }

        foreach ((Version _, string root) in versioned.OrderByDescending(pair => pair.Version))
        {
            if (TryInclude(root, entryLabel: "CUDA_PATH_V*", searched, out chosen))
                return Finish(chosen!, out detail);
        }

        foreach (string root in RankedDefaults(extraDirectories))
        {
            if (TryInclude(root, "default install", searched, out chosen))
                return Finish(chosen!, out detail);
        }

        detail = searched.Count == 0
            ? "No CUDA toolkit directories were found."
            : "Searched: " + string.Join("; ", searched) + ".";
        throw new InvalidOperationException(
            "NVRTC could not find cuda_fp16.h. Set CUDA_PATH to the CUDA Toolkit root, the directory that contains include" +
            Path.DirectorySeparatorChar + "cuda_fp16.h. " + detail);
    }

    public static IEnumerable<string> DefaultDirectories()
    {
        if (OperatingSystem.IsWindows())
        {
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "NVIDIA GPU Computing Toolkit", "CUDA");
            if (!Directory.Exists(root))
                yield break;
            foreach (string dir in Directory.GetDirectories(root))
                yield return dir;
            yield break;
        }

        yield return "/usr/local/cuda";
        if (Directory.Exists("/usr/local"))
        {
            foreach (string dir in Directory.GetDirectories("/usr/local", "cuda-*"))
                yield return dir;
        }

        yield return "/usr";
    }

    private static string[] Finish(string include, out string detail)
    {
        var paths = new List<string> { include };
        string cccl = Path.Combine(include, "cccl");
        if (Directory.Exists(cccl))
            paths.Add(cccl);
        detail = "Using " + include + ".";
        return paths.ToArray();
    }

    private static bool TryInclude(string? root, string entryLabel, List<string> searched, out string? include)
    {
        include = null;
        if (string.IsNullOrWhiteSpace(root))
        {
            searched.Add(entryLabel + " is unset");
            return false;
        }

        string candidate = Path.Combine(root, "include");
        string header = Path.Combine(candidate, "cuda_fp16.h");
        if (File.Exists(header))
        {
            include = candidate;
            return true;
        }

        if (File.Exists(Path.Combine(root, "cuda_fp16.h")))
        {
            include = root;
            return true;
        }

        searched.Add(entryLabel + " " + header + " missing");
        return false;
    }

    private static bool TryParseVersion(string text, out Version? version)
    {
        version = null;
        string cleaned = text.Trim().TrimStart('v', 'V').Replace('_', '.');
        return Version.TryParse(cleaned, out version);
    }

    /// <summary>
    /// A directory named <c>cuda</c> is the selected toolkit (<c>/usr/local/cuda</c>).
    /// Versioned directories come next, newest first (<c>v13.0</c>, <c>cuda-12.8</c>).
    /// Anything else, including <c>/usr</c>, is last.
    /// </summary>
    private static IEnumerable<string> RankedDefaults(IEnumerable<string> directories)
    {
        var versioned = new List<(Version Version, string Root)>();
        var selected = new List<string>();
        var rest = new List<string>();
        foreach (string root in directories)
        {
            string name = Path.GetFileName(root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            if (string.Equals(name, "cuda", StringComparison.OrdinalIgnoreCase))
                selected.Add(root);
            else if (TryDirectoryVersion(name, out Version? version) && version != null)
                versioned.Add((version, root));
            else
                rest.Add(root);
        }

        foreach (string root in selected)
            yield return root;
        foreach ((Version _, string root) in versioned.OrderByDescending(pair => pair.Version))
            yield return root;
        foreach (string root in rest)
            yield return root;
    }

    private static bool TryDirectoryVersion(string name, out Version? version)
    {
        int dash = name.LastIndexOf('-');
        if (dash >= 0 && dash < name.Length - 1 && TryParseVersion(name[(dash + 1)..], out version))
            return true;
        return TryParseVersion(name, out version);
    }
}
