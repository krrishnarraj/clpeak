// The presenter of processors and devices: docs/format-v4.md § Showing a
// device.  Its twin is app/lib/src/model/device_text.dart, step for step.
#include <common/device_text.h>

#include <algorithm>
#include <map>

namespace xpupeak {

namespace {

std::string joined(const std::vector<std::string> &parts, const char *sep = " · ")
{
    std::string out;
    for (const std::string &p : parts)
    {
        if (p.empty()) continue;
        if (!out.empty()) out += sep;
        out += p;
    }
    return out;
}

// GHz to one decimal, rounded half up in whole tenths, so both presenters
// round alike: 2450 MHz is "2.5 GHz".
std::string clockText(unsigned mhz)
{
    const unsigned tenths = (mhz + 50) / 100;
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GHz";
}

// GB (of 2^30 bytes) to one decimal, MB below one GB, rounded as clockText.
std::string memoryText(std::uint64_t bytes)
{
    const std::uint64_t gb = 1ull << 30, mb = 1ull << 20;
    if (bytes >= gb)
    {
        const std::uint64_t tenths = (bytes * 10 + gb / 2) / gb;
        return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
    }
    return std::to_string((bytes + mb / 2) / mb) + " MB";
}

std::string counted(unsigned n, const std::string &unit)
{
    return std::to_string(n) + " " + unit + (n == 1 ? "" : "s");
}

std::string kindWord(const std::string &kind)
{
    if (kind == "cpu") return "CPU";
    if (kind == "gpu") return "GPU";
    if (kind == "npu") return "NPU";
    if (kind == "accelerator") return "Accelerator";
    return kind;
}

// How many units: a CPU's cores, any other's compute units by what one is
// called ("SM", "core"); "" where the facts give no count.
std::string unitsCount(const std::string &kind, const HardwareFacts &f)
{
    if (kind == "cpu")
        return f.cpu.cores ? counted(f.cpu.cores, "core") : std::string();
    if (!f.computeUnits) return "";
    return counted(f.computeUnits, f.computeUnit.empty() ? "unit" : f.computeUnit);
}

std::string clusterLetters(const std::string &kind)
{
    if (kind == "prime") return "X";
    if (kind == "performance") return "P";
    if (kind == "efficiency") return "E";
    if (kind == "low_power") return "LP";
    return " " + kind;
}

std::vector<std::string> factParts(const std::string &kind, const HardwareFacts &f,
                                   std::uint64_t systemMemoryBytes)
{
    std::vector<std::string> parts;
    if (kind == "cpu")
    {
        const CpuFacts &c = f.cpu;
        std::vector<std::string> clusters;
        for (const CpuCluster &k : c.clusters)
            if (k.cores && !k.kind.empty())
                clusters.push_back(std::to_string(k.cores) + clusterLetters(k.kind));
        if (clusters.size() > 1) parts.push_back(joined(clusters, " + "));
        if (c.threads && c.threads != c.cores)
            parts.push_back(counted(c.threads, "thread"));
        if (c.sockets > 1) parts.push_back(counted(c.sockets, "socket"));
        unsigned mhz = 0;
        for (const CpuCluster &k : c.clusters) mhz = std::max(mhz, k.maxMhz);
        if (!mhz) mhz = f.clockMhz;
        if (mhz) parts.push_back(clockText(mhz));
        parts.push_back(c.isa);
        for (const CpuEngine &e : c.engines) parts.push_back(e.name);
        if (systemMemoryBytes) parts.push_back(memoryText(systemMemoryBytes));
        return parts;
    }
    if (kind == "gpu")
    {
        if (f.integrated == 1) parts.push_back("integrated");
        if (f.integrated == 0) parts.push_back("discrete");
        parts.push_back(f.arch);
        if (f.clockMhz) parts.push_back(clockText(f.clockMhz));
        if (f.integrated == 0 && f.memoryBytes) parts.push_back(memoryText(f.memoryBytes));
        return parts;
    }
    parts.push_back(f.arch);
    if (f.clockMhz) parts.push_back(clockText(f.clockMhz));
    return parts;
}

std::string nativeApiTitle(const std::string &word)
{
    static const std::map<std::string, std::string> titles = {
        {"vulkan", "Vulkan"},     {"metal", "Metal"},         {"d3d12", "Direct3D 12"},
        {"d3d11", "Direct3D 11"}, {"opengl", "OpenGL"},       {"opengles", "OpenGL ES"},
        {"opencl", "OpenCL"},     {"level_zero", "Level Zero"}, {"cuda", "CUDA"},
        {"hip", "HIP"},           {"webgpu", "WebGPU"},       {"native_cpu", "native CPU"},
    };
    const auto it = titles.find(word);
    return it == titles.end() ? word : it->second;
}

std::string acceleratorTitle(const std::string &word)
{
    if (word == "neural_engine") return "Neural Engine";
    if (word == "gpu") return "GPU";
    if (word == "cpu") return "CPU";
    if (word == "npu") return "NPU";
    return word;
}

// The API a backend is, as its device line names it; "" for a backend that
// is no API of its own (the CPU backend, the ML runtimes).
std::string apiTitle(const std::string &backend)
{
    if (backend == "ROCm") return "HIP";
    if (backend == "oneAPI") return "SYCL";
    for (const char *api : {"Vulkan", "OpenCL", "CUDA", "Metal", "WebGPU"})
        if (backend == api) return api;
    return "";
}

// An ML runtime's own name, for the runtime that is its device's
// implementation.
std::string runtimeTitle(const std::string &backend)
{
    if (backend == "ONNX" || backend == "CoreML" || backend == "LiteRT")
        return backendTitle(backend);
    return "";
}

// The parts of a device's software path, by row.
struct SoftwareParts {
    std::string api, platform, implementation, provider, accelerator;
};

SoftwareParts softwareParts(const DeviceResult &d)
{
    const SoftwareInfo &s = d.software;
    SoftwareParts out;
    const std::string api = apiTitle(d.backend);
    if (!api.empty() && !s.apiVersion.empty()) out.api = api + " " + s.apiVersion;
    if (d.hasPlatform()) out.platform = d.platform;

    std::string impl = s.implementation;
    if (impl.empty() && !s.version.empty()) impl = runtimeTitle(d.backend);
    if (!impl.empty()) out.implementation = impl + (s.version.empty() ? "" : " " + s.version);

    if (!s.provider.empty())
    {
        std::string p = s.provider;
        const std::string suffix = "ExecutionProvider";
        if (p.size() > suffix.size() && p.compare(p.size() - suffix.size(), suffix.size(), suffix) == 0)
            p.erase(p.size() - suffix.size());
        out.provider = p + " provider";
        // A plugin provider's own version goes with its name: ONNX Runtime
        // keeps it in `driver`, and a built-in provider has none.
        if (d.backend == "ONNX" && !s.driver.empty()) out.provider += " " + s.driver;
    }
    out.accelerator = acceleratorTitle(s.accelerator);

    // The API it runs on goes with what runs on it: the implementation,
    // else the accelerator, else the backend's API.
    if (!s.nativeApi.empty())
    {
        const std::string on = "on " + nativeApiTitle(s.nativeApi);
        if (!out.implementation.empty())
            out.implementation += " " + on;
        else if (!out.accelerator.empty())
            out.accelerator += " " + on;
        else if (!api.empty())
            out.api = (out.api.empty() ? api : out.api) + " " + on;
        else
            out.api = on;
    }
    return out;
}

} // namespace

std::string backendTitle(const std::string &backend)
{
    if (backend == "CoreML") return "Core ML";
    if (backend == "ONNX") return "ONNX Runtime";
    return backend;
}

std::string deviceExtrasTitle(const std::string &backend)
{
    return "More from " + backendTitle(backend);
}

std::string processorLabel(const ProcessorInfo &p)
{
    return joined({kindWord(p.kind), unitsCount(p.kind, p.facts)});
}

std::string processorLine(const ProcessorInfo &p, const PackageInfo *package,
                          std::uint64_t systemMemoryBytes)
{
    std::vector<std::string> parts = factParts(p.kind, p.facts, systemMemoryBytes);
    if (package && !package->name.empty() && package->name != p.name)
        parts.push_back("in " + package->name);
    return joined(parts);
}

bool driverInLine(const DeviceResult &d)
{
    return d.backend == "ONNX" && !d.software.provider.empty();
}

std::string deviceLine(const DeviceResult &d, bool withIndex)
{
    const SoftwareParts s = softwareParts(d);
    std::vector<std::string> parts = {s.api, s.platform, s.implementation, s.provider,
                                      s.accelerator};
    if (withIndex) parts.push_back("#" + std::to_string(d.deviceIndex));
    return joined(parts);
}

std::vector<std::string> deviceLines(const std::vector<const DeviceResult *> &devices)
{
    std::vector<std::string> lines;
    std::map<std::string, int> seen;
    auto twinKey = [&](size_t i) {
        return devices[i]->backend + '\x1f' + devices[i]->processor + '\x1f' + lines[i];
    };
    for (const DeviceResult *d : devices) lines.push_back(deviceLine(*d));
    for (size_t i = 0; i < devices.size(); i++) seen[twinKey(i)]++;
    std::vector<std::string> out;
    for (size_t i = 0; i < devices.size(); i++)
        out.push_back(seen[twinKey(i)] > 1 ? deviceLine(*devices[i], true) : lines[i]);
    return out;
}

std::vector<std::string> deviceTitles(const std::vector<const DeviceResult *> &devices)
{
    std::vector<std::string> out;
    for (const DeviceResult *d : devices) out.push_back(d->name);
    // The name, then with its line, then with its index: each only for the
    // ones that still read alike.
    for (const bool withIndex : {false, true})
    {
        std::map<std::string, int> seen;
        for (const std::string &t : out) seen[t]++;
        for (size_t i = 0; i < devices.size(); i++)
            if (seen[out[i]] > 1)
                out[i] = joined({devices[i]->name, deviceLine(*devices[i], withIndex)});
    }
    return out;
}

std::vector<DeviceRow> deviceRows(const DeviceResult &d, const ProcessorInfo *processor,
                                  const PackageInfo *package, std::uint64_t systemMemoryBytes)
{
    std::vector<DeviceRow> rows;
    auto row = [&](const std::string &label, const std::string &value, bool extra = false) {
        if (!value.empty()) rows.push_back({label, value, extra});
    };

    std::string hardware;
    if (processor)
        hardware = joined({unitsCount(processor->kind, processor->facts),
                           processorLine(*processor, package, systemMemoryBytes)});
    else
    {
        const std::string kind = deviceTypeString(d.type);
        hardware = joined({unitsCount(kind, d.facts),
                           joined(factParts(kind, d.facts, systemMemoryBytes))});
    }
    row("Hardware", hardware);
    row("Processor", d.processor);
    const std::string title = processor ? processor->name : d.name;
    if (d.name != title && d.name != kindWord(deviceTypeString(d.type))) row("Name", d.name);

    const SoftwareParts s = softwareParts(d);
    row("API", s.api);
    row("Platform", s.platform);
    row("Implementation", s.implementation);
    row("Provider", s.provider);
    row("Accelerator", s.accelerator);
    if (!driverInLine(d)) row("Driver", d.software.driver);
    for (const DeviceProp &p : d.properties) row(p.key, p.value, true);
    row("Linked by", d.link, true);
    return rows;
}

} // namespace xpupeak
