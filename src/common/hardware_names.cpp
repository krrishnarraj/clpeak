#include <common/hardware_names.h>

namespace xpupeak {

namespace {

const NpuUnit kNpuUnits[] = {
    {Vendor::Amd,      "AMD",      "AMD XDNA NPU"},
    {Vendor::Apple,    "Apple",    "Apple Neural Engine"},
    {Vendor::Google,   "Google",   "Google Tensor TPU"},
    {Vendor::Intel,    "Intel",    "Intel NPU"},
    {Vendor::Mediatek, "MediaTek", "MediaTek APU"},
    {Vendor::Qualcomm, "Qualcomm", "Qualcomm Hexagon NPU"},
    {Vendor::Samsung,  "Samsung",  "Samsung Exynos NPU"},
};

// What an API answers in place of a name: the words kindName() gives, the one
// name AMD's Windows driver registers every XDNA NPU under, and what the host
// CPU is called where neither the OS nor the CPU says (host_cpu.cpp).
const char *const kNoNames[] = {"GPU", "CPU", "NPU", "Accelerator",
                                "NPU Compute Accelerator Device",
                                "Apple CPU", "Linux CPU", "Windows CPU", "Unknown CPU"};

// Mesa's drivers that append a chip's codename, by the driverName each
// reports: Intel's (anv and hasvk), radv, NVK, and Asahi's Honeykrisp
// ("Apple M1 Pro (G13S B1)").  `implementation` holds it for a Vulkan device;
// WebGPU's adapter description, its `driver`, begins with it in Dawn and is
// the driverInfo alone, "Mesa 26.0.8", in wgpu-native.
const char *const kMesaCodenameDrivers[] = {"Intel open-source Mesa driver", "radv", "NVK",
                                            "Honeykrisp"};
// Of Mesa's other drivers, the ones that wrap another GPU's name in
// parentheses -- Dozen and Venus.  turnip, panvk, v3dv and KosmicKrisp append
// nothing.
const char *const kMesaWrappers[] = {"Microsoft Direct3D12 (", "Virtio-GPU Venus ("};

bool startsWith(const std::string &s, const std::string &prefix)
{
    return s.compare(0, prefix.size(), prefix) == 0;
}

bool mesaAppendsCodename(const std::string &name, const SoftwareInfo &software)
{
    for (const std::string driver : kMesaCodenameDrivers)
        if (startsWith(software.implementation, driver) || startsWith(software.driver, driver + ":"))
            return true;
    if (!startsWith(software.driver, "Mesa ") || software.nativeApi != toString(NativeApi::Vulkan))
        return false;
    for (const char *wrapper : kMesaWrappers)
        if (startsWith(name, wrapper)) return false;
    return true;
}

} // namespace

std::string hardwareName(const std::string &name, const SoftwareInfo &software)
{
    const size_t open = name.rfind(" (");
    if (name.empty() || name.back() != ')' || open == std::string::npos || open == 0 ||
        !mesaAppendsCodename(name, software))
        return name;
    return name.substr(0, open);
}

const NpuUnit *npuUnitOf(Vendor vendor)
{
    for (const NpuUnit &u : kNpuUnits)
        if (u.vendor == vendor) return &u;
    return nullptr;
}

const char *kindName(DeviceType type)
{
    switch (type)
    {
    case DeviceType::Cpu: return "CPU";
    case DeviceType::Gpu: return "GPU";
    case DeviceType::Npu: return "NPU";
    default:              return "Accelerator";
    }
}

NameWorth nameWorth(const std::string &name)
{
    if (name.empty()) return NameWorth::Kind;
    for (const char *n : kNoNames)
        if (name == n) return NameWorth::Kind;
    for (const NpuUnit &u : kNpuUnits)
        if (name == u.name) return NameWorth::Unit;
    return NameWorth::Api;
}

} // namespace xpupeak
