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

// What an API answers in place of a name: the words kindName() gives, and
// the one name AMD's Windows driver registers every XDNA NPU under.
const char *const kNoNames[] = {"GPU", "CPU", "NPU", "Accelerator",
                                "NPU Compute Accelerator Device"};

} // namespace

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
