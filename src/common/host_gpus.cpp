#include <common/host_gpus.h>
#include <common/hardware_link.h>   // the identifiers' one written form
#include <common/host_info.h>       // SystemInfo
#include <common/nvml.h>
#include <common/system_read.h>
#include <common/text.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <tuple>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
// DXCore is in the Windows SDK from 10.0.19041 on; without its header the
// list is empty, as on a Windows without its DLL.
#if __has_include(<dxcore_interface.h>)
#include <initguid.h>   // DXCore's attribute GUIDs are defined here, not in a library
#include <dxcore_interface.h>
#define XPUPEAK_HAS_DXCORE 1
#endif
#elif defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#endif
#elif defined(__linux__) && !defined(__ANDROID__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace xpupeak {

static void boardIds(HardwareFacts &f, unsigned vendor, unsigned device)
{
    if (f.idScheme != "pci" || f.vendorId.empty() || f.deviceId.empty() ||
        !vendor || !device || vendor >= 0xffff || device >= 0xffff) return;
    f.subsystemVendorId = pciIdText(vendor);
    f.subsystemDeviceId = pciIdText(device);
}

void readPciSubsystem(HardwareFacts &facts, std::uint32_t packed)
{
    boardIds(facts, packed & 0xffff, packed >> 16);
}

namespace {

// The vendors whose display-class or DXCore adapters are GPUs.  Others in the
// vocabulary put something else there: Huawei its servers' management
// controller, Microsoft Hyper-V's display and the software renderer.
[[maybe_unused]] bool makesGpus(std::uint32_t vendorId, Vendor &vendor)
{
    return vendorFromPciId(vendorId, vendor) &&
           (vendor == Vendor::Amd || vendor == Vendor::Intel || vendor == Vendor::Nvidia ||
            vendor == Vendor::Qualcomm);
}

// For the OSes that list adapters in an order of the moment (Windows puts the
// one driving the main display first).
bool idsBefore(const HostGpu &a, const HostGpu &b)
{
    return std::tie(a.facts.vendorId, a.facts.deviceId) <
           std::tie(b.facts.vendorId, b.facts.deviceId);
}
[[maybe_unused]] void sortByIds(std::vector<HostGpu> &gpus)
{
    std::stable_sort(gpus.begin(), gpus.end(), idsBefore);
}

#if defined(_WIN32) && defined(XPUPEAK_HAS_DXCORE)

// What this process holds on an adapter: on each of its nodes (more than one
// only where cards are linked), in its own memory and the system's.  False
// where the adapter does not answer.
bool bytesHeld(IDXCoreAdapter *a, std::uint64_t &bytes)
{
    bytes = 0;
    if (!a->IsQueryStateSupported(DXCoreAdapterState::AdapterMemoryBudget)) return false;
    std::uint32_t nodes = 1;
    if (a->IsPropertySupported(DXCoreAdapterProperty::PhysicalAdapterCount) &&
        FAILED(a->GetProperty(DXCoreAdapterProperty::PhysicalAdapterCount, sizeof(nodes), &nodes)))
        return false;
    for (std::uint32_t node = 0; node < nodes; node++)
        for (DXCoreSegmentGroup segment : {DXCoreSegmentGroup::Local, DXCoreSegmentGroup::NonLocal})
        {
            DXCoreAdapterMemoryBudgetNodeSegmentGroup where = {};
            where.nodeIndex    = node;
            where.segmentGroup = segment;
            DXCoreAdapterMemoryBudget held = {};
            if (FAILED(a->QueryState(DXCoreAdapterState::AdapterMemoryBudget, sizeof(where), &where,
                                     sizeof(held), &held)))
                return false;
            bytes += held.currentUsage;
        }
    return true;
}

// DXCore's adapters that render through Direct3D 11, which leaves an NPU's
// compute-only one out.  DXCore rather than DXGI: it says whether an adapter
// is hardware and whether it is integrated.  With `use`, also what this
// process holds on each, and nothing at all where one does not say.
std::vector<HostGpuUse> listAdapters(bool isVirtual, bool use)
{
    std::vector<HostGpuUse> out;
    bool answered = true;
    HMODULE lib = LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return out;   // before Windows 10 2004
    // Never freed, as no library here is (include/common/dynlib.h).
    using CreateFactory = HRESULT(WINAPI *)(REFIID, void **);
    auto create = reinterpret_cast<CreateFactory>(
        reinterpret_cast<void *>(GetProcAddress(lib, "DXCoreCreateAdapterFactory")));
    IDXCoreAdapterFactory *factory = nullptr;
    if (!create ||
        FAILED(create(__uuidof(IDXCoreAdapterFactory), reinterpret_cast<void **>(&factory))) ||
        !factory)
        return out;
    const GUID renders = DXCORE_ADAPTER_ATTRIBUTE_D3D11_GRAPHICS;
    IDXCoreAdapterList *list = nullptr;
    if (SUCCEEDED(factory->CreateAdapterList(1, &renders, __uuidof(IDXCoreAdapterList),
                                             reinterpret_cast<void **>(&list))) &&
        list)
    {
        const std::uint32_t count = list->GetAdapterCount();
        for (std::uint32_t i = 0; i < count; i++)
        {
            IDXCoreAdapter *a = nullptr;
            if (FAILED(list->GetAdapter(i, __uuidof(IDXCoreAdapter),
                                        reinterpret_cast<void **>(&a))) ||
                !a)
                continue;
            auto get = [&](DXCoreAdapterProperty what, size_t size, void *into) {
                return a->IsPropertySupported(what) && SUCCEEDED(a->GetProperty(what, size, into));
            };
            bool             hardware = false, integrated = false;
            DXCoreHardwareID id       = {};
            LUID             luid     = {};
            Vendor           vendor = Vendor::COUNT;
            if (get(DXCoreAdapterProperty::IsHardware, sizeof(hardware), &hardware) && hardware &&
                get(DXCoreAdapterProperty::HardwareID, sizeof(id), &id) &&
                makesGpus(id.vendorID, vendor))
            {
                HostGpuUse u;
                HostGpu   &g = u.gpu;
                g.facts.vendorId = pciIdText(id.vendorID);
                g.facts.deviceId = pciIdText(id.deviceID);
                if (!g.facts.deviceId.empty())
                {
                    if (id.vendorID == 0x4d4f4351) g.facts.idScheme = "acpi";
                    else if (qualifyPciPair(g.facts))
                    {
                        g.facts.revisionId = pciRevisionText(id.revision);
                        readPciSubsystem(g.facts, id.subSysID);
                    }
                }
                if (get(DXCoreAdapterProperty::InstanceLuid, sizeof(luid), &luid))
                    g.identity.luid = luidText(static_cast<std::uint32_t>(luid.LowPart),
                                               static_cast<std::int32_t>(luid.HighPart));
                if (vendor == Vendor::Qualcomm)
                    g.facts.integrated = 1;   // it makes no cards
                else if (!isVirtual && get(DXCoreAdapterProperty::IsIntegrated, sizeof(integrated),
                                           &integrated))
                    g.facts.integrated = integrated ? 1 : 0;
                std::uint64_t dedicated = 0;
                if (g.facts.integrated == 0 &&
                    get(DXCoreAdapterProperty::DedicatedAdapterMemory, sizeof(dedicated), &dedicated) &&
                    dedicated)
                {
                    g.facts.memoryKind = "dedicated";
                    g.facts.dedicatedMemoryBytes = dedicated;
                }
                // UTF-8, with its NUL in the size.
                size_t size = 0;
                if (a->IsPropertySupported(DXCoreAdapterProperty::DriverDescription) &&
                    SUCCEEDED(a->GetPropertySize(DXCoreAdapterProperty::DriverDescription, &size)) &&
                    size > 1 && size < 1024)
                {
                    std::string text(size, '\0');
                    if (get(DXCoreAdapterProperty::DriverDescription, size, &text[0]))
                        g.name = text.substr(0, text.find('\0'));
                }
                if (use && !bytesHeld(a, u.bytes)) answered = false;
                out.push_back(std::move(u));
            }
            a->Release();
        }
    }
    if (list) list->Release();
    factory->Release();
    if (!answered) out.clear();
    std::stable_sort(out.begin(), out.end(), [](const HostGpuUse &a, const HostGpuUse &b) {
        return idsBefore(a.gpu, b.gpu);
    });
    return out;
}

std::vector<HostGpu> listGpus(const SystemInfo &system)
{
    std::vector<HostGpu> out;
    for (HostGpuUse &u : listAdapters(system.isVirtual, false)) out.push_back(std::move(u.gpu));
    return out;
}

#elif defined(__APPLE__) && TARGET_OS_OSX

// A property of `entry`, or of the nearest of its parents that has it: an
// Intel Mac's accelerator hangs under the PCI device its ids are on.
CFTypeRef property(io_registry_entry_t entry, CFStringRef key, bool parents)
{
    return parents ? IORegistryEntrySearchCFProperty(
                         entry, kIOServicePlane, key, kCFAllocatorDefault,
                         kIORegistryIterateRecursively | kIORegistryIterateParents)
                   : IORegistryEntryCreateCFProperty(entry, key, kCFAllocatorDefault, 0);
}

// A little-endian number in bytes ("vendor-id") or a CFNumber.
std::uint32_t numberProperty(io_registry_entry_t entry, CFStringRef key, bool parents)
{
    std::uint32_t out = 0;
    CFTypeRef v = property(entry, key, parents);
    if (!v) return 0;
    if (CFGetTypeID(v) == CFDataGetTypeID())
    {
        const UInt8  *b = CFDataGetBytePtr(static_cast<CFDataRef>(v));
        const CFIndex n = std::min<CFIndex>(CFDataGetLength(static_cast<CFDataRef>(v)), 4);
        for (CFIndex i = 0; i < n; i++) out |= static_cast<std::uint32_t>(b[i]) << (8 * i);
    }
    else if (CFGetTypeID(v) == CFNumberGetTypeID())
    {
        std::int32_t n = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(v), kCFNumberSInt32Type, &n) && n > 0)
            out = static_cast<std::uint32_t>(n);
    }
    CFRelease(v);
    return out;
}

std::string textProperty(io_registry_entry_t entry, CFStringRef key, bool parents)
{
    std::string out;
    CFTypeRef v = property(entry, key, parents);
    if (!v) return out;
    char buf[256];
    if (CFGetTypeID(v) == CFStringGetTypeID())
    {
        if (CFStringGetCString(static_cast<CFStringRef>(v), buf, sizeof(buf), kCFStringEncodingUTF8))
            out = buf;
    }
    else if (CFGetTypeID(v) == CFDataGetTypeID())   // NUL-terminated bytes
    {
        const CFDataRef d = static_cast<CFDataRef>(v);
        out.assign(reinterpret_cast<const char *>(CFDataGetBytePtr(d)),
                   static_cast<size_t>(CFDataGetLength(d)));
        out.resize(std::min(out.size(), out.find('\0')));
    }
    CFRelease(v);
    return out;
}

// IOKit's accelerators.  An entry's ID is the MTLDevice.registryID of the
// Metal device on it.
std::vector<HostGpu> listGpus(const SystemInfo &system)
{
    std::vector<HostGpu> out;
    if (system.isVirtual) return out;   // a guest's is the hypervisor's
    io_iterator_t it = 0;
    // MACH_PORT_NULL is the default main port, on every macOS.
    if (IOServiceGetMatchingServices(MACH_PORT_NULL, IOServiceMatching("IOAccelerator"), &it) !=
        KERN_SUCCESS)
        return out;
    while (io_object_t entry = IOIteratorNext(it))
    {
        HostGpu g;
        std::uint64_t id = 0;
        if (IORegistryEntryGetRegistryEntryID(entry, &id) == KERN_SUCCESS)
            g.identity.registryId = registryText(id);
        if (IOObjectConformsTo(entry, "AGXAccelerator"))   // Apple silicon's, on no PCI bus
        {
            g.name             = textProperty(entry, CFSTR("model"), false);
            g.facts.vendorId   = pciIdText(0x106b);   // as Metal's and Core ML's devices have it
            g.facts.vendorName = "Apple";
            g.facts.integrated = 1;
            g.facts.memoryKind = "shared";
            g.facts.memoryType = system.memory.type;
            g.facts.computeUnits = numberProperty(entry, CFSTR("gpu-core-count"), false);
            if (g.facts.computeUnits) g.facts.computeUnit = "core";
            out.push_back(std::move(g));
        }
        else
        {
            const std::uint32_t vid = numberProperty(entry, CFSTR("vendor-id"), true);
            Vendor vendor = Vendor::COUNT;
            if (makesGpus(vid, vendor))
            {
                g.name           = textProperty(entry, CFSTR("model"), true);
                g.facts.vendorId = pciIdText(vid);
                g.facts.deviceId = pciIdText(numberProperty(entry, CFSTR("device-id"), true));
                qualifyPciPair(g.facts);
                boardIds(g.facts, numberProperty(entry, CFSTR("subsystem-vendor-id"), true),
                         numberProperty(entry, CFSTR("subsystem-id"), true));
                if (CFTypeRef revision = property(entry, CFSTR("revision-id"), true))
                {
                    CFRelease(revision);
                    g.facts.revisionId =
                        pciRevisionText(numberProperty(entry, CFSTR("revision-id"), true));
                }
                // No Mac has an Intel card, or an AMD or NVIDIA GPU on its CPU.
                g.facts.integrated = vendor == Vendor::Intel ? 1 : 0;
                out.push_back(std::move(g));
            }
        }
        IOObjectRelease(entry);
    }
    IOObjectRelease(it);
    sortByIds(out);
    return out;
}

#elif defined(__linux__) && !defined(__ANDROID__)

const char kPciDevices[] = "/sys/bus/pci/devices/";

// Whether a GPU is in the CPU's package: 1, 0, or -1 where its place on the
// bus does not say.  `slot` holds every function at its address, its own name
// among them.
int integratedAt(const std::string &name, Vendor vendor, const std::vector<std::string> &slot,
                 bool isVirtual)
{
    const std::string path = kPciDevices + name;
    switch (vendor)
    {
    case Vendor::Intel:
        // Intel's integrated GPU is device 2 of the root bus and nothing else
        // is; a card is behind a root port.  A guest's bus is the hypervisor's
        // arrangement.
        if (isVirtual) return -1;
        if (name == "0000:00:02.0") return 1;
        return startsWith(name, "0000:00:") ? -1 : 0;
    case Vendor::Amd:
    {
        // An APU's GPU shares its slot with the processor's own functions (its
        // security processor, its USB controllers), whose vendor is AMD the
        // CPU maker, 1022; before Zen it was on the root bus.  A card's
        // functions are all 1002, and Navi's and later sit behind a switch on
        // the card that is 1002 too.  An older card looks like neither.
        for (const std::string &f : slot)
            if (readHexNumber(kPciDevices + f + "/vendor") == 0x1022) return 1;
        if (isVirtual) return -1;
        if (startsWith(name, "0000:00:")) return 1;
        return readHexNumber(path + "/../vendor") == 0x1002 ? 0 : -1;   // the real parent: `path` is a link
    }
    case Vendor::Nvidia:
        // Always a card beside an x86 CPU.  Its own ARM chips put the GPU on
        // PCI as well, both the kind that shares the package (GB10) and not.
#if defined(__x86_64__) || defined(__i386__)
        return 0;
#else
        return -1;
#endif
    default:
        return -1;
    }
}

// Of the kernel's include/uapi/drm/asahi_drm.h, what a GPU's cores take to
// count: DRM_IOCTL_ASAHI_GET_PARAMS and the start of what it fills.  The
// kernel writes no more than `size`, and adds only at the end.
struct AsahiParams {
    std::uint64_t features;
    std::uint32_t gpuGeneration, gpuVariant, gpuRevision, chipId;
    std::uint32_t dies, clusters, coresPerCluster, maxFrequencyKhz;
    std::uint64_t coreMasks[64];    // a cluster's cores that are there and enabled
};
struct AsahiGetParams {
    std::uint32_t group, pad;
    std::uint64_t pointer, size;
};
static_assert(sizeof(AsahiParams) == 552 && sizeof(AsahiGetParams) == 24,
              "the layout of asahi_drm.h");
const unsigned long kAsahiGetParams = _IOW('d', 0x40, AsahiGetParams);

// The cores of the GPU at a render node, or 0 where its driver does not say
// or this user may not ask.
std::uint32_t asahiCores(const std::string &node)
{
    const int fd = open(node.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return 0;
    AsahiParams    params = {};
    AsahiGetParams get    = {};
    get.pointer = reinterpret_cast<std::uintptr_t>(&params);
    get.size    = sizeof(params);
    std::uint32_t cores = 0;
    if (ioctl(fd, kAsahiGetParams, &get) == 0)
        for (std::uint32_t c = 0; c < std::min<std::uint32_t>(params.clusters, 64); c++)
            for (std::uint64_t m = params.coreMasks[c]; m; m &= m - 1) cores++;
    close(fd);
    return cores;
}

// The GPU of a Mac that runs Linux, on no PCI bus: the render node whose
// device-tree node is an "apple,agx-g13s".  Its facts are those macOS's list
// has, so that the GPU is one under either OS.
void addAppleGpu(const SystemInfo &system, std::vector<HostGpu> &out)
{
    DIR *dir = opendir("/sys/class/drm");
    if (!dir) return;
    std::vector<std::string> nodes;
    while (const dirent *e = readdir(dir))
        if (startsWith(e->d_name, "renderD")) nodes.push_back(e->d_name);
    closedir(dir);
    std::sort(nodes.begin(), nodes.end());
    for (const std::string &node : nodes)
    {
        std::ifstream f("/sys/class/drm/" + node + "/device/of_node/compatible");
        std::string compatible;
        if (!std::getline(f, compatible, '\0') || !startsWith(compatible, "apple,agx-"))
            continue;
        HostGpu g;
        g.name               = system.soc;
        g.facts.vendorId     = pciIdText(0x106b);
        g.facts.vendorName   = "Apple";
        g.facts.integrated   = 1;
        g.facts.computeUnits = asahiCores("/dev/dri/" + node);
        if (g.facts.computeUnits) g.facts.computeUnit = "core";
        out.push_back(std::move(g));
        return;
    }
}

// The power a card may draw, in watts, by its driver's hwmon: amdgpu's cap,
// or the sustained limit of Intel's i915 and xe.  0 where the driver gives
// none.  Both are in microwatts, and anyone may read them.
unsigned hwmonPowerLimit(const std::string &device)
{
    const std::string root = device + "/hwmon/";
    std::vector<std::string> monitors;
    if (DIR *dir = opendir(root.c_str()))
    {
        while (const dirent *e = readdir(dir))
            if (e->d_name[0] != '.') monitors.push_back(e->d_name);
        closedir(dir);
    }
    std::sort(monitors.begin(), monitors.end());
    for (const std::string &m : monitors)
        for (const char *limit : {"/power1_cap", "/power1_max"})
            if (const unsigned long long microwatts =
                    std::strtoull(readLine(root + m + limit).c_str(), nullptr, 10))
                return static_cast<unsigned>((microwatts + 500000) / 1000000);
    return 0;
}

// The PCI bus's display class: VGA, 3D and other display controllers, with a
// monitor on them or not.  Of the GPUs on no PCI bus only a Mac's is listed,
// not an ARM board's.
std::vector<HostGpu> listGpus(const SystemInfo &system)
{
    std::vector<HostGpu> out;
    std::vector<std::string> names;
    if (DIR *dir = opendir(kPciDevices))
    {
        while (const dirent *e = readdir(dir))
            if (e->d_name[0] != '.') names.push_back(e->d_name);
        closedir(dir);
    }
    std::sort(names.begin(), names.end());   // by address
    std::string listedSlot;
    for (const std::string &name : names)
    {
        const std::string   path  = kPciDevices + name;
        const std::uint32_t cls   = readHexNumber(path + "/class") >> 16;
        const std::uint32_t maker = readHexNumber(path + "/vendor");
        // AMD's Instinct MI300s are processing accelerators by class.
        if (cls != 0x03 && !(cls == 0x12 && maker == 0x1002)) continue;
        Vendor vendor = Vendor::COUNT;
        if (!makesGpus(maker, vendor)) continue;
        if (std::ifstream(path + "/physfn/vendor")) continue;   // an SR-IOV slice of one listed
        // A GPU can have a second display function, for a second head.
        const std::string slot = name.substr(0, name.rfind('.'));
        if (slot == listedSlot) continue;
        listedSlot = slot;

        std::vector<std::string> functions;
        for (const std::string &n : names)
            if (startsWith(n, slot + ".")) functions.push_back(n);
        HostGpu g;
        g.identity.pciBus  = pciBusFromText(name);
        g.facts.vendorId   = pciIdText(maker);
        g.facts.deviceId   = pciIdText(readHexNumber(path + "/device"));
        qualifyPciPair(g.facts);
        boardIds(g.facts, readHexNumber(path + "/subsystem_vendor"),
                 readHexNumber(path + "/subsystem_device"));
        if (std::ifstream(path + "/revision"))   // Linux 4.10 on
            g.facts.revisionId = pciRevisionText(readHexNumber(path + "/revision"));
        g.facts.integrated = integratedAt(name, vendor, functions, system.isVirtual);
        if (vendor == Vendor::Amd && g.facts.integrated == 0 && !system.isVirtual)
        {
            std::uint64_t bytes = 0;
            if (std::ifstream(path + "/mem_info_vram_total") >> bytes && bytes)
            {
                g.facts.dedicatedMemoryBytes = bytes;
                g.facts.memoryKind = "dedicated";
            }
        }
        // An integrated GPU's limit is the whole chip's.
        if (g.facts.integrated != 1) g.facts.powerLimitW = hwmonPowerLimit(path);
        out.push_back(std::move(g));
    }
    if (!system.isVirtual) addAppleGpu(system, out);
    return out;
}

#else

// Android and iOS have one GPU, the SoC's, and tell an app nothing of it but
// through the APIs the backends use: what would be listed has no name, id or
// vendor.  Its model is the SoC's in any case (docs/format-v4.md, Model keys).
// And a Windows build whose SDK has no DXCore.
std::vector<HostGpu> listGpus(const SystemInfo &) { return {}; }

#endif

// The power limits of NVIDIA's cards, whose driver gives them through NVML
// alone.  By the bus address, or where the OS's list has none (Windows') by
// the model's id, if every card of that model has one limit.
void addNvidiaPowerLimits(std::vector<HostGpu> &gpus)
{
    const std::string nvidia = pciIdText(0x10de);
    for (HostGpu &g : gpus)
    {
        if (g.facts.vendorId != nvidia || g.facts.integrated == 1 || g.facts.powerLimitW) continue;
        const std::string &bus = g.identity.pciBus;
        const NvmlGpu *found = nullptr;
        bool one = true;
        for (const NvmlGpu &n : nvmlFacts().gpus)
        {
            if (bus.empty() ? n.deviceId != g.facts.deviceId : n.pciBus != bus) continue;
            one   = one && (!found || found->powerLimitW == n.powerLimitW);
            found = &n;
        }
        if (found && one) g.facts.powerLimitW = found->powerLimitW;
    }
}

} // namespace

std::vector<HostGpu> probeHostGpus(const SystemInfo &system)
{
    try
    {
        std::vector<HostGpu> gpus = listGpus(system);
        addNvidiaPowerLimits(gpus);
        return gpus;
    }
    catch (...)
    {
        return {};   // evidence only: a run goes on without it
    }
}

std::vector<HostGpuUse> probeHostGpuUse()
{
#if defined(_WIN32) && defined(XPUPEAK_HAS_DXCORE)
    try
    {
        // Virtual or not decides only whether `integrated` is believed, which
        // nothing here reads.
        return listAdapters(true, true);
    }
    catch (...)
    {
    }
#endif
    return {};
}

int gpuThatTook(const std::vector<HostGpuUse> &before, const std::vector<HostGpuUse> &after,
                std::uint64_t weightBytes)
{
    if (before.size() != after.size() || !weightBytes) return -1;
    std::vector<std::uint64_t> grew(after.size(), 0);
    int took = -1;
    for (size_t i = 0; i < after.size(); i++)
    {
        const std::string &luid = after[i].gpu.identity.luid;
        if (luid.empty() || luid != before[i].gpu.identity.luid) return -1;
        if (after[i].bytes > before[i].bytes) grew[i] = after[i].bytes - before[i].bytes;
        if (took < 0 || grew[i] > grew[static_cast<size_t>(took)]) took = static_cast<int>(i);
    }
    if (took < 0 || grew[static_cast<size_t>(took)] < weightBytes / 2) return -1;
    for (size_t i = 0; i < grew.size(); i++)
        if (static_cast<int>(i) != took && grew[i] >= grew[static_cast<size_t>(took)] / 4) return -1;
    return took;
}

} // namespace xpupeak
