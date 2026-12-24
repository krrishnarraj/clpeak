#include <common/nvml.h>
#include <common/diagnostics.h>
#include <common/dynlib.h>
#include <common/hardware_link.h>   // pciBusText, pciIdText

namespace xpupeak {
namespace {

#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__))

// nvmlPciInfo_t, as nvmlDeviceGetPciInfo_v3 fills it (nvml.h).
struct PciInfo {
    char         busIdLegacy[16];
    unsigned int domain, bus, device;
    unsigned int pciDeviceId;      // the device id above the vendor's
    unsigned int pciSubSystemId;
    char         busId[32];
};

NvmlFacts readNvml()
{
    NvmlFacts facts;
#if defined(_WIN32)
    void *lib = dynOpen({"nvml.dll"});
#else
    void *lib = dynOpen({"libnvidia-ml.so.1"});
#endif
    if (!lib)
    {
        XPUPEAK_VLOG("NVML did not load, so no NVIDIA driver version or power limit\n");
        return facts;
    }
    int (*init)()                              = nullptr;
    int (*shutdown)()                          = nullptr;
    int (*version)(char *, unsigned int)       = nullptr;
    int (*count)(unsigned int *)               = nullptr;
    int (*handle)(unsigned int, void **)       = nullptr;
    int (*pciInfo)(void *, PciInfo *)          = nullptr;
    int (*enforcedLimit)(void *, unsigned int *) = nullptr;
    int (*setLimit)(void *, unsigned int *)    = nullptr;
    dynBind(lib, "nvmlInit_v2", init);
    dynBind(lib, "nvmlShutdown", shutdown);
    dynBind(lib, "nvmlSystemGetDriverVersion", version);
    dynBind(lib, "nvmlDeviceGetCount_v2", count);
    dynBind(lib, "nvmlDeviceGetHandleByIndex_v2", handle);
    dynBind(lib, "nvmlDeviceGetPciInfo_v3", pciInfo);
    dynBind(lib, "nvmlDeviceGetEnforcedPowerLimit", enforcedLimit);
    dynBind(lib, "nvmlDeviceGetPowerManagementLimit", setLimit);
    if (!init || !shutdown) return facts;
    if (const int r = init(); r != 0)   // NVML_SUCCESS is 0
    {
        XPUPEAK_VLOG("NVML: nvmlInit_v2 failed (%d), so no driver version or power limit\n", r);
        return facts;
    }
    char text[96] = {0};      // NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE is 80
    if (const int r = version ? version(text, sizeof(text)) : -1; r == 0)
        facts.driverVersion = text;
    else
        XPUPEAK_VLOG("NVML: nvmlSystemGetDriverVersion failed (%d)\n", r);
    unsigned int n = 0;
    if (count && handle && pciInfo && count(&n) == 0)
        for (unsigned int i = 0; i < n; i++)
        {
            void   *device = nullptr;
            PciInfo pci    = {};
            if (handle(i, &device) != 0 || pciInfo(device, &pci) != 0) continue;
            NvmlGpu g;
            g.pciBus   = pciBusText(pci.domain, pci.bus, pci.device, 0);
            g.deviceId = pciIdText(pci.pciDeviceId >> 16);
            // The least of every limit on the card -- the one set for it, a
            // laptop's shared with the CPU -- and where the driver does not
            // give that, the one set.  In milliwatts.
            unsigned int milliwatts = 0;
            if (!(enforcedLimit && enforcedLimit(device, &milliwatts) == 0 && milliwatts) &&
                !(setLimit && setLimit(device, &milliwatts) == 0))
                milliwatts = 0;
            g.powerLimitW = (milliwatts + 500) / 1000;
            facts.gpus.push_back(std::move(g));
        }
    shutdown();
    return facts;
}

#else

NvmlFacts readNvml() { return {}; }

#endif

} // namespace

const NvmlFacts &nvmlFacts()
{
    static const NvmlFacts facts = readNvml();
    return facts;
}

} // namespace xpupeak
