#ifndef XPUPEAK_NVML_H
#define XPUPEAK_NVML_H

#include <string>
#include <vector>

// ── What only NVIDIA's management library says ─────────────────────────────
//
// NVML comes with the driver and is opened on demand, never linked, so a
// binary runs where it is missing; then there is nothing here.  The CUDA
// backend describes its devices with it, and the list of the machine's GPUs
// (host_gpus.h) takes the power limits, which no API a run uses can give.
// Windows and Linux; nothing elsewhere.

namespace xpupeak {

struct NvmlGpu {
    std::string pciBus;            // as pciBusText() writes it
    std::string deviceId;          // the model's PCI id, as pciIdText() does
    unsigned    powerLimitW = 0;   // what the driver holds it to now; 0 not known
};

struct NvmlFacts {
    std::string          driverVersion;   // in NVIDIA's spelling: "615.71.09"
    std::vector<NvmlGpu> gpus;
};

// Asked once per process.
const NvmlFacts &nvmlFacts();

} // namespace xpupeak

#endif  // XPUPEAK_NVML_H
