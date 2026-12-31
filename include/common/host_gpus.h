#ifndef XPUPEAK_HOST_GPUS_H
#define XPUPEAK_HOST_GPUS_H

#include <cstdint>
#include <string>
#include <vector>

#include <common/device_info.h>      // DeviceIdentity
#include <common/hardware_facts.h>

struct SystemInfo;

// ── The GPUs the OS lists ──────────────────────────────────────────────────
//
// What the OS itself says is in the machine, whichever backends ran and
// whether or not a driver of theirs is installed.  The linker takes each as
// evidence (include/common/hardware_link.h): what a GPU a device reached is,
// whether a vendor has one GPU here or two, and the GPUs nothing reached,
// which are part of the machine all the same.
//
// It asks no compute or graphics API: sysfs, DXCore's and IOKit's own
// records, a millisecond's work.  A Mac's driver under Linux is opened for its
// core count, and a card's is asked for its power limit -- NVIDIA's through
// NVML (include/common/nvml.h), which can wake a laptop's GPU, as every
// backend that lists it does.  Listed
// are the GPUs of the vendors that make them, not every display adapter: a
// server's management controller, a virtual machine's display and a software
// renderer are no GPU here.

namespace xpupeak {

// DXCore packs the PCI subsystem vendor into the low half of SubSysID.
void readPciSubsystem(HardwareFacts &facts, std::uint32_t packed);

struct HostGpu {
    std::string    name;       // only as the OS gives it; Linux has a Mac's alone
    DeviceIdentity identity;   // in the one written form; made into tokens like a device's
    // The PCI ids (an Adreno's ACPI ones on Windows), `integrated` where the
    // OS is sure of it (-1 where not: a wrong answer would make the host
    // package an soc), Apple's core count, and a card's power limit: NVIDIA's,
    // and under Linux AMD's and Intel's.
    HardwareFacts  facts;
};

// The GPUs, in an order that is the machine's and not the run's: by PCI
// address on Linux, by PCI ids elsewhere.  Empty on Android and iOS, in a
// macOS VM, and wherever the OS does not answer.  Never throws.
std::vector<HostGpu> probeHostGpus(const SystemInfo &system);

// ── Which of them this process uses ────────────────────────────────────────
//
// For a runtime that runs on a GPU and does not say which: what the OS counts
// this process as holding on each, read before and after the runtime is given
// weights of a known size to hold.

struct HostGpuUse {
    HostGpu       gpu;
    std::uint64_t bytes = 0;   // this process's, in the GPU's own memory and the system's
};

// Every GPU probeHostGpus() lists with what this process holds on it.  Windows
// only (DXCore, 10.0.18936 on): empty elsewhere, and where one of them does
// not answer, since what is on that one is then not known.  Never throws.
std::vector<HostGpuUse> probeHostGpuUse();

// The one GPU, an index into `after`, whose use grew by the weights: by at
// least half of `weightBytes` (a GPU may hold fp32 in half width), and each of
// the others by under a quarter of what it did.  -1 where none or more than
// one did, or the two readings are not of the same GPUs.
int gpuThatTook(const std::vector<HostGpuUse> &before, const std::vector<HostGpuUse> &after,
                std::uint64_t weightBytes);

} // namespace xpupeak

#endif  // XPUPEAK_HOST_GPUS_H
