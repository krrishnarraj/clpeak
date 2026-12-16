#ifndef XPUPEAK_HOST_GPUS_H
#define XPUPEAK_HOST_GPUS_H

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
// It asks no compute or graphics API and opens no device: sysfs, DXCore's
// and IOKit's own records, a millisecond's work that wakes no GPU.  Listed
// are the GPUs of the vendors that make them, not every display adapter: a
// server's management controller, a virtual machine's display and a software
// renderer are no GPU here.

namespace xpupeak {

struct HostGpu {
    std::string    name;       // only as the OS gives it; Linux has none
    DeviceIdentity identity;   // in the one written form; made into tokens like a device's
    // The PCI ids (an Adreno's ACPI ones on Windows), `integrated` where the
    // OS is sure of it (-1 where not: a wrong answer would make the host
    // package an soc), and Apple's core count.
    HardwareFacts  facts;
};

// The GPUs, in an order that is the machine's and not the run's: by PCI
// address on Linux, by PCI ids elsewhere.  Empty on Android and iOS, in a
// macOS VM, and wherever the OS does not answer.  Never throws.
std::vector<HostGpu> probeHostGpus(const SystemInfo &system);

} // namespace xpupeak

#endif  // XPUPEAK_HOST_GPUS_H
