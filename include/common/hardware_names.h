#ifndef XPUPEAK_HARDWARE_NAMES_H
#define XPUPEAK_HARDWARE_NAMES_H

#include <string>

#include <common/benchmark_enums.h>   // DeviceType
#include <common/device_info.h>       // SoftwareInfo
#include <common/vocabulary.h>        // Vendor

// ── What hardware is called ────────────────────────────────────────────────
//
// A device's name says what the hardware is and never how it was reached
// (docs/format-v4.md, Device): the runtime, its provider and its accelerator
// are `software`.  It is what the device's API calls it; where the API names
// nothing -- most ML runtimes say only which accelerator they picked -- an
// NPU's is its vendor's name for the unit, from the one table here, so an NPU
// is called the same through ONNX Runtime, LiteRT and Core ML, and any other
// device's is the plain word for its kind.

namespace xpupeak {

// One vendor's NPU: the vendor's own spelling, for `facts.vendor_name` where
// the API gives none, and what its unit is called.
struct NpuUnit {
    Vendor      vendor;
    const char *maker;   // "Qualcomm"
    const char *name;    // "Qualcomm Hexagon NPU"
};

// nullptr for a vendor with no NPU in the table.
const NpuUnit *npuUnitOf(Vendor vendor);

// "GPU", "CPU", "NPU"; "Accelerator" for anything else.
const char *kindName(DeviceType type);

// How much a device's name says of its hardware, from the name alone: which of
// several names a processor goes by (hardware_link.h, measures.h), and whether
// a model key may be made of one (model_key.h).
enum class NameWorth {
    Kind,   // empty, or the plain word for its kind: names nothing
    Unit,   // an NPU's from the table above: its vendor's unit, not which one
    Api,    // what an API calls the hardware
};
NameWorth nameWorth(const std::string &name);

// The hardware's name in a device's.  Mesa's Vulkan drivers append the chip
// they drive the part as -- "Intel(R) UHD Graphics 630 (CFL GT2)", "AMD
// Radeon RX 7900 XTX (RADV NAVI31)", "NVIDIA GeForce RTX 4090 (NVK AD102)" --
// which no other driver of the part does, so that is dropped; the driver is
// known by the device's `software`, not by the look of the name.  Any other
// device's name is returned as it is, and the device keeps its own.
std::string hardwareName(const std::string &name, const SoftwareInfo &software);

} // namespace xpupeak

#endif  // XPUPEAK_HARDWARE_NAMES_H
