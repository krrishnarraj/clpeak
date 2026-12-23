#ifndef XPUPEAK_DEVICE_TEXT_H
#define XPUPEAK_DEVICE_TEXT_H

#include <cstdint>
#include <string>
#include <vector>

#include <common/hardware_facts.h>   // ProcessorInfo, PackageInfo
#include <common/run_document.h>     // DeviceResult

// ── Showing a processor and a device ───────────────────────────────────────
//
// The words every view uses for the hardware and the devices on it, by the
// rules of docs/format-v4.md § Showing a device: a processor's label and
// facts line, a device's line in a list, and the rows of a device in focus.
// Written twice, here for the CLI and in app/lib/src/model/device_text.dart
// for the app, with the same words, order and units: a rule changed in one
// is changed in the other in the same commit, and the two dumps over saved
// runs stay equal.
//
// Typed fields only (`facts`, `software`, `platform`, `processor`, `link`),
// never a path or an identifier; a device's `properties` are its backend's
// extras, shown folded.  A listing's device is read as the result's
// (inventoryDeviceResult(), include/common/inventory.h).

namespace xpupeak {

// "CPU · 10 cores", "GPU · 30 SMs", "NPU · 16 cores": the kind and how many
// units the processor has; the kind alone where the facts give no count.
std::string processorLabel(const ProcessorInfo &p);

// What the processor is beyond its label and name, in one line: for a CPU
// its clusters ("8P + 2E"), threads, sockets, clock, ISA, engines and the
// system's memory; for a GPU integrated or discrete, arch, clock and a
// discrete GPU's memory; for the others arch and clock; then the package it
// is in, where that names more ("in Apple M1 Pro").  Never the units count:
// the label holds it.  `systemMemoryBytes` is `system.memory_bytes`, the
// CPU's memory; 0 where unknown.
std::string processorLine(const ProcessorInfo &p, const PackageInfo *package = nullptr,
                          std::uint64_t systemMemoryBytes = 0);

// A device's software path in one line, as a list shows it after its token
// or its backend's name: API · Platform · Implementation · Provider ·
// Accelerator -- "Vulkan 1.4.359 · KosmicKrisp on Metal", "OpenCL 3.0 ·
// Portable Computing Language", "ONNX Runtime 1.31.0 · CoreML provider",
// "ONNX Runtime 1.30.1 · QNN provider 2.8.0" (a plugin's own version).
// Never the name, the hardware, the driver (but a plugin provider's
// version) or the extras.  Empty where the
// backend has nothing to say beyond itself (the CPU backend).  `withIndex`
// adds "#<device_index>", for a device that reads like another
// (deviceLines()).
std::string deviceLine(const DeviceResult &d, bool withIndex = false);

// Whether a device's line already holds its driver: an ONNX Runtime plugin
// provider's own version, which reads after the provider ("QNN provider
// 2.8.0"), so no list or row repeats it as a driver.
bool driverInLine(const DeviceResult &d);

// Each device's line in a list of devices, "#<device_index>" added to those
// of one backend on one processor whose lines read alike (MoltenVK's twin of
// one GPU).
std::vector<std::string> deviceLines(const std::vector<const DeviceResult *> &devices);

// What each device of a list is called: its name, followed by its line where
// another there has the same name -- two providers on one GPU, or on the host
// CPU, "CPU · ONNX Runtime 1.31.0 · OpenVINO provider" -- and by its index
// where the lines read alike too.  For a list of one backend's devices.
std::vector<std::string> deviceTitles(const std::vector<const DeviceResult *> &devices);

// One row of a device in focus: the app's device card, the CLI's run header.
struct DeviceRow {
    std::string label;        // "Hardware", "API", "Driver"; a property's key
    std::string value;
    // Folded: the backend's extras (under deviceExtrasTitle()) and
    // "Linked by" -- the app's folded section, the CLI's --verbose rows.
    bool        extra = false;
};

// The rows of one device, each only when known, in order: Hardware,
// Processor, Name, API, Platform, Implementation, Provider, Accelerator,
// Driver (where the line does not hold it), then the extras -- each property, and "Linked by".  Hardware is
// the processor's units count and facts line where `processor` is given,
// else the device's own facts (the CLI's run header, before anything is
// linked).  Name is the device's name where it is not the title above the
// rows -- the processor's name, or with no processor the device's own -- and
// says more than its kind ("CPU").
std::vector<DeviceRow> deviceRows(const DeviceResult &d, const ProcessorInfo *processor = nullptr,
                                  const PackageInfo *package = nullptr,
                                  std::uint64_t systemMemoryBytes = 0);

// A clock in GHz to one decimal, rounded half up in whole tenths so that both
// presenters round alike: 2450 MHz is "2.5 GHz".  A memory in GB (of 2^30
// bytes) the same way, and in whole MB below one.
std::string clockText(unsigned mhz);
std::string memoryText(std::uint64_t bytes);

// A backend's name as a person reads it: "Core ML", "ONNX Runtime";
// the document's own name for the rest.
std::string backendTitle(const std::string &backend);

// The heading of a device's folded extras: "More from WebGPU".
std::string deviceExtrasTitle(const std::string &backend);

} // namespace xpupeak

#endif  // XPUPEAK_DEVICE_TEXT_H
