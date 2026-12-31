#ifndef XPUPEAK_INVENTORY_H
#define XPUPEAK_INVENTORY_H

#include <cstdint>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>
#include <common/benchmark_enums.h>  // Backend, DeviceType
#include <common/device_info.h>      // DeviceDescription
#include <common/hardware_facts.h>   // HardwareFacts, DeviceEvidence, PackageInfo, ProcessorInfo
#include <common/host_info.h>        // SystemInfo
#include <common/vocabulary.h>       // BackendStatus

// One device of a backend's listing: its description, as the backend's run
// gives the same device to beginDevice() (include/common/device_info.h), and
// what linkInventory() answers for it.  The identity in the description is
// raw and stays in the process: linking makes tokens of it under this
// process's key (xpupeak::listingEvidence), which are never written.
struct InventoryDevice : DeviceDescription
{
  // The processor it is a view of ("gpu0"), and what linked it there
  // ("pci_bus"), once linkInventory() has run.
  std::string processor;
  std::string link;
};

struct BackendInventory
{
  Backend                        id = Backend::COUNT;
  bool                           available = false;
  // Why `available` is false: "onnxruntime library not found", "driver init
  // failed or no devices found".  Printed in place of the device list.
  std::string                    unavailableReason;
  // The same as a word, by the run's own (docs/format-v4.md, What each
  // backend did); COUNT for a backend that gave none.
  xpupeak::BackendStatus         status = xpupeak::BackendStatus::COUNT;
  // What the listing says of an available backend whether or not
  // --verbose: a plugin library someone named that did not register, a
  // runtime switch that waits for the next launch.
  std::vector<std::string>       warnings;
  // Diagnostics from enumeration that are not devices -- a provider the
  // runtime names but nothing here can run, with the reason.  Shown under
  // --verbose only, so a missing NPU reads as absent hardware in the
  // default listing.
  std::vector<std::string>       notes;
  // Every device, flat and in the backend's own numbering, each naming its
  // platform where the backend has platforms (OpenCL).
  std::vector<InventoryDevice>   devices;

  // Not available, and why: the word and the text.
  void unavailable(xpupeak::BackendStatus why, std::string reason)
  {
    available         = false;
    status            = why;
    unavailableReason = std::move(reason);
  }
};

// The hardware a listing's devices are views of: the system, its packages
// and its processors, linked from the listing alone, by the rules a run's
// devices are linked by -- so the ids are the ones a run of the same
// backends, seeing the same devices, gives (docs/format-v4.md, Hardware).
struct InventoryHardware
{
  SystemInfo                 system;
  std::vector<PackageInfo>   packages;
  std::vector<ProcessorInfo> processors;   // a GPU only the OS lists among them, and no evidence

  bool empty() const { return processors.empty(); }
};

// Link a listing: every device's `processor`, and the hardware, from
// probeSystem(), probeHostCpu() and probeHostGpus() as a run's linker has
// them.
InventoryHardware linkInventory(std::vector<BackendInventory> &inv);

// A listed device as the run document holds a device (deviceFromDescription),
// its processor and link with it: what the catalog writes, and what the
// presenters (include/common/device_text.h) read.
struct DeviceResult;
DeviceResult inventoryDeviceResult(const BackendInventory &b, const InventoryDevice &d);

// The `backend:index` token --devices takes for a device of `b`.
std::string inventoryDeviceToken(Backend b, int index);

// JSON serializer used by the GUI catalog (xpupeak_copy_backend_catalog_json):
//   {"backends":[{"name","flag","available",status?,reason?,warnings?,notes?,
//                 "devices":[<device>]}],
//    system?, packages?, processors?}
// Each device is the result document's device without its tests and its
// evidence (writeDeviceJson, DeviceJson::Listing): `backend`, `name`,
// `type`, `device_index`, and `platform` / `platform_index` for a backend
// with platforms, `processor` and `link`, `software`, `facts`,
// `properties`.  `system`, `packages` and `processors` are the result
// document's own (docs/format-v4.md, Hardware), present when `hw` holds a
// linked listing.  Consumed by app/lib/src/model/catalog.dart.
std::string inventoryToJson(const std::vector<BackendInventory> &inv,
                            const InventoryHardware *hw = nullptr);

// The `backends` array of the same document, written into an open array of
// a caller's JsonWriter -- how the run document embeds the inventory under
// --verbose (run_document_writer.cpp), so the two never drift apart.
class JsonWriter;
void writeInventoryBackends(JsonWriter &w, const std::vector<BackendInventory> &inv);

// --list-devices, grouped by processor as the app's cards are, in the
// presenter's words (include/common/device_text.h): the system line; the
// host CPU and each processor of `hw` a device reaches, with its id (what --devices takes for all its devices),
// name, label and facts line, then its devices in run order, one aligned row
// each -- the exact `backend:index` token --devices takes, the device's
// line, its driver; the backends' warnings; the backends with nothing to
// run.  --verbose adds a CPU's CPUID, caches and clusters, a discrete GPU's
// PCI ids, each device's name where it is not its processor's, its extras
// and what linked it, and the backends' notes.  No backend headers, no type
// brackets, no capability words.
void printInventory(const std::vector<BackendInventory> &inv, std::ostream &os,
                    const InventoryHardware *hw = nullptr);

// The --devices items that name processors (CliOptions::deviceProcessors),
// as the devices of this linked listing on each: added to opts.devices, the
// allow-list every backend reads.  False, with `error` saying why, for a
// processor the listing does not have, or one none of whose devices is on a
// backend that runs.
struct CliOptions;
bool resolveProcessorSelectors(const std::vector<BackendInventory> &inv,
                               const InventoryHardware &hw, CliOptions &opts,
                               std::string &error);

#endif // XPUPEAK_INVENTORY_H
