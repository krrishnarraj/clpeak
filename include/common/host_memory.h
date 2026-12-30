#ifndef XPUPEAK_HOST_MEMORY_H
#define XPUPEAK_HOST_MEMORY_H

#include <string>
#include <vector>

#include <common/host_info.h>   // MemoryInfo

// ── The system's memory ────────────────────────────────────────────────────
//
// What kind of DRAM the machine has and how it is attached
// (docs/format-v4.md, System): `system.memory`.  A CPU's, an integrated
// GPU's and an NPU's bandwidth is this memory's, so one chip reads twice as
// fast in one machine as in another.
//
// From the firmware's list of memory devices (SMBIOS type 17): the table on
// Windows, and on Linux as root; for any other Linux user, what systemd's
// udev read of the same table at boot.  A Mac names the kind alone.  Android
// and iOS tell an app nothing.

namespace xpupeak {

MemoryInfo probeMemory();

// One memory device as the firmware lists it.  A slot with nothing in it is
// left out, and so is a device that holds no RAM.
struct MemoryModule {
    std::uint64_t bytes = 0;     // of RAM, 0 unknown
    std::string source;
    std::string type;            // MemoryType, "" for a kind that is none
    unsigned    speedMts  = 0;   // configured, 0 unknown
    unsigned    widthBits = 0;   // data, without ECC's
    std::string locator, bank;   // the slot's names: "DIMM_A2", "P0 CHANNEL A"
};

// The system arrays in an SMBIOS table, including slot completeness checks.
std::vector<MemoryModule> memoryInTable(const unsigned char *data, std::size_t size);

// Mixed types can still give an installed total, independent of their layout.
MemoryInfo memoryOf(const std::vector<MemoryModule> &modules);

// udev's record of the firmware's table (its database's `+dmi:id`), read by
// the same rules.
std::vector<MemoryModule> memoryInUdev(const std::string &record);

} // namespace xpupeak

#endif  // XPUPEAK_HOST_MEMORY_H
