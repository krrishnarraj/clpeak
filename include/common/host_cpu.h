#ifndef XPUPEAK_HOST_CPU_H
#define XPUPEAK_HOST_CPU_H

#include <cstdint>
#include <string>
#include <vector>
#include <utility>

#include <common/hardware_facts.h>

// ── The host CPU ───────────────────────────────────────────────────────────
//
// What the OS, CPUID and MIDR say of the CPU this process runs on: its name,
// its facts, and the topology both are drawn from.  The one probe of it.  The
// linker describes the run's host CPU processor with it, in every run and
// listing and whichever backends the run had
// (include/common/hardware_link.h), and the CPU backend describes its device
// and orders its pool with it (src/cpu/cpu_device.cpp), so the two cannot
// disagree.  It measures nothing: it reads sysctls, sysfs, the registry and
// CPUID, a few milliseconds' work on a big machine.

namespace xpupeak {

// One (package, core) per logical CPU. Negative IDs are unknown.
void readSocketTopology(CpuFacts &facts, const std::vector<std::pair<int, long long>> &ids);
std::string appleChipOfGpu(const std::string &gpu);

struct HostCpu {
    std::string name;             // never empty: hostCpuBrand(), else the cores MIDR names
    std::string vendor;           // the vendor's own string: "GenuineIntel", "Arm", "Apple"
    unsigned    logicalCores  = 0;
    unsigned    physicalCores = 0;

    // The processor's facts as the file keeps them (docs/format-v4.md,
    // Hardware): its clusters -- one per kind of core -- with their caches
    // and clocks, the caches the whole processor shares, CPUID or MIDR,
    // features and matrix engines, for every CPU the OS has online whatever
    // this process may run on.
    CpuFacts facts;

    // The topology, where the OS gives one per CPU (Linux, Android, and
    // Windows with one processor group): each online CPU, by number, and each
    // L1d, L2 and L3 instance the OS lists.
    struct Cpu {
        int           id     = -1;    // the OS's number for it
        std::uint64_t rank   = 0;     // the OS's ranking: higher is faster
        int           maxMHz = 0;     // 0 where the OS does not say
        std::string   part;           // its kind of core, where known: "Cortex-X4", "P-core"
        int           cluster = -1;   // its place in facts.clusters, -1 where they have none
        // The instance it reads at L1d / L2 / L3 ([1] to [3]): an index into
        // `caches`, -1 where the OS lists none.
        int           cache[4] = {-1, -1, -1, -1};
    };
    struct Cache {
        int              level = 0;   // 1 = L1d, 2, 3
        std::uint64_t    bytes = 0;   // 0: listed without a size
        std::vector<int> cpus;        // the CPUs that read it; empty without a topology
    };
    std::vector<Cpu>   cpus;
    std::vector<Cache> caches;

    // What the facts were drawn from -- one line per CPU (Linux, Windows) or
    // per performance level (Apple) -- and the clusters drawn: logged under
    // --verbose, so a file's facts can be checked against what the OS said.
    std::vector<std::string> topologyLines;
};

HostCpu probeHostCpu();

// The OS's own string for the CPU ("Apple M1 Pro", "AMD Ryzen Threadripper
// PRO 3955WX 16-Cores"), the chip Metal names where iOS has none ("Apple A17
// Pro") and the device tree a Mac's under Linux; empty where nothing says, as
// on most ARM Linux.
std::string hostCpuBrand(std::string *source = nullptr);

} // namespace xpupeak

#endif  // XPUPEAK_HOST_CPU_H
