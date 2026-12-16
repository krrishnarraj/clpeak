#ifdef ENABLE_CPU

// _GNU_SOURCE before the first libc header, for glibc's cpu_set_t (see
// thread_pool.cpp).
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "cpu_peak.h"
#include "cpu_kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include <common/cpu_features.h>
#include <common/host_cpu.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// What the CPU is -- its name, its facts, its topology -- is the host's
// (probeHostCpu(), include/common/host_cpu.h).  Here is what the rows need
// beyond it: which of its CPUs this process may run on, fastest first, and
// the cache sizes a working set is cut to.

#if defined(__APPLE__)
static uint64_t sysctlU64(const char *name)
{
  uint64_t v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname(name, &v, &len, nullptr, 0) != 0)
    return 0;
  return v;
}
#endif

#if defined(__linux__) || defined(_WIN32)
// Order the usable CPUs fastest first into info.cores, keep every cache
// instance the OS listed on info.cacheInstances with the cores pointing at
// theirs, and derive the per-core and ST sizes from them.  `usable` is what
// this process may run on; the instance lists cover every CPU.  The OS ranks
// the cores and XpuPeak only orders them: ties keep the lowest id, so a
// homogeneous machine still runs its single-thread rows on cpu0.
static void applyTopology(cpu_device_info_t &info, const xpupeak::HostCpu &host,
                          const std::vector<int> &usable)
{
  info.cacheInstances.clear();
  for (const xpupeak::HostCpu::Cache &h : host.caches)
  {
    cpu_cache_instance_t c;
    c.level = h.level;
    c.bytes = h.bytes;
    c.cpus  = h.cpus;
    info.cacheInstances.push_back(std::move(c));
  }

  info.cores.clear();
  for (const xpupeak::HostCpu::Cpu &h : host.cpus)
  {
    if (std::find(usable.begin(), usable.end(), h.id) == usable.end()) continue;
    cpu_core_t c;
    c.id     = h.id;
    c.rank   = h.rank;
    c.maxMHz = h.maxMHz;
    std::copy(std::begin(h.cache), std::end(h.cache), std::begin(c.cacheInstance));
    info.cores.push_back(c);
  }
  std::stable_sort(info.cores.begin(), info.cores.end(),
                   [](const cpu_core_t &a, const cpu_core_t &b) {
                     return a.rank != b.rank ? a.rank > b.rank : a.id < b.id;
                   });
  if (info.cores.empty())
    return;
  if (info.cores.front().maxMHz > 0)
    info.clockMHz = info.cores.front().maxMHz;
  refreshCacheSizes(info);
}

// Name the ST core for the header when the cores are not all alike: its kind
// where the host names it, then its CPU number ("Cortex-X4, cpu7").
static void nameStCore(cpu_device_info_t &info, const xpupeak::HostCpu &host)
{
  if (info.cores.size() < 2 || info.cores.front().rank == info.cores.back().rank)
    return;
  const int id = info.cores.front().id;
  std::string part;
  for (const xpupeak::HostCpu::Cpu &c : host.cpus)
    if (c.id == id)
      part = c.part;
  info.stCore = (part.empty() ? std::string() : part + ", ") + "cpu" + std::to_string(id);
}
#endif // linux || windows

// ---------------------------------------------------------------------------
// ISA capability + name, from the RUNTIME feature probe (common/cpu_features.h), so
// these reflect the host the binary is actually running on — not the build host.
// ---------------------------------------------------------------------------
static void detectIsa(cpu_device_info_t &info)
{
  const xpupeak::CpuFeatures &f = xpupeak::cpuFeatures();
  info.hasAVX2    = f.avx2;
  info.hasFMA     = f.fma;
  info.hasAVX512  = f.avx512f;
  info.hasNEON    = f.neon;
  info.hasFP16    = f.fp16 || f.avx512fp16;
  info.hasFP16FML = f.fp16fml;
  info.hasBF16    = f.bf16 || f.avx512bf16 || f.svebf16 || f.avx10_2_512;
  info.hasInt8DP  = f.dotprod || f.avx512vnni || f.avxvnni || f.avxvnniint8 || f.sve;
  info.hasAVXVNNI = f.avxvnni || f.avxvnniint8;
  info.hasAMX     = f.amx_int8 || f.amx_bf16 || f.amx_fp16 || f.amx_fp8;
  info.hasSVE     = f.sve;
  info.hasSVE2    = f.sve2;
  info.sveVLBytes = xpupeak_cpu::sveVLBytes();
  info.hasSME     = f.sme;
  info.hasSME2    = f.sme2;
  info.smeSVLBytes = xpupeak_cpu::smeSVLBytes();
  info.emulatedX86OnArm = f.emulatedX86OnArm;
  info.isaName    = xpupeak_cpu::isaName();
  // Report the active SVE vector length alongside the ISA name, e.g.
  // "SVE2 (VL=256b)" -- it's the defining knob for SVE peak throughput.
  if (info.sveVLBytes > 0)
    info.isaName += " (VL=" + std::to_string(info.sveVLBytes * 8) + "b)";
  // SME rides alongside the vector ISA (it's a separate streaming engine, not
  // the "widest" vector ISA), with its streaming VL: "NEON + SME2 (SVL=512b)".
  if (info.smeSVLBytes > 0)
    info.isaName += std::string(" + ") + (info.hasSME2 ? "SME2" : "SME") +
                    " (SVL=" + std::to_string(info.smeSVLBytes * 8) + "b)";
}

// ---------------------------------------------------------------------------
// The per-core and ST cache fields and the instance lists, from
// info.cacheInstances -- the OS's sizes, and what probeCacheSizes() measured
// where it gave none.  A platform that lists no instances (macOS, Windows)
// sets those fields itself.
static void deriveCacheFields(cpu_device_info_t &info)
{
  if (info.cacheInstances.empty())
    return;
  std::vector<uint64_t> *lists[4] = {nullptr, &info.l1dSizes, &info.l2Sizes, &info.l3Sizes};
  bool *measured[4] = {nullptr, &info.l1dMeasured, &info.l2Measured, &info.l3Measured};
  for (int lvl = 1; lvl <= 3; lvl++)
  {
    lists[lvl]->clear();
    *measured[lvl] = false;
  }
  for (const cpu_cache_instance_t &c : info.cacheInstances)
  {
    if (!c.bytes || c.level < 1 || c.level > 3)
      continue;
    lists[c.level]->push_back(c.bytes);
    *measured[c.level] = *measured[c.level] || c.measured;
  }
  for (cpu_core_t &core : info.cores)
  {
    uint64_t *bytes[4] = {nullptr, &core.l1dBytes, &core.l2Bytes, &core.l3Bytes};
    int *sharers[4]    = {nullptr, &core.l1dSharers, &core.l2Sharers, &core.l3Sharers};
    for (int lvl = 1; lvl <= 3; lvl++)
    {
      const int i = core.cacheInstance[lvl];
      if (i < 0)
        continue;
      const cpu_cache_instance_t &c = info.cacheInstances[(size_t)i];
      *bytes[lvl] = c.bytes;
      // The pool's workers that read it: an SMT sibling counts.
      int n = 0;
      for (int id : c.cpus)
        for (const cpu_core_t &u : info.cores)
          if (u.id == id)
          {
            n++;
            break;
          }
      *sharers[lvl] = std::max(n, 1);
    }
  }
  if (info.cores.empty())
    return;
  // The ST core's -- or a size the platform found some other way (sysconf),
  // until an instance has one.
  const cpu_core_t &fast = info.cores.front();
  if (fast.l1dBytes) info.l1dCacheBytes = fast.l1dBytes;
  if (fast.l2Bytes)  info.l2CacheBytes  = fast.l2Bytes;
  if (fast.l3Bytes)  info.l3CacheBytes  = fast.l3Bytes;
  info.l1dUnsized = fast.cacheInstance[1] >= 0 && !info.l1dCacheBytes;
  info.l2Unsized  = fast.cacheInstance[2] >= 0 && !info.l2CacheBytes;
  info.l3Unsized  = fast.cacheInstance[3] >= 0 && !info.l3CacheBytes;
}

// Totals are the sum of every instance the OS listed.  Where it listed
// none, a platform branch may have left a total of its own (Windows with
// several processor groups), and the floors below cover the rest.
static void cacheTotals(cpu_device_info_t &info)
{
  auto sum = [](const std::vector<uint64_t> &v) {
    uint64_t t = 0;
    for (uint64_t x : v) t += x;
    return t;
  };
  if (!info.l1dSizes.empty()) info.l1dTotalBytes = sum(info.l1dSizes);
  if (!info.l2Sizes.empty())  info.l2TotalBytes  = sum(info.l2Sizes);
  if (!info.l3Sizes.empty())  info.l3TotalBytes  = sum(info.l3Sizes);
  // If totals couldn't be determined, fall back to the per-core size (no breakdown shown).
  if (info.l1dTotalBytes < info.l1dCacheBytes)
    info.l1dTotalBytes = info.l1dCacheBytes;
  if (info.l2TotalBytes < info.l2CacheBytes)
    info.l2TotalBytes = info.l2CacheBytes;
  if (info.l3TotalBytes < info.l3CacheBytes)
    info.l3TotalBytes = info.l3CacheBytes;
}

void refreshCacheSizes(cpu_device_info_t &info)
{
  deriveCacheFields(info);
  cacheTotals(info);
}

// ---------------------------------------------------------------------------
void detectCpuInfo(cpu_device_info_t &info)
{
  xpupeak::HostCpu host = xpupeak::probeHostCpu();
  info.name          = host.name;
  info.vendor        = host.vendor;
  info.logicalCores  = (int)host.logicalCores;
  info.physicalCores = (int)host.physicalCores;
  info.facts         = std::move(host.facts);
  info.topologyLines = std::move(host.topologyLines);

  detectIsa(info);

#if defined(__APPLE__)
  info.perfCores = (int)sysctlU64("hw.perflevel0.physicalcpu");
  info.effCores = (int)sysctlU64("hw.perflevel1.physicalcpu");
  // The single-thread rows run on a P-core -- macOS has no affinity to pin
  // with, but its scheduler gives a lone busy thread one (the fp32 ST row
  // reads a P-core's rate run after run) -- so the per-instance sizes are
  // perf level 0's.
  info.l1dCacheBytes = sysctlU64("hw.perflevel0.l1dcachesize");
  info.l2CacheBytes = sysctlU64("hw.perflevel0.l2cachesize");
  if (!info.l1dCacheBytes)
    info.l1dCacheBytes = sysctlU64("hw.l1dcachesize");
  if (!info.l2CacheBytes)
    info.l2CacheBytes = sysctlU64("hw.l2cachesize");
  // Every instance, per perf level: an L1d per core and an L2 per cluster.
  // The L2 has to be counted over the clusters inside each level as well:
  // hw.perflevel0.l2cachesize is ONE cluster, so an M1 Pro (2 P-clusters of
  // 12 MB + 1 E-cluster of 4 MB = 28 MB) reports 12 from that sysctl alone.
  // The aggregate is what sizes the STREAM arrays in bandwidth.cpp, and
  // understating it by 2.3x is how a "DRAM" row ends up partly cached.  The
  // L1d differs by level too: an M1 Pro's E-cores have half a P-core's.
  {
    const uint64_t nLevels = sysctlU64("hw.nperflevels");
    for (uint64_t lvl = 0; lvl < nLevels; lvl++)
    {
      auto field = [lvl](const char *name) {
        char key[64];
        std::snprintf(key, sizeof(key), "hw.perflevel%llu.%s", (unsigned long long)lvl, name);
        return sysctlU64(key);
      };
      const uint64_t cores = field("physicalcpu"), l1d = field("l1dcachesize");
      const uint64_t l2 = field("l2cachesize"), per = field("cpusperl2");
      if (l1d)
        info.l1dSizes.insert(info.l1dSizes.end(), (size_t)cores, l1d);
      if (l2 && cores && per)
        info.l2Sizes.insert(info.l2Sizes.end(), (size_t)((cores + per - 1) / per), l2);
    }
  }
  // Intel Macs have no perf levels: an L1d per core, and the one L2 reported.
  if (info.l1dSizes.empty() && info.l1dCacheBytes && info.physicalCores > 0)
    info.l1dSizes.assign((size_t)info.physicalCores, info.l1dCacheBytes);
  if (info.l2Sizes.empty() && info.l2CacheBytes)
    info.l2Sizes.push_back(info.l2CacheBytes);
  info.l3CacheBytes = sysctlU64("hw.l3cachesize");
  if (info.l3CacheBytes)
    info.l3Sizes.push_back(info.l3CacheBytes);
  info.totalMemBytes = sysctlU64("hw.memsize");
  uint64_t hz = sysctlU64("hw.cpufrequency_max");
  info.clockMHz = (int)(hz / 1000000ull);

#elif defined(__linux__)
  // What this process may run on -- an Android app's cpuset, taskset, a
  // container -- since a worker pinned anywhere else is refused.
  std::vector<int> usable;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0)
    for (const xpupeak::HostCpu::Cpu &c : host.cpus)
      if (c.id < CPU_SETSIZE && CPU_ISSET(c.id, &set))
        usable.push_back(c.id);
  if (usable.empty())
    for (const xpupeak::HostCpu::Cpu &c : host.cpus)
      usable.push_back(c.id);

  // Rank the cores and order the pool fastest first; the per-instance sizes
  // and the clock are then the ST core's.
  applyTopology(info, host, usable);
  nameStCore(info, host);
#if defined(_SC_LEVEL1_DCACHE_SIZE)
  if (!info.l1dCacheBytes && sysconf(_SC_LEVEL1_DCACHE_SIZE) > 0)
    info.l1dCacheBytes = (uint64_t)sysconf(_SC_LEVEL1_DCACHE_SIZE);
  if (!info.l2CacheBytes && sysconf(_SC_LEVEL2_CACHE_SIZE) > 0)
    info.l2CacheBytes = (uint64_t)sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (!info.l3CacheBytes && sysconf(_SC_LEVEL3_CACHE_SIZE) > 0)
    info.l3CacheBytes = (uint64_t)sysconf(_SC_LEVEL3_CACHE_SIZE);
#endif
  {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0)
      info.totalMemBytes = (uint64_t)pages * (uint64_t)psz;
  }

#elif defined(_WIN32)
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms))
    info.totalMemBytes = ms.ullTotalPhys;
  // One instance of each level and their sums, for a machine with no
  // topology to say which the ST core reads (several processor groups).
  for (const xpupeak::HostCpu::Cache &c : host.caches)
  {
    uint64_t *one[4]   = {nullptr, &info.l1dCacheBytes, &info.l2CacheBytes, &info.l3CacheBytes};
    uint64_t *total[4] = {nullptr, &info.l1dTotalBytes, &info.l2TotalBytes, &info.l3TotalBytes};
    *one[c.level] = c.bytes;
    *total[c.level] += c.bytes;
  }
  // Rank the processors, order the pool fastest first, and point the
  // per-instance sizes at the ST core's caches rather than whichever
  // instance came last.
  DWORD_PTR procMask = 0, sysMask = 0;
  if (!host.cpus.empty() && GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask) &&
      procMask)
  {
    std::vector<int> usable;
    for (const xpupeak::HostCpu::Cpu &c : host.cpus)
      if (procMask & ((DWORD_PTR)1 << c.id))
        usable.push_back(c.id);
    applyTopology(info, host, usable);
    nameStCore(info, host);
  }
#endif

  // No fallback sizes.  A 32 KB / 512 KB guess once stood in for an L1d / L2
  // the OS gave no size for -- an Android kernel whose device tree has none
  // lists its caches without one -- and the cache rows then measured a working
  // set sized for a cache that was not the phone's.  The same went for an
  // invented 8 MB L3: plenty of CPUs genuinely have none (every Apple Silicon
  // part, Snapdragon X, most phone SoCs), and the made-up one printed an "L3"
  // that does not exist, reported an L3 *faster* than the L2 next to it, and
  // undersized the STREAM arrays.  A size stays 0 when unknown -- with
  // l1dUnsized / l2Unsized / l3Unsized when the level is listed without one --
  // until probeCacheSizes() measures it, and the rows that would need one it
  // could not measure skip (cacheSizeGap).
  cacheTotals(info);
}

const char *cacheSizeGap(const cpu_device_info_t &info, int level)
{
  // The level's own size first, so a CPU with no L3 says so whatever else the
  // OS withheld; then the levels beneath.  A size the OS withheld that the
  // latency sweep could not find either says so.
  const bool p = info.cacheProbed;
  // A listing with nothing past the L1d is one the OS cut short -- no core
  // has an L1 alone -- not a CPU without an L2 or an L3: an Android kernel
  // whose device tree has no cache nodes lists the L1 its CPU reports.
  bool pastL1 = info.cacheInstances.empty();
  for (const cpu_cache_instance_t &c : info.cacheInstances)
    pastL1 = pastL1 || c.level >= 2;
  if (level >= 3 && !info.l3CacheBytes)
    return !info.l3Unsized ? (pastL1 ? "no L3 on this CPU" : "the OS lists no cache past the L1d")
           : p ? "the OS lists an L3 but gives no size for it, and measuring found no step for it"
               : "the OS lists an L3 but gives no size for it";
  if (level >= 2 && !info.l2CacheBytes && (level == 2 || info.l2Unsized))
    return !info.l2Unsized ? (pastL1 ? "the OS lists no L2" : "the OS lists no cache past the L1d")
           : p ? "the OS lists an L2 but gives no size for it, and measuring found no step for it"
               : "the OS lists an L2 but gives no size for it";
  // Every CPU has an L1d, so one with no size is unknown, listed or not.
  if (!info.l1dCacheBytes)
    return !info.l1dUnsized ? "the OS gives no L1d size"
           : p ? "the OS lists an L1d but gives no size for it, and measuring found no step for it"
               : "the OS lists an L1d but gives no size for it";
  return nullptr;
}

#endif // ENABLE_CPU
