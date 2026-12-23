#include <common/host_cpu.h>
#include <common/cpu_features.h>
#include <common/host_info.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/machine.h>   // CPUFAMILY_ARM_*
#include <sys/sysctl.h>
#include <sys/types.h>
namespace xpupeak {
namespace apple {
std::string gpuName();   // host_info_apple.mm: "Apple A17 Pro GPU" on iOS, "" on macOS
} // namespace apple
} // namespace xpupeak
#elif defined(__linux__)
#include <climits>
#include <dirent.h>
#include <sys/stat.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define XPUPEAK_CPU_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace xpupeak {

// ---------------------------------------------------------------------------
// Small platform helpers
// ---------------------------------------------------------------------------

#if defined(__APPLE__)
static uint64_t sysctlU64(const char *name)
{
  uint64_t v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname(name, &v, &len, nullptr, 0) != 0)
    return 0;
  return v;
}
static std::string sysctlStr(const char *name)
{
  size_t len = 0;
  if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0)
    return {};
  std::string s(len, '\0');
  if (sysctlbyname(name, &s[0], &len, nullptr, 0) != 0)
    return {};
  if (!s.empty() && s.back() == '\0')
    s.pop_back();
  return s;
}
#endif

#if defined(__linux__)
// Read an entire small sysfs/procfs file into a string.
static std::string readFile(const char *path)
{
  FILE *f = std::fopen(path, "rb");
  if (!f)
    return {};
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0)
    out.append(buf, n);
  std::fclose(f);
  return out;
}
// Parse a sysfs cache size string like "32K" / "1024K" / "36608K" -> bytes.
static uint64_t parseCacheSize(const std::string &s)
{
  if (s.empty())
    return 0;
  uint64_t val = std::strtoull(s.c_str(), nullptr, 10);
  if (s.find('K') != std::string::npos || s.find('k') != std::string::npos)
    return val * 1024ull;
  if (s.find('M') != std::string::npos || s.find('m') != std::string::npos)
    return val * 1024ull * 1024ull;
  return val;
}
// The CPU ids in a sysfs cpu-list string like "0-7" or "0-3,16-19".
static std::vector<int> parseCpuList(const std::string &s)
{
  std::vector<int> ids;
  size_t i = 0;
  while (i < s.size())
  {
    while (i < s.size() && !std::isdigit((unsigned char)s[i])) i++;
    if (i >= s.size()) break;
    long a = std::strtol(s.c_str() + i, nullptr, 10);
    while (i < s.size() && std::isdigit((unsigned char)s[i])) i++;
    long b = a;
    if (i < s.size() && s[i] == '-')
    {
      i++;
      b = std::strtol(s.c_str() + i, nullptr, 10);
      while (i < s.size() && std::isdigit((unsigned char)s[i])) i++;
    }
    for (long c = a; c <= b && c < 65536; c++)
      ids.push_back((int)c);
  }
  return ids;
}

static std::string firstLineValue(const std::string &cpuinfo, const char *key)
{
  size_t pos = cpuinfo.find(key);
  if (pos == std::string::npos)
    return {};
  size_t colon = cpuinfo.find(':', pos);
  if (colon == std::string::npos)
    return {};
  size_t eol = cpuinfo.find('\n', colon);
  std::string v = cpuinfo.substr(colon + 1, eol - colon - 1);
  size_t a = v.find_first_not_of(" \t");
  size_t b = v.find_last_not_of(" \t\r");
  if (a == std::string::npos)
    return {};
  return v.substr(a, b - a + 1);
}
#endif

[[maybe_unused]] static std::string trimmed(const std::string &s)
{
  const size_t a = s.find_first_not_of(" \t\r\n");
  return a == std::string::npos ? std::string()
                                : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

#if defined(XPUPEAK_CPU_X86)
static inline void cpuid(uint32_t leaf, uint32_t sub, uint32_t regs[4])
{
#if defined(_MSC_VER)
  int r[4];
  __cpuidex(r, (int)leaf, (int)sub);
  regs[0] = r[0];
  regs[1] = r[1];
  regs[2] = r[2];
  regs[3] = r[3];
#else
  __cpuid_count(leaf, sub, regs[0], regs[1], regs[2], regs[3]);
#endif
}
static std::string x86Brand()
{
  uint32_t regs[4];
  cpuid(0x80000000u, 0, regs);
  if (regs[0] < 0x80000004u)
    return {};
  char brand[49] = {0};
  for (uint32_t i = 0; i < 3; i++)
  {
    cpuid(0x80000002u + i, 0, regs);
    std::memcpy(brand + i * 16 + 0, &regs[0], 4);
    std::memcpy(brand + i * 16 + 4, &regs[1], 4);
    std::memcpy(brand + i * 16 + 8, &regs[2], 4);
    std::memcpy(brand + i * 16 + 12, &regs[3], 4);
  }
  return trimmed(brand);
}
static std::string x86Vendor()
{
  uint32_t regs[4];
  cpuid(0, 0, regs);
  char v[13] = {0};
  std::memcpy(v + 0, &regs[1], 4);
  std::memcpy(v + 4, &regs[3], 4);
  std::memcpy(v + 8, &regs[2], 4);
  return std::string(v);
}
#endif

// ---------------------------------------------------------------------------
// ARM MIDR_EL1 -> human-readable CPU name.  Many ARM machines expose no
// marketing brand string (server VMs, Windows-on-ARM), but MIDR is
// architecturally mandatory: implementer byte [31:24] + part number [15:4].
// Decoding uses a lookup table for KNOWN cores, but degrades gracefully on
// unknown ones — the implementer byte alone names the vendor, and an unknown
// part renders as "<Vendor> CPU (part 0x###)", never worse than the old
// "Unknown CPU"/"Linux CPU" fallbacks.  Heterogeneous chips list each distinct
// core with its count, e.g. "4x Cortex-X925 + 6x Cortex-A725".
// Linux + Windows only: macOS always has the sysctl brand string.
// ---------------------------------------------------------------------------
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__linux__) || defined(_WIN32))
static const char *armImplementerName(unsigned imp)
{
  switch (imp)
  {
  case 0x41: return "Arm";
  case 0x42: return "Broadcom";
  case 0x43: return "Cavium";
  case 0x46: return "Fujitsu";
  case 0x48: return "HiSilicon";
  case 0x4e: return "NVIDIA";
  case 0x50: return "Applied Micro";
  case 0x51: return "Qualcomm";
  case 0x53: return "Samsung";
  case 0x56: return "Marvell";
  case 0x61: return "Apple";
  case 0x69: return "Intel";
  case 0x6d: return "Microsoft";
  case 0xc0: return "Ampere";
  default:   return nullptr;
  }
}

static const char *armPartName(unsigned imp, unsigned part)
{
  if (imp == 0x41)  // Arm Ltd designs
    switch (part)
    {
    case 0xd03: return "Cortex-A53";     case 0xd04: return "Cortex-A35";
    case 0xd05: return "Cortex-A55";     case 0xd07: return "Cortex-A57";
    case 0xd08: return "Cortex-A72";     case 0xd09: return "Cortex-A73";
    case 0xd0a: return "Cortex-A75";     case 0xd0b: return "Cortex-A76";
    case 0xd0c: return "Neoverse N1";    case 0xd0d: return "Cortex-A77";
    case 0xd40: return "Neoverse V1";    case 0xd41: return "Cortex-A78";
    case 0xd44: return "Cortex-X1";      case 0xd46: return "Cortex-A510";
    case 0xd47: return "Cortex-A710";    case 0xd48: return "Cortex-X2";
    case 0xd49: return "Neoverse N2";    case 0xd4b: return "Cortex-A78C";
    case 0xd4d: return "Cortex-A715";    case 0xd4e: return "Cortex-X3";
    case 0xd4f: return "Neoverse V2";    case 0xd80: return "Cortex-A520";
    case 0xd81: return "Cortex-A720";    case 0xd82: return "Cortex-X4";
    case 0xd84: return "Neoverse V3";    case 0xd85: return "Cortex-X925";
    case 0xd87: return "Cortex-A725";    case 0xd88: return "Cortex-A520AE";
    case 0xd8e: return "Neoverse N3";
    default: return nullptr;
    }
  // Qualcomm custom cores (Kryo parts fall through to generic).  The kernel's
  // compatibles count by part ("qcom,oryon-2-2" is part 0x002), Qualcomm by
  // generation: part 0x002 is the 3rd Gen Oryon of the Snapdragon X2 Elite
  // and the 8 Elite Gen 5.
  if (imp == 0x51)
    switch (part)
    {
    case 0x001: return "Oryon";
    case 0x002: return "Oryon Gen 3";
    default: return nullptr;
    }
  if (imp == 0x4e)  // NVIDIA custom cores (Grace uses Arm Neoverse V2 above)
    switch (part)
    {
    case 0x003: return "Denver 2";
    case 0x004: return "Carmel";
    default: return nullptr;
    }
  if (imp == 0x6d)  // Microsoft (Azure Cobalt: Neoverse-N2-based, own implementer)
    switch (part)
    {
    case 0xd49: return "Azure Cobalt 100";
    default: return nullptr;
    }
  if (imp == 0xc0)  // Ampere
    switch (part)
    {
    case 0xac3: case 0xac4: return "AmpereOne";
    default: return nullptr;
    }
  if (imp == 0x48 && part == 0xd01) return "TaiShan V110";   // Kunpeng 920
  if (imp == 0x46 && part == 0x001) return "A64FX";
  return nullptr;
}

// Compose a name from the distinct cores (first-seen order).  A kind of core
// is its implementer, part AND variant: Qualcomm tells its Oryon core types
// apart by the variant alone -- an 8 Elite Gen 5 has six part 0x002 variant
// 2 cores and two variant 3 primes, a Snapdragon X2 Elite variants 2 and 1 --
// so keyed on the part, the chip read as eight alike.  Kinds that share a
// name then carry their top clock (`maxMHz`, by CPU number, 0 = unknown)
// where it tells them apart, else their variant as Arm writes it ("r3").
static std::string armCpuNameFromMidrs(const std::vector<uint64_t> &midrs,
                                       const std::vector<int> &maxMHz,
                                       std::string &vendorOut)
{
  struct Kind { unsigned imp, part, variant; int count, mhz; std::string name; };
  std::vector<Kind> kinds;
  for (size_t cpu = 0; cpu < midrs.size(); cpu++)
  {
    const uint64_t m = midrs[cpu];
    if (!m) continue;
    const unsigned imp = (unsigned)((m >> 24) & 0xFF), variant = (unsigned)((m >> 20) & 0xF),
                   part = (unsigned)((m >> 4) & 0xFFF);
    const int mhz = cpu < maxMHz.size() ? maxMHz[cpu] : 0;
    Kind *k = nullptr;
    for (auto &x : kinds)
      if (x.imp == imp && x.part == part && x.variant == variant) { k = &x; break; }
    if (!k)
    {
      kinds.push_back({imp, part, variant, 0, 0, {}});
      k = &kinds.back();
    }
    k->count++;
    k->mhz = std::max(k->mhz, mhz);
  }
  if (kinds.empty())
    return {};
  if (vendorOut.empty())
    if (const char *v = armImplementerName(kinds[0].imp)) vendorOut = v;
  for (auto &k : kinds)
  {
    if (const char *p = armPartName(k.imp, k.part))
    {
      k.name = p;
      continue;
    }
    char buf[48];
    const char *v = armImplementerName(k.imp);
    if (v) std::snprintf(buf, sizeof(buf), "%s CPU (part 0x%03x)", v, k.part);
    else   std::snprintf(buf, sizeof(buf), "ARM CPU (impl 0x%02x, part 0x%03x)", k.imp, k.part);
    k.name = buf;
  }
  std::vector<std::string> suffix(kinds.size());
  for (size_t i = 0; i < kinds.size(); i++)
  {
    std::vector<size_t> same;
    for (size_t j = 0; j < kinds.size(); j++)
      if (kinds[j].name == kinds[i].name) same.push_back(j);
    if (same.size() < 2)
      continue;
    bool byClock = true;
    for (size_t a : same)
      for (size_t b : same)
        byClock = byClock && kinds[a].mhz > 0 && (a == b || kinds[a].mhz != kinds[b].mhz);
    char buf[24];
    if (byClock) std::snprintf(buf, sizeof(buf), " (%.2f GHz)", kinds[i].mhz / 1000.0);
    else         std::snprintf(buf, sizeof(buf), " r%u", kinds[i].variant);
    suffix[i] = buf;
  }
  std::string name;
  for (size_t i = 0; i < kinds.size(); i++)
  {
    if (!name.empty()) name += " + ";
    // Only prefix per-kind core counts on heterogeneous chips; the homogeneous
    // count is already in the "Cores" device property.
    if (kinds.size() > 1) name += std::to_string(kinds[i].count) + "x ";
    name += kinds[i].name + suffix[i];
  }
  return name;
}

#if defined(__linux__)
// Per-CPU MIDR from sysfs (exposed by the arm64 kernel since 4.7); falls back
// to the "CPU implementer" / "CPU part" pairs in /proc/cpuinfo (present per
// processor block even when there is no "model name" on ARM).
static std::vector<uint64_t> collectMidrs(const std::string &cpuinfo)
{
  std::vector<uint64_t> v;
  for (int cpu = 0; cpu < 4096; cpu++)
  {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
    std::string s = readFile(path);
    if (s.empty())
      break;
    v.push_back(std::strtoull(s.c_str(), nullptr, 16));
  }
  if (!v.empty())
    return v;
  // cpuinfo fallback: each "CPU part" line pairs with the most recent
  // "CPU implementer" and "CPU variant" lines in its processor block.
  uint64_t imp = 0, variant = 0;
  size_t pos = 0;
  while (pos < cpuinfo.size())
  {
    size_t eol = cpuinfo.find('\n', pos);
    std::string line = cpuinfo.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
    if (line.rfind("CPU implementer", 0) == 0)
    {
      size_t c = line.find(':');
      if (c != std::string::npos) imp = std::strtoull(line.c_str() + c + 1, nullptr, 16);
    }
    else if (line.rfind("CPU variant", 0) == 0)
    {
      size_t c = line.find(':');
      if (c != std::string::npos) variant = std::strtoull(line.c_str() + c + 1, nullptr, 16);
    }
    else if (line.rfind("CPU part", 0) == 0)
    {
      size_t c = line.find(':');
      if (c != std::string::npos)
      {
        uint64_t part = std::strtoull(line.c_str() + c + 1, nullptr, 16);
        v.push_back((imp << 24) | ((variant & 0xF) << 20) | ((part & 0xFFF) << 4));
      }
    }
    if (eol == std::string::npos) break;
    pos = eol + 1;
  }
  return v;
}

// Each CPU's top clock in MHz by CPU number, 0 where cpufreq does not say.
static std::vector<int> collectMaxMHz(size_t cpus)
{
  std::vector<int> v(cpus, 0);
  for (size_t cpu = 0; cpu < cpus; cpu++)
  {
    char path[96];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%zu/cpufreq/cpuinfo_max_freq", cpu);
    v[cpu] = (int)(std::strtoull(readFile(path).c_str(), nullptr, 10) / 1000);
  }
  return v;
}
#elif defined(_WIN32)
// Windows exports each core's (sanitised) MIDR_EL1 as the REG_QWORD "CP 4000"
// under CentralProcessor\<n> — same mechanism as the ID-register feature probe
// in cpu_features.cpp.
static std::vector<uint64_t> collectMidrs()
{
  std::vector<uint64_t> v;
  for (int cpu = 0; cpu < 4096; cpu++)
  {
    char key[80];
    std::snprintf(key, sizeof(key),
                  "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\%d", cpu);
    uint64_t midr = 0;
    DWORD sz = sizeof(midr);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, key, "CP 4000", RRF_RT_REG_QWORD,
                     nullptr, &midr, &sz) != ERROR_SUCCESS)
      break;
    v.push_back(midr);
  }
  return v;
}
#endif
#endif // (aarch64 || ARM64) && (linux || windows)

// ---------------------------------------------------------------------------
// The processor's facts (HostCpu::facts).  Linux and Windows
// describe each online CPU and every cache instance the OS lists; the
// clusters -- one per kind of core -- their kinds, and which caches the whole
// processor shares are drawn from that here, the same way for both.  Apple's
// performance levels come grouped already (appleFacts).
// ---------------------------------------------------------------------------
namespace {

// One logical CPU, as its platform describes it.
struct TopoCpu
{
  int id = -1;
  long long core = -1;      // its physical core, unique across packages; -1 unknown
  uint64_t rank = 0;        // the OS's ranking: higher is faster
  int maxMHz = 0;           // 0 where the OS does not say
  uint64_t midr = 0;        // Arm: MIDR_EL1; 0 unknown
  std::string tier;         // what makes two CPUs the same kind of core
  std::string about;        // what the OS says of it, for the --verbose dump
  std::string cache[4];     // the instances it reads: [0] L1d, [1] L1i, [2] L2, [3] L3
};

// One cache instance the OS lists, and the CPUs that read it.
struct TopoCache
{
  int slot = 0;             // as TopoCpu::cache
  uint64_t size = 0;        // 0: listed without one
  unsigned line = 0;        // 0: not given
  std::vector<int> cpus;
};
using TopoCaches = std::map<std::string, TopoCache>;

const CacheLevel kSlotLevel[4] = {CacheLevel::L1d, CacheLevel::L1i,
                                           CacheLevel::L2, CacheLevel::L3};
const char *const kSlotName[4] = {"L1d", "L1i", "L2", "L3"};

} // anonymous namespace

// "64 KB", "12 MB"; "unsized" for a level the OS lists without a size.
static std::string topoBytes(uint64_t b)
{
  char buf[32];
  if (!b)
    return "unsized";
  if (b >= (1ull << 20) && !(b % (1ull << 20)))
    std::snprintf(buf, sizeof(buf), "%llu MB", (unsigned long long)(b >> 20));
  else if (b >= 1024 && !(b % 1024))
    std::snprintf(buf, sizeof(buf), "%llu KB", (unsigned long long)(b >> 10));
  else
    std::snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)b);
  return buf;
}

// CPU ids as ranges: "0-3,8".
[[maybe_unused]] static std::string cpuRanges(std::vector<int> ids)
{
  std::sort(ids.begin(), ids.end());
  std::string out;
  for (size_t i = 0; i < ids.size();)
  {
    size_t j = i;
    while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1)
      j++;
    out += (out.empty() ? "" : ",") + std::to_string(ids[i]);
    if (j > i)
      out += "-" + std::to_string(ids[j]);
    i = j + 1;
  }
  return out;
}

// The size of each cache `c` reads, as a kind of core's signature: "/32768/...".
[[maybe_unused]] static std::string cacheSignature(const TopoCpu &c, const TopoCaches &caches)
{
  std::string out;
  for (int s = 0; s < 4; s++)
  {
    auto it = c.cache[s].empty() ? caches.end() : caches.find(c.cache[s]);
    out += "/" + std::to_string(it == caches.end() ? 0 : it->second.size);
  }
  return out;
}

// The microarchitecture a MIDR names, where the part table knows it.  x86
// gets none: its CPUID family, model and stepping are stored as they are,
// and naming them is a reader's table, as a model id's name is.
[[maybe_unused]] static std::string microarchOf(uint64_t midr)
{
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__linux__) || defined(_WIN32))
  if (const char *p = armPartName((unsigned)((midr >> 24) & 0xFF), (unsigned)((midr >> 4) & 0xFFF)))
    return p;
#endif
  (void)midr;
  return {};
}

// The clusters' kinds, fastest first.  None for a CPU of one kind of core.
// By rank otherwise: the fastest is `performance` and the slowest
// `efficiency`.  On Arm a prime core sits above the big ones -- the fastest of
// three or more kinds, or the faster of two bins of one core (an 8 Elite's
// Oryon) -- and on x86 a third, slowest kind is `low_power` (Intel's LP
// E-cores), the kinds between it and the fastest `efficiency`.
[[maybe_unused]] static void assignKinds(std::vector<CpuCluster> &cl,
                                         const std::vector<uint64_t> &midr, bool arm)
{
  const size_t n = cl.size();
  if (n < 2)
    return;
  auto set = [&](size_t i, ClusterKind k) { cl[i].kind = toString(k); };
  auto core = [](uint64_t m) { return m & 0xFF00FFF0ull; };   // implementer + part
  for (size_t i = 0; i < n; i++)
    set(i, ClusterKind::Performance);
  set(n - 1, ClusterKind::Efficiency);
  if (arm)
  {
    const bool oneCore = n == 2 && midr[0] && core(midr[0]) == core(midr[1]);
    if (n >= 3 || oneCore)
      set(0, ClusterKind::Prime);
    if (oneCore)
      set(1, ClusterKind::Performance);
  }
  else if (n >= 3)
  {
    for (size_t i = 1; i + 1 < n; i++)
      set(i, ClusterKind::Efficiency);
    set(n - 1, ClusterKind::LowPower);
  }
}

// The --verbose lines for the facts' clusters, after those for what they
// were drawn from: one per cluster, and the caches the processor shares.
static void logClusters(HostCpu &host)
{
  const CpuFacts &f = host.facts;
  auto cacheList = [](const std::vector<CacheInfo> &list) {
    std::string out;
    for (const CacheInfo &e : list)
    {
      out += std::string(out.empty() ? "" : ", ") + e.level + " " + topoBytes(e.sizeBytes);
      if (e.instances)
        out += " x" + std::to_string(e.instances);
    }
    return out.empty() ? std::string("none") : out;
  };
  for (size_t k = 0; k < f.clusters.size(); k++)
  {
    const CpuCluster &c = f.clusters[k];
    std::string line = "cluster " + std::to_string(k) + ": " +
                       (c.kind.empty() ? std::string("one kind of core") : c.kind) + ", " +
                       std::to_string(c.cores) + " cores x " + std::to_string(c.threadsPerCore) +
                       (c.threadsPerCore == 1 ? " thread" : " threads");
    if (c.maxMhz)
      line += ", " + std::to_string(c.maxMhz) + " MHz";
    if (!c.microarch.empty())
      line += ", " + c.microarch;
    if (!c.midr.empty())
      line += " (midr " + c.midr + ")";
    host.topologyLines.push_back(line + "; caches " + cacheList(c.caches));
  }
  host.topologyLines.push_back("caches the whole processor shares: " + cacheList(f.caches));
}

// The facts' clusters, cores, threads and caches from the CPUs and cache
// instances the OS lists, and the --verbose lines that show both.
[[maybe_unused]] static void buildClusters(HostCpu &host,
                                           const std::vector<TopoCpu> &cpus,
                                           const TopoCaches &caches, bool arm)
{
  CpuFacts &f = host.facts;
  if (cpus.empty())
    return;

  // The kinds of core, fastest first: by the best rank among each one's CPUs,
  // the first seen winning a tie.
  struct Tier
  {
    std::vector<size_t> members;
    uint64_t rank = 0;
  };
  std::vector<Tier> tiers;
  std::map<std::string, size_t> tierIndex;
  for (size_t i = 0; i < cpus.size(); i++)
  {
    auto it = tierIndex.find(cpus[i].tier);
    if (it == tierIndex.end())
    {
      it = tierIndex.emplace(cpus[i].tier, tiers.size()).first;
      tiers.emplace_back();
    }
    Tier &t = tiers[it->second];
    t.members.push_back(i);
    t.rank = std::max(t.rank, cpus[i].rank);
  }
  std::vector<size_t> order(tiers.size());
  for (size_t i = 0; i < order.size(); i++)
    order[i] = i;
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return tiers[a].rank > tiers[b].rank; });

  f.clusters.clear();
  std::vector<uint64_t> midrs;
  std::map<int, size_t> clusterOf;   // CPU id -> cluster
  for (size_t k = 0; k < order.size(); k++)
  {
    const Tier &t = tiers[order[k]];
    CpuCluster c;
    std::set<long long> cores;
    uint64_t midr = 0;
    int mhz = 0;
    for (size_t i : t.members)
    {
      const TopoCpu &u = cpus[i];
      cores.insert(u.core >= 0 ? u.core : -1 - (long long)u.id);   // unknown: a core of its own
      mhz = std::max(mhz, u.maxMHz);
      if (!midr)
        midr = u.midr;
      clusterOf[u.id] = k;
    }
    c.cores          = (unsigned)cores.size();
    c.threadsPerCore = (unsigned)((t.members.size() + cores.size() - 1) / cores.size());
    c.maxMhz         = (unsigned)mhz;
    if (midr)
    {
      char hex[16];
      std::snprintf(hex, sizeof(hex), "%08llx", (unsigned long long)(midr & 0xFFFFFFFFull));
      c.midr      = hex;
      c.microarch = microarchOf(midr);
    }
    f.clusters.push_back(c);
    midrs.push_back(midr);
  }
  assignKinds(f.clusters, midrs, arm);

  // An instance is its cluster's own, or the whole processor's: read by more
  // than one kind of core, or by every CPU there is.  Instances alike are
  // counted together, smaller levels first.
  std::vector<const TopoCache *> ordered;
  for (const auto &kv : caches)
    ordered.push_back(&kv.second);
  std::stable_sort(ordered.begin(), ordered.end(), [](const TopoCache *a, const TopoCache *b) {
    return a->slot != b->slot ? a->slot < b->slot : a->size > b->size;
  });
  auto add = [](std::vector<CacheInfo> &list, const TopoCache &c) {
    const std::string level = toString(kSlotLevel[c.slot]);
    for (CacheInfo &e : list)
      if (e.level == level && e.sizeBytes == c.size && e.lineBytes == c.line)
      {
        e.instances++;
        return;
      }
    CacheInfo e;
    e.level     = level;
    e.sizeBytes = c.size;
    e.instances = 1;
    e.lineBytes = c.line;
    list.push_back(e);
  };
  f.caches.clear();
  for (const TopoCache *c : ordered)
  {
    std::set<size_t> kinds;
    size_t online = 0;
    for (int id : c->cpus)
    {
      auto it = clusterOf.find(id);
      if (it == clusterOf.end())
        continue;
      kinds.insert(it->second);
      online++;
    }
    if (kinds.empty())
      continue;
    const bool whole = kinds.size() > 1 || (online == cpus.size() && cpus.size() > 1);
    add(whole ? f.caches : f.clusters[*kinds.begin()].caches, *c);
  }

  f.threads = (unsigned)cpus.size();
  f.cores   = 0;
  for (const CpuCluster &c : f.clusters)
    f.cores += c.cores;

  // What the OS said of each CPU, then what was drawn from it.
  for (const TopoCpu &t : cpus)
  {
    std::string caches_;
    for (int s = 0; s < 4; s++)
    {
      auto it = t.cache[s].empty() ? caches.end() : caches.find(t.cache[s]);
      if (it == caches.end())
        continue;
      caches_ += std::string(caches_.empty() ? "" : ", ") + kSlotName[s] + " " +
                 topoBytes(it->second.size);
      if (it->second.cpus.size() > 1)
        caches_ += " [" + cpuRanges(it->second.cpus) + "]";
    }
    host.topologyLines.push_back("cpu" + std::to_string(t.id) + ": " + t.about + "; " +
                                 (caches_.empty() ? std::string("no caches listed") : caches_));
  }
  logClusters(host);
}

// ---------------------------------------------------------------------------
// Per-CPU topology: which CPU is fastest, and which cache instance every CPU
// reads at each level.  The OS ranks the cores -- Linux `cpu_capacity`, else
// the highest maximum clock; Windows `EfficiencyClass`.  macOS describes its cores by performance level instead (appleFacts).
// ---------------------------------------------------------------------------
#if defined(__linux__) || defined(_WIN32)
namespace {

// One cache instance on the chip, keyed by whatever identifies it to the OS:
// the CPUs sharing it in sysfs, a device-tree phandle, a GLPI group mask.
struct CacheInstance
{
  int level = 0;
  uint64_t size = 0;           // 0 = listed without a size
  std::vector<int> cpus;       // the CPUs that read it
};

// One CPU before ordering: its rank and the instance it reads at L1d / L2 / L3.
struct CpuRecord
{
  int id = -1;
  uint64_t rank = 0;
  int maxMHz = 0;
  std::string key[4];          // [1] L1d, [2] L2, [3] L3; empty = none listed
  std::string part;            // what its kind of core is called, where known
};

} // anonymous namespace

// Every online CPU and every cache instance the OS listed, as HostCpu keeps
// them: a CPU's caches by their place in the list.
static void keepTopology(HostCpu &host, const std::vector<CpuRecord> &recs,
                         const std::map<std::string, CacheInstance> &inst)
{
  std::map<std::string, int> index;
  for (const auto &kv : inst)
  {
    index[kv.first] = (int)host.caches.size();
    host.caches.push_back({kv.second.level, kv.second.size, kv.second.cpus});
  }
  for (const CpuRecord &r : recs)
  {
    HostCpu::Cpu c;
    c.id     = r.id;
    c.rank   = r.rank;
    c.maxMHz = r.maxMHz;
    c.part   = r.part;
    for (int lvl = 1; lvl <= 3; lvl++)
    {
      auto it = r.key[lvl].empty() ? index.end() : index.find(r.key[lvl]);
      if (it != index.end())
        c.cache[lvl] = it->second;
    }
    host.cpus.push_back(std::move(c));
  }
}

#if (defined(__aarch64__) || defined(_M_ARM64))
static std::string armPartOf(uint64_t midr)
{
  const char *p = armPartName((unsigned)((midr >> 24) & 0xFF), (unsigned)((midr >> 4) & 0xFFF));
  return p ? p : "";
}
#endif
#endif // linux || windows

#if defined(__linux__)
// A device-tree cell -- a 32-bit big-endian property value -- or 0 if absent.
static uint32_t dtCell(const std::string &path)
{
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f)
    return 0;
  unsigned char b[4];
  const size_t n = std::fread(b, 1, sizeof(b), f);
  std::fclose(f);
  return n == 4 ? (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3] : 0;
}

// Every node under `dir`, `depth` levels down, by phandle.  Cache nodes live
// under /cpus: beside the cpu nodes, or inside the node of the cpu they serve.
static void dtPhandles(const std::string &dir, int depth, std::map<uint32_t, std::string> &out)
{
  uint32_t ph = dtCell(dir + "/phandle");
  if (!ph)
    ph = dtCell(dir + "/linux,phandle");
  if (ph)
    out[ph] = dir;
  if (depth == 0)
    return;
  DIR *d = opendir(dir.c_str());
  if (!d)
    return;
  while (dirent *e = readdir(d))
  {
    if (e->d_name[0] == '.')
      continue;
    const std::string child = dir + "/" + e->d_name;
    struct stat st;
    if (stat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode))
      dtPhandles(child, depth - 1, out);
  }
  closedir(d);
}

// The device tree's sized caches for `cpu`: its node's d-cache-size, then each
// next-level-cache node's cache-size.  The kernel builds sysfs from this same
// tree, so it only adds something where sysfs listed a level without a size
// or listed nothing -- but it is the last place to look before deciding a
// level is not there.
namespace {
struct DtCache
{
  int level;
  uint64_t size;
  std::string key;
};
} // anonymous namespace
static std::vector<DtCache> dtCaches(int cpu, const std::map<uint32_t, std::string> &phandles)
{
  std::vector<DtCache> out;
  char link[96];
  std::snprintf(link, sizeof(link), "/sys/devices/system/cpu/cpu%d/of_node", cpu);
  char real[PATH_MAX];
  if (!realpath(link, real))
    return out;
  const std::string node = real;
  if (uint32_t sz = dtCell(node + "/d-cache-size"))
    out.push_back({1, sz, "dt:l1d:cpu" + std::to_string(cpu)});
  int level = 1;
  uint32_t next = dtCell(node + "/next-level-cache");
  for (int hop = 0; next && hop < 4; hop++)
  {
    auto it = phandles.find(next);
    if (it == phandles.end())
      break;
    const uint32_t lvl = dtCell(it->second + "/cache-level");
    level = lvl ? (int)lvl : level + 1;
    if (uint32_t sz = dtCell(it->second + "/cache-size"))
      out.push_back({level, sz, "dt:" + std::to_string(next)});
    next = dtCell(it->second + "/next-level-cache");
  }
  return out;
}

// Whether this is an Arm system-on-chip, whatever physical_package_id says.
// Linux before 5.19 took each core cluster of a device-tree machine for a
// package of its own: a Galaxy M33 on 5.10, two clusters, read two sockets.
// Such a machine is one socket unless its cpu-map names several; servers
// describe theirs through ACPI, which has always told the two apart.  An
// Android app may not read the device tree, and no such device has two.
static bool armOneSocket()
{
#if defined(__ANDROID__)
  return true;
#elif defined(__aarch64__) || defined(__arm__)
  struct stat st;
  return stat("/proc/device-tree/cpus", &st) == 0 && stat("/proc/device-tree/cpus/cpu-map/socket1", &st) != 0;
#else
  return false;
#endif
}

// Linux / Android: rank every online CPU, and read the cache instances out of
// each CPU's own sysfs rather than cpu0's -- on a phone cpu0 is a little core,
// with a little core's caches.  `midrs` (arm64) is each CPU's MIDR, for one that
// has no register file of its own to read.
static void linuxTopology(HostCpu &host, const std::vector<uint64_t> &midrs)
{
  std::vector<int> online = parseCpuList(readFile("/sys/devices/system/cpu/online"));
  if (online.empty())
    for (int c = 0; c < (int)host.logicalCores; c++)
      online.push_back(c);

  std::map<std::string, CacheInstance> inst;
  std::vector<CpuRecord> recs;
  std::map<uint32_t, std::string> phandles;
  bool phandlesRead = false;
  // For the facts, what else the OS says of each CPU -- its core, its MIDR,
  // which PMU claims it on an Intel hybrid -- beside `recs`, and of the cache
  // instances: their line sizes, and the instruction caches the rows never
  // use.
  struct CpuExtra
  {
    long long core = -1;
    int package = -1;
    uint64_t midr = 0;
    std::string l1i;
  };
  std::vector<CpuExtra> extras;
  TopoCaches l1i;
  std::map<std::string, unsigned> lineOf;
  const std::vector<int> pmuCore = parseCpuList(readFile("/sys/devices/cpu_core/cpus"));
  const std::vector<int> pmuAtom = parseCpuList(readFile("/sys/devices/cpu_atom/cpus"));
  auto dt = [&](int cpu) {
    if (!phandlesRead)
    {
      dtPhandles("/sys/firmware/devicetree/base/cpus", 3, phandles);
      phandlesRead = true;
    }
    return dtCaches(cpu, phandles);
  };

  for (int cpu : online)
  {
    char base[64];
    std::snprintf(base, sizeof(base), "/sys/devices/system/cpu/cpu%d/", cpu);
    const std::string b = base;
    CpuRecord r;
    r.id = cpu;
    // cpu_capacity is the scheduler's own measure (arm64 / riscv: 1024 = the
    // biggest core at its top clock); x86 has none, and its hybrid parts
    // rank by maximum clock instead, as do favoured cores.
    const uint64_t capacity =
        std::strtoull(readFile((b + "cpu_capacity").c_str()).c_str(), nullptr, 10);
    const uint64_t maxKHz =
        std::strtoull(readFile((b + "cpufreq/cpuinfo_max_freq").c_str()).c_str(), nullptr, 10);
    r.rank   = (capacity << 32) | (maxKHz & 0xffffffffull);
    r.maxMHz = (int)(maxKHz / 1000);

    CpuExtra x;
    {
      const std::string coreId = readFile((b + "topology/core_id").c_str());
      const std::string pkgId  = readFile((b + "topology/physical_package_id").c_str());
      const long core = coreId.empty() ? -1 : std::strtol(coreId.c_str(), nullptr, 10);
      x.package = pkgId.empty() ? -1 : (int)std::strtol(pkgId.c_str(), nullptr, 10);
      if (core >= 0)
        x.core = ((long long)std::max(x.package, 0) << 32) | (long long)core;
#if defined(__aarch64__)
      // Read per CPU: the list collectMidrs() keeps stops at the first CPU
      // without a register file, and an Android phone takes cores offline.
      const std::string m = readFile((b + "regs/identification/midr_el1").c_str());
      x.midr = !m.empty() ? std::strtoull(m.c_str(), nullptr, 16)
                          : ((size_t)cpu < midrs.size() ? midrs[(size_t)cpu] : 0);
      r.part = armPartOf(x.midr);
#else
      // Intel hybrid: the core PMU lists the P-cores.
      if (std::find(pmuCore.begin(), pmuCore.end(), cpu) != pmuCore.end())
        r.part = "P-core";
#endif
    }

    uint64_t sizes[4] = {0, 0, 0, 0};
    bool unsized = false;
    for (int idx = 0; idx < 16; idx++)
    {
      const std::string ip = b + "cache/index" + std::to_string(idx) + "/";
      const std::string lvl = readFile((ip + "level").c_str());
      if (lvl.empty())
        break;
      const int level = std::atoi(lvl.c_str());
      const std::string type = readFile((ip + "type").c_str());
      const bool data = type.rfind("Data", 0) == 0;
      std::string shared = readFile((ip + "shared_cpu_list").c_str());
      shared.erase(shared.find_last_not_of(" \t\r\n") + 1);
      const std::string sharers = shared.empty() ? "cpu" + std::to_string(cpu) : shared;
      const unsigned line = (unsigned)std::atoi(readFile((ip + "coherency_line_size").c_str()).c_str());
      // The instruction cache is a fact only: no row reads it.
      if (level == 1 && type.rfind("Instruction", 0) == 0)
      {
        x.l1i = "L1i:" + sharers;
        TopoCache &ic = l1i[x.l1i];
        ic.slot = 1;
        if (!ic.size)
          ic.size = parseCacheSize(readFile((ip + "size").c_str()));
        if (!ic.line)
          ic.line = line;
        ic.cpus.push_back(cpu);
        continue;
      }
      if (level < 1 || level > 3 || !(data || (level > 1 && type.rfind("Unified", 0) == 0)))
        continue;
      r.key[level] = "L" + std::to_string(level) + ":" + sharers;
      if (line)
        lineOf[r.key[level]] = line;
      sizes[level] = parseCacheSize(readFile((ip + "size").c_str()));
      unsized = unsized || !sizes[level];
    }
    // arm64 lists a level without its `size` when the device tree handed to
    // the kernel had none; some kernels list no caches at all.
    if (unsized || r.key[1].empty())
      for (const DtCache &d : dt(cpu))
        if (d.level >= 1 && d.level <= 3 && !sizes[d.level])
        {
          if (r.key[d.level].empty())
            r.key[d.level] = d.key;
          sizes[d.level] = d.size;
        }
    for (int lvl = 1; lvl <= 3; lvl++)
    {
      if (r.key[lvl].empty())
        continue;
      CacheInstance &ci = inst[r.key[lvl]];
      ci.level = lvl;
      if (!ci.size)
        ci.size = sizes[lvl];
      ci.cpus.push_back(cpu);
    }
    recs.push_back(r);
    extras.push_back(x);
  }

  // No CPU listed an L3.  That is a real answer on most phones and every
  // Apple-designed core, but only once the device tree describes none either.
  bool anyL3 = false;
  for (const auto &kv : inst)
    anyL3 = anyL3 || kv.second.level == 3;
  if (!anyL3)
    for (CpuRecord &r : recs)
      for (const DtCache &d : dt(r.id))
        if (d.level == 3)
        {
          r.key[3] = d.key;
          CacheInstance &ci = inst[d.key];
          ci.level = 3;
          ci.size  = d.size;
          ci.cpus.push_back(r.id);
        }

  // The facts, from every online CPU and every instance listed, before any
  // size is measured.  A kind of core is its MIDR and the OS's capacity and
  // clock on Arm, where a faster bin of one core is a cluster of its own; on
  // x86 the PMU that claims it (Intel's P- and E-cores), since favoured cores
  // of one kind boost higher without being another kind.  The caches it
  // reads tell the rest apart (AMD's compact cores).
  {
#if defined(__aarch64__)
    const bool arm = true;
#else
    const bool arm = false;
#endif
    TopoCaches caches = l1i;
    for (const auto &kv : inst)
    {
      TopoCache &c = caches[kv.first];
      c.slot = kv.second.level == 1 ? 0 : kv.second.level;
      c.size = kv.second.size;
      auto ln = lineOf.find(kv.first);
      c.line = ln == lineOf.end() ? 0 : ln->second;
      c.cpus = kv.second.cpus;
    }
    std::vector<TopoCpu> cpus;
    std::set<int> packages;
    for (size_t i = 0; i < recs.size(); i++)
    {
      const CpuRecord &r = recs[i];
      const CpuExtra &x = extras[i];
      TopoCpu t;
      t.id     = r.id;
      t.core   = x.core;
      t.rank   = r.rank;
      t.maxMHz = r.maxMHz;
      t.midr   = x.midr;
      t.cache[0] = r.key[1];
      t.cache[1] = x.l1i;
      t.cache[2] = r.key[2];
      t.cache[3] = r.key[3];
      if (x.package >= 0)
        packages.insert(x.package);
      const bool pCore = std::find(pmuCore.begin(), pmuCore.end(), r.id) != pmuCore.end();
      const bool eCore = std::find(pmuAtom.begin(), pmuAtom.end(), r.id) != pmuAtom.end();
      char about[160];
      std::snprintf(about, sizeof(about), "package %d core %lld, capacity %llu, %d MHz", x.package,
                    x.core >= 0 ? (x.core & 0xffffffffll) : -1ll,
                    (unsigned long long)(r.rank >> 32), r.maxMHz);
      t.about = about;
      if (x.midr)
      {
        char m[32];
        std::snprintf(m, sizeof(m), ", midr %08llx", (unsigned long long)(x.midr & 0xFFFFFFFFull));
        t.about += m;
      }
      if (pCore || eCore)
        t.about += pCore ? ", P-core" : ", E-core";
      char tier[64];
      if (arm)
        std::snprintf(tier, sizeof(tier), "%llx/%llu", (unsigned long long)(x.midr & 0xFF0FFFF0ull),
                      (unsigned long long)r.rank);
      else
        std::snprintf(tier, sizeof(tier), "pmu%d", pCore ? 1 : eCore ? 2 : 0);
      t.tier = tier + cacheSignature(t, caches);
      cpus.push_back(t);
    }
    host.facts.sockets = (armOneSocket() && !packages.empty()) ? 1u : (unsigned)packages.size();
    buildClusters(host, cpus, caches, arm);
  }

  keepTopology(host, recs, inst);
  (void)midrs;
}

#elif defined(_WIN32)
namespace {
// One GLPI cache record.
struct WinCache
{
  int level;
  uint64_t size;
  WORD group;
  KAFFINITY mask;
  bool instruction;   // an L1i: a fact only, which no row reads
  unsigned line;
};
// One GLPI core record: the logical processors that are its threads.
struct WinCore
{
  WORD group;
  KAFFINITY mask;
};
} // anonymous namespace

// Windows: GLPI's cache records carry the mask of the processors sharing each
// instance, and CPU sets rank the processors (EfficiencyClass: higher is
// faster).  Group 0 only, which is all the CPU backend's pinning addresses: a
// machine with several processor groups has no topology here, and its facts no
// clusters.
static void windowsTopology(HostCpu &host, const std::vector<WinCache> &caches,
                            const std::vector<WinCore> &cores, const std::vector<uint64_t> &midrs)
{
  if (GetActiveProcessorGroupCount() != 1)
    return;
  DWORD_PTR procMask = 0, sysMask = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask) || !sysMask)
    return;

  int effClass[64] = {0};
  ULONG len = 0;
  GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
  if (len)
  {
    std::vector<char> buf(len);
    if (GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()),
                                   len, &len, GetCurrentProcess(), 0))
      for (char *p = buf.data(); p < buf.data() + len;)
      {
        auto *e = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION *>(p);
        if (e->Size == 0)
          break;
        if (e->Type == CpuSetInformation && e->CpuSet.Group == 0 &&
            e->CpuSet.LogicalProcessorIndex < 64)
          effClass[e->CpuSet.LogicalProcessorIndex] = e->CpuSet.EfficiencyClass;
        p += e->Size;
      }
  }

  std::vector<CpuRecord> recs;
  for (int lp = 0; lp < 64; lp++)
  {
    if (!(sysMask & ((DWORD_PTR)1 << lp)))
      continue;
    CpuRecord r;
    r.id   = lp;
    r.rank = (uint64_t)effClass[lp];
#if defined(_M_ARM64) || defined(__aarch64__)
    if ((size_t)lp < midrs.size())
      r.part = armPartOf(midrs[(size_t)lp]);
#endif
    recs.push_back(r);
  }
  std::map<std::string, CacheInstance> inst;
  for (const WinCache &c : caches)
  {
    if (c.group != 0 || c.level < 1 || c.level > 3 || c.instruction)
      continue;
    char key[48];
    std::snprintf(key, sizeof(key), "L%d:%llx", c.level, (unsigned long long)c.mask);
    CacheInstance &ci = inst[key];
    ci.level = c.level;
    ci.size  = c.size;
    for (CpuRecord &r : recs)
      if (c.mask & ((KAFFINITY)1 << r.id))
      {
        r.key[c.level] = key;
        ci.cpus.push_back(r.id);
      }
  }
  // The facts, from every processor of group 0: a kind of core is its
  // efficiency class, its MIDR on Arm, and the caches it reads.  GLPI gives
  // no clock.
  {
#if defined(_M_ARM64) || defined(__aarch64__)
    const bool arm = true;
#else
    const bool arm = false;
#endif
    TopoCaches tc;
    for (const WinCache &c : caches)
    {
      if (c.group != 0 || c.level < 1 || c.level > 3)
        continue;
      char key[48];
      std::snprintf(key, sizeof(key), "%c%d:%llx", c.instruction ? 'i' : 'd', c.level,
                    (unsigned long long)c.mask);
      TopoCache &t = tc[key];
      t.slot = c.instruction ? 1 : (c.level == 1 ? 0 : c.level);   // only L1i is collected
      t.size = c.size;
      t.line = c.line;
      t.cpus.clear();
      for (const CpuRecord &r : recs)
        if (c.mask & ((KAFFINITY)1 << r.id))
          t.cpus.push_back(r.id);
    }
    std::vector<TopoCpu> cpus;
    for (const CpuRecord &r : recs)
    {
      TopoCpu t;
      t.id   = r.id;
      t.rank = r.rank;
      for (size_t k = 0; k < cores.size(); k++)
        if (cores[k].group == 0 && (cores[k].mask & ((KAFFINITY)1 << r.id)))
          t.core = (long long)k;
#if defined(_M_ARM64) || defined(__aarch64__)
      if ((size_t)r.id < midrs.size())
        t.midr = midrs[(size_t)r.id];
#endif
      for (const auto &kv : tc)
        if (std::find(kv.second.cpus.begin(), kv.second.cpus.end(), r.id) != kv.second.cpus.end())
          t.cache[kv.second.slot] = kv.first;
      char about[96];
      std::snprintf(about, sizeof(about), "core %lld, efficiency class %llu", t.core,
                    (unsigned long long)r.rank);
      t.about = about;
      if (t.midr)
      {
        char m[32];
        std::snprintf(m, sizeof(m), ", midr %08llx", (unsigned long long)(t.midr & 0xFFFFFFFFull));
        t.about += m;
      }
      char tier[64];
      std::snprintf(tier, sizeof(tier), "%llu/%llx", (unsigned long long)r.rank,
                    (unsigned long long)(t.midr & 0xFF0FFFF0ull));
      t.tier = tier + cacheSignature(t, tc);
      cpus.push_back(t);
    }
    buildClusters(host, cpus, tc, arm);
  }

  keepTopology(host, recs, inst);
  (void)midrs;
}
#endif

// ---------------------------------------------------------------------------
// The facts every platform gives the same way.
// ---------------------------------------------------------------------------

#if defined(__APPLE__)
#if defined(__aarch64__)
// Apple's AMX: the matrix unit beside each cluster, reached only through
// Accelerate, that every Apple core family since the A13's has -- M1 to M3
// among them.  From M4 the probe sees the same unit as SME instead.
static bool appleAmx()
{
  switch ((uint32_t)sysctlU64("hw.cpufamily"))
  {
  case 0:
  case CPUFAMILY_ARM_SWIFT:
  case CPUFAMILY_ARM_CYCLONE:
  case CPUFAMILY_ARM_TYPHOON:
  case CPUFAMILY_ARM_TWISTER:
  case CPUFAMILY_ARM_HURRICANE:
  case CPUFAMILY_ARM_MONSOON_MISTRAL:
  case CPUFAMILY_ARM_VORTEX_TEMPEST:
    return false;
  default:
    return true;
  }
}
#endif

// Apple's facts: a cluster per performance level, as the OS groups its cores
// -- there is no per-CPU topology to draw them from, and Apple silicon gives
// no clock -- with each level's L1s and its L2s, one per `cpusperl2` CPUs.
// An Intel Mac has no levels and gets one cluster of the sizes it reports.
static void appleFacts(HostCpu &host)
{
  CpuFacts &f = host.facts;
  const unsigned line = (unsigned)sysctlU64("hw.cachelinesize");
  auto cache = [line](CacheLevel level, uint64_t size, unsigned instances) {
    CacheInfo c;
    c.level     = toString(level);
    c.sizeBytes = size;
    c.instances = instances;
    c.lineBytes = line;
    return c;
  };
  const uint64_t nLevels = sysctlU64("hw.nperflevels");
  for (uint64_t lvl = 0; lvl < nLevels; lvl++)
  {
    auto key = [lvl](const char *name) {
      char k[64];
      std::snprintf(k, sizeof(k), "hw.perflevel%llu.%s", (unsigned long long)lvl, name);
      return std::string(k);
    };
    const std::string name = sysctlStr(key("name").c_str());
    const unsigned cores   = (unsigned)sysctlU64(key("physicalcpu").c_str());
    const unsigned threads = (unsigned)sysctlU64(key("logicalcpu").c_str());
    const unsigned perL2   = (unsigned)sysctlU64(key("cpusperl2").c_str());
    const uint64_t l1d = sysctlU64(key("l1dcachesize").c_str());
    const uint64_t l1i = sysctlU64(key("l1icachesize").c_str());
    const uint64_t l2  = sysctlU64(key("l2cachesize").c_str());
    CpuCluster c;
    // The OS names its levels; a CPU of one level is one kind of core.
    if (nLevels > 1)
    {
      if (name == "Performance")     c.kind = toString(ClusterKind::Performance);
      else if (name == "Efficiency") c.kind = toString(ClusterKind::Efficiency);
    }
    c.cores          = cores;
    c.threadsPerCore = cores ? (threads + cores - 1) / cores : 0;
    if (l1d)
      c.caches.push_back(cache(CacheLevel::L1d, l1d, cores));
    if (l1i)
      c.caches.push_back(cache(CacheLevel::L1i, l1i, cores));
    if (l2)
      c.caches.push_back(cache(CacheLevel::L2, l2,
                               perL2 ? (threads + perL2 - 1) / perL2 : 0));
    f.clusters.push_back(c);
    host.topologyLines.push_back(
        "perflevel" + std::to_string(lvl) + " " + name + ": " + std::to_string(cores) +
        " cores, " + std::to_string(threads) + " threads; L1d " + topoBytes(l1d) + ", L1i " +
        topoBytes(l1i) + ", L2 " + topoBytes(l2) + " per " + std::to_string(perL2) + " CPUs");
  }
  if (!nLevels)
  {
    CpuCluster c;
    const unsigned cores = (unsigned)sysctlU64("hw.physicalcpu");
    const unsigned threads = (unsigned)sysctlU64("hw.logicalcpu");
    c.cores          = cores;
    c.threadsPerCore = cores ? (threads + cores - 1) / cores : 0;
    c.maxMhz         = (unsigned)(sysctlU64("hw.cpufrequency_max") / 1000000ull);
    if (const uint64_t l1d = sysctlU64("hw.l1dcachesize"))
      c.caches.push_back(cache(CacheLevel::L1d, l1d, 0));
    if (const uint64_t l1i = sysctlU64("hw.l1icachesize"))
      c.caches.push_back(cache(CacheLevel::L1i, l1i, 0));
    if (const uint64_t l2 = sysctlU64("hw.l2cachesize"))
      c.caches.push_back(cache(CacheLevel::L2, l2, 0));
    if (const uint64_t l3 = sysctlU64("hw.l3cachesize"))
      f.caches.push_back(cache(CacheLevel::L3, l3, 0));
    f.clusters.push_back(c);
  }
  f.cores   = (unsigned)sysctlU64("hw.physicalcpu");
  f.threads = (unsigned)sysctlU64("hw.logicalcpu");
  f.sockets = (unsigned)sysctlU64("hw.packages");
  logClusters(host);
}
#endif

// What every platform's facts share: the ISA, the probe's features, the
// matrix engines, CPUID, and the totals where no topology gave them.
static void commonFacts(HostCpu &host)
{
  CpuFacts &f = host.facts;
  f.isa = hostArch();
  if (!f.threads)
    f.threads = host.logicalCores;
  if (!f.cores)
    f.cores = host.physicalCores;

#if defined(XPUPEAK_CPU_X86)
  {
    uint32_t r[4];
    cpuid(0, 0, r);
    if (r[0] >= 1)
    {
      f.cpuidVendor = x86Vendor();
      cpuid(1, 0, r);
      const uint32_t eax = r[0];
      int family = (int)((eax >> 8) & 0xF), model = (int)((eax >> 4) & 0xF);
      if (family == 0xF)
        family += (int)((eax >> 20) & 0xFF);
      if (family == 0x6 || family >= 0xF)
        model += (int)((eax >> 16) & 0xF) << 4;
      f.cpuidFamily   = family;
      f.cpuidModel    = model;
      f.cpuidStepping = (int)(eax & 0xF);
    }
  }
#endif

  // In the vocabulary's order, from the runtime probe: what the running CPU
  // and OS together allow.
  using F = CpuFeature;
  const CpuFeatures &x = cpuFeatures();
  const std::pair<F, bool> has[] = {
      {F::Sse2, x.sse2}, {F::Ssse3, x.ssse3}, {F::Sse4_1, x.sse41}, {F::Sse4_2, x.sse42},
      {F::Avx, x.avx}, {F::Avx2, x.avx2}, {F::Fma, x.fma},
      {F::Avx512f, x.avx512f}, {F::Avx512bw, x.avx512bw}, {F::Avx512vl, x.avx512vl},
      {F::Avx512dq, x.avx512dq}, {F::Avx512Vnni, x.avx512vnni}, {F::Avx512Bf16, x.avx512bf16},
      {F::Avx512Fp16, x.avx512fp16}, {F::AvxVnni, x.avxvnni}, {F::AvxVnniInt8, x.avxvnniint8},
      {F::AvxVnniInt16, x.avxvnniint16}, {F::Avx10, x.avx10}, {F::Avx10_2, x.avx10_2_512},
      {F::AmxTile, x.amx_tile}, {F::AmxInt8, x.amx_int8}, {F::AmxBf16, x.amx_bf16},
      {F::AmxFp16, x.amx_fp16}, {F::AmxFp8, x.amx_fp8}, {F::Vaes, x.vaes},
      {F::Neon, x.neon}, {F::Fp16, x.fp16}, {F::Fhm, x.fp16fml}, {F::Dotprod, x.dotprod},
      {F::Bf16, x.bf16}, {F::I8mm, x.i8mm}, {F::Sve, x.sve}, {F::Sve2, x.sve2},
      {F::Sme, x.sme}, {F::Sme2, x.sme2}, {F::SmeF64f64, x.smeF64F64},
      {F::SmeI16i64, x.smeI16I64}, {F::Fp8dot4, x.fp8dot4},
      {F::Aes, x.aes}, {F::Sha256, x.sha256}, {F::Sha512, x.sha512}, {F::Crc32, x.crc32},
  };
  for (const auto &h : has)
    if (h.second)
      f.features.push_back(toString(h.first));

  // A matrix engine is the CPU's, not a processor of its own: Intel's AMX
  // tiles sit in every core; SME, and Apple's AMX before it, is a unit per
  // cluster, so its all-core rate does not scale with cores.
  auto engine = [&](const char *name, EngineScope scope, EngineReach reach) {
    CpuEngine e;
    e.kind      = toString(EngineKind::Matrix);
    e.name      = name;
    e.scope     = toString(scope);
    e.reachedBy = toString(reach);
    f.engines.push_back(e);
  };
  if (x.amx_tile)
    engine("AMX", EngineScope::Core, EngineReach::Instructions);
  if (x.sme)
    engine(x.sme2 ? "SME2" : "SME", EngineScope::Cluster,
           EngineReach::Instructions);
#if defined(__APPLE__) && defined(__aarch64__)
  else if (appleAmx())
    engine("AMX", EngineScope::Cluster, EngineReach::Library);
#endif
}

// ---------------------------------------------------------------------------
// What the CPU is called.
// ---------------------------------------------------------------------------
#if defined(__APPLE__)
// The chip in the name Metal gives its GPU: "Apple A17 Pro" of "Apple A17 Pro
// GPU".  Empty for a GPU that names none ("Apple Paravirtual device", "Apple
// iOS simulator GPU"): a chip is a letter and its number.
static std::string appleChipOfGpu(const std::string &gpu)
{
  static const std::string maker = "Apple ", unit = " GPU";
  if (gpu.size() < maker.size() + 2 || gpu.compare(0, maker.size(), maker) != 0 ||
      !std::isupper((unsigned char)gpu[maker.size()]) ||
      !std::isdigit((unsigned char)gpu[maker.size() + 1]))
    return {};
  const size_t end = gpu.size() - unit.size();
  return gpu.compare(end, unit.size(), unit) == 0 ? gpu.substr(0, end) : gpu;
}
#endif

std::string hostCpuBrand()
{
#if defined(__APPLE__)
  // The kernel's word for a chip whose device tree does not name it is
  // "Apple processor", which would make one part of every iPhone's.
  const std::string brand = sysctlStr("machdep.cpu.brand_string");
  return brand == "Apple processor" ? appleChipOfGpu(xpupeak::apple::gpuName()) : brand;
#elif defined(_WIN32)
  char buf[256];
  DWORD sz = sizeof(buf);
  if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                   "ProcessorNameString", RRF_RT_REG_SZ, nullptr, buf, &sz) != ERROR_SUCCESS)
    return {};
  return trimmed(buf);
#elif defined(__linux__)
  // A Mac's cores have no names in their MIDRs, and its device tree has the
  // chip's.
  const std::string apple = deviceTreeAppleChip();
  if (!apple.empty())
    return apple;
  // ARM kernels usually have no "model name" at all; Android's often say
  // "Hardware".
  const std::string cpuinfo = readFile("/proc/cpuinfo");
  const std::string name = firstLineValue(cpuinfo, "model name");
  return name.empty() ? firstLineValue(cpuinfo, "Hardware") : name;
#else
  return {};
#endif
}

// The one name of the host CPU: its brand, CPUID's where that is how the OS
// has it, else the cores its MIDRs name, and last a word for the OS that gave
// none.  Under a translator CPUID's comes first, since it is what the x86
// facts beside it describe.
static std::string hostCpuName(const std::string &fromMidrs)
{
  std::string name;
#if defined(XPUPEAK_CPU_X86) && defined(_WIN32)
  name = x86Brand();
#endif
  if (name.empty())
    name = hostCpuBrand();
#if defined(XPUPEAK_CPU_X86) && !defined(_WIN32)
  if (name.empty())
    name = x86Brand();
#endif
  if (name.empty())
    name = fromMidrs;
  if (!name.empty())
    return name;
#if defined(__APPLE__)
  return "Apple CPU";
#elif defined(__linux__)
  return "Linux CPU";
#elif defined(_WIN32)
  return "Windows CPU";
#else
  return "Unknown CPU";
#endif
}

// ---------------------------------------------------------------------------
HostCpu probeHostCpu()
{
  HostCpu host;
  host.logicalCores = std::max(std::thread::hardware_concurrency(), 1u);
  std::string midrName;

#if defined(__APPLE__)
  host.vendor = sysctlStr("machdep.cpu.vendor");
  host.physicalCores = (unsigned)sysctlU64("hw.physicalcpu");
  appleFacts(host);

#elif defined(__linux__)
  const std::string cpuinfo = readFile("/proc/cpuinfo");
  host.vendor = firstLineValue(cpuinfo, "vendor_id");
#if defined(XPUPEAK_CPU_X86)
  if (host.vendor.empty())
    host.vendor = x86Vendor();
#endif
  std::vector<uint64_t> midrs;
#if defined(__aarch64__)
  // ARM machines usually have no "model name"; decode MIDR instead.  The
  // decode also fills the vendor from the implementer byte when cpuinfo had
  // no vendor_id (always the case on ARM), even if the name came from
  // elsewhere.
  midrs = collectMidrs(cpuinfo);
  midrName = armCpuNameFromMidrs(midrs, collectMaxMHz(midrs.size()), host.vendor);
#endif

  // Physical cores: "cpu cores" (per socket) * distinct physical ids.
  {
    int coresPerSocket = std::atoi(firstLineValue(cpuinfo, "cpu cores").c_str());
    int sockets = 0;
    size_t p = 0;
    std::unordered_set<std::string> socket_ids;
    while ((p = cpuinfo.find("physical id", p)) != std::string::npos)
    {
      p += 11;
      socket_ids.insert(cpuinfo.substr(p, cpuinfo.find("\n", p) - p));
    }
    sockets = (int)socket_ids.size();
    host.physicalCores = coresPerSocket > 0 ? (unsigned)(coresPerSocket * (sockets ? sockets : 1)) : 0;
  }
  linuxTopology(host, midrs);

#elif defined(_WIN32)
#if defined(XPUPEAK_CPU_X86)
  host.vendor = x86Vendor();
#endif
  std::vector<uint64_t> midrs;
#if defined(_M_ARM64) || defined(__aarch64__)
  // Decode the per-core MIDRs the kernel exports as "CP 4000": the name is a
  // fallback for when the registry has no marketing string, but the vendor
  // comes from the implementer byte either way (Windows-on-ARM registry
  // entries carry a name like "Cobalt 100" yet no vendor).
  midrs = collectMidrs();
  midrName = armCpuNameFromMidrs(midrs, {}, host.vendor);
#endif
  // Cache + physical core topology via GetLogicalProcessorInformationEx.
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationAll, nullptr, &len);
  if (len)
  {
    std::vector<char> buf(len);
    auto *p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data());
    if (GetLogicalProcessorInformationEx(RelationAll, p, &len))
    {
      char *ptr = buf.data();
      char *end = ptr + len;
      unsigned physical = 0, packages = 0;
      std::vector<WinCache> caches;
      std::vector<WinCore> coreMasks;
      while (ptr < end)
      {
        auto *e = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(ptr);
        if (e->Relationship == RelationProcessorCore)
        {
          physical++;
          if (e->Processor.GroupCount >= 1)
            coreMasks.push_back({e->Processor.GroupMask[0].Group, e->Processor.GroupMask[0].Mask});
        }
        else if (e->Relationship == RelationProcessorPackage)
          packages++;
        else if (e->Relationship == RelationCache)
        {
          const auto &c = e->Cache;
          if (c.Type == CacheInstruction && c.Level == 1)
            caches.push_back({1, (uint64_t)c.CacheSize, c.GroupMask.Group, c.GroupMask.Mask,
                              true, (unsigned)c.LineSize});
          if ((c.Type == CacheData && c.Level <= 3) ||
              (c.Type == CacheUnified && c.Level > 1 && c.Level <= 3))
            caches.push_back({(int)c.Level, (uint64_t)c.CacheSize, c.GroupMask.Group,
                              c.GroupMask.Mask, false, (unsigned)c.LineSize});
        }
        ptr += e->Size;
      }
      host.physicalCores = physical;
      host.facts.sockets = packages;
      windowsTopology(host, caches, coreMasks, midrs);
      // With no topology -- several processor groups -- the instances alone,
      // read by no CPU in particular.
      if (host.cpus.empty())
        for (const WinCache &c : caches)
          if (!c.instruction)
            host.caches.push_back({c.level, c.size, {}});
    }
  }
#endif

  host.name = hostCpuName(midrName);
  if (host.vendor.empty() && host.name.rfind("Apple", 0) == 0)
    host.vendor = "Apple";
  if (!host.physicalCores)
    host.physicalCores = host.logicalCores;
  commonFacts(host);
  return host;
}

} // namespace xpupeak
