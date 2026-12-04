#ifdef ENABLE_CPU

#include <cpu/cpu_peak.h>
#include <common/common.h>
#include <common/run_document.h>
#include "compute_common.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

using xpupeak::Dim; namespace dim = xpupeak::dim;

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

// Full unroll for the K parallel chase cursors (kept in registers); local
// definition since this file doesn't pull in cpu_simd.h.
#if defined(__clang__)
#define CPU_UNROLL_FULL_LAT _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define CPU_UNROLL_FULL_LAT _Pragma("GCC unroll 32")
#else
#define CPU_UNROLL_FULL_LAT
#endif

// Pointer-chase latency over a cycle of cache-line-spaced nodes.  Each node
// occupies one 64-byte line (16 uint32) and stores the index of the next
// node, so each hop is a dependent load.  With `randomOrder` the cycle is a
// Sattolo shuffle that defeats stride prefetchers (the latency rows); with a
// sequential layout (node i -> i+1) the address stream is a plain 64-byte
// stride, so the stream prefetcher runs ahead of the dependent chain and the
// walk collapses toward L1 latency.  The random-to-linear ratio is how much
// DRAM latency prefetching hides on the EASY case -- it bounds the prefetch
// win; it does not isolate an irregular-pointer (graph) prefetcher, which
// would need a chase whose addresses are predictable only through the data.
// Working set = nLines * 64 bytes, sized per cache level.
static double chaseLatencyNs(uint64_t levelBytes, bool randomOrder = true)
{
  size_t nLines = (size_t)std::max<uint64_t>(levelBytes / 64, 64);
  std::vector<uint32_t> buf(nLines * 16, 0);

  std::vector<uint32_t> order(nLines);
  std::iota(order.begin(), order.end(), 0u);
  if (randomOrder)
  {
    std::mt19937 rng(0xC0FFEE);
    for (size_t i = nLines - 1; i > 0; i--)            // Sattolo: single cycle
    {
      size_t j = rng() % i;
      std::swap(order[i], order[j]);
    }
  }
  for (size_t i = 0; i < nLines; i++)
    buf[(size_t)order[i] * 16] = order[(i + 1) % nLines] * 16;

  using clock = std::chrono::steady_clock;
  auto nsBetween = [](clock::time_point a, clock::time_point b) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
  };

  // Probe to size the timed walk to ~300 ms.
  uint32_t cur = 0;
  uint64_t probe = 1ull << 20;
  auto p0 = clock::now();
  for (uint64_t k = 0; k < probe; k++) cur = buf[cur];
  double nsPer = nsBetween(p0, clock::now()) / (double)probe;
  if (nsPer < 0.1) nsPer = 0.1;

  uint64_t steps = (uint64_t)(300e6 / nsPer);
  steps = std::min<uint64_t>(std::max<uint64_t>(steps, 1ull << 20), 2000000000ull);

  double best = 1e30;
  for (int rep = 0; rep < 3; rep++)
  {
    auto t0 = clock::now();
    for (uint64_t k = 0; k < steps; k++) cur = buf[cur];
    double ns = nsBetween(t0, clock::now()) / (double)steps;
    best = std::min(best, ns);
  }
  volatile uint32_t keep = cur; (void)keep;
  return best;
}

// Memory-level parallelism: K independent dependent-load chains walking the
// same random cycle from staggered start points.  One chain measures pure
// latency (the row above); K chains measure how many misses the core can keep
// in flight -- the effective ns/access at depth K is latency / min(K, MLP).
// The DRAM-latency-to-x32 ratio is the MLP factor (Apple big cores ~16+
// outstanding misses, older x86 ~10), a number neither the latency nor the
// bandwidth test exposes on its own.
template <int K>
static double chaseParallelNs(uint64_t levelBytes)
{
  size_t nLines = (size_t)std::max<uint64_t>(levelBytes / 64, 64);
  std::vector<uint32_t> buf(nLines * 16, 0);

  std::vector<uint32_t> order(nLines);
  std::iota(order.begin(), order.end(), 0u);
  std::mt19937 rng(0xC0FFEE);
  for (size_t i = nLines - 1; i > 0; i--)              // Sattolo: single cycle
  {
    size_t j = rng() % i;
    std::swap(order[i], order[j]);
  }
  for (size_t i = 0; i < nLines; i++)
    buf[(size_t)order[i] * 16] = order[(i + 1) % nLines] * 16;

  // K cursors staggered along the one cycle (order[] IS the cycle sequence),
  // so the chains never converge and each is a real dependent-load chain.
  uint32_t cur[K];
  for (int k = 0; k < K; k++)
    cur[k] = order[(size_t)k * nLines / K] * 16;

  using clock = std::chrono::steady_clock;
  auto nsBetween = [](clock::time_point a, clock::time_point b) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
  };

  auto walk = [&](uint64_t steps) {
    for (uint64_t s = 0; s < steps; s++)
    {
      CPU_UNROLL_FULL_LAT
      for (int k = 0; k < K; k++) cur[k] = buf[cur[k]];
    }
  };

  uint64_t probe = 1ull << 18;
  auto p0 = clock::now();
  walk(probe);
  double nsPerStep = nsBetween(p0, clock::now()) / (double)probe;
  if (nsPerStep < 0.1) nsPerStep = 0.1;

  uint64_t steps = (uint64_t)(300e6 / nsPerStep);
  steps = std::min<uint64_t>(std::max<uint64_t>(steps, 1ull << 18), 2000000000ull);

  double best = 1e30;
  for (int rep = 0; rep < 3; rep++)
  {
    auto t0 = clock::now();
    walk(steps);
    best = std::min(best, nsBetween(t0, clock::now()) / (double)(steps * K));
  }
  uint32_t sink = 0;
  for (int k = 0; k < K; k++) sink ^= cur[k];
  volatile uint32_t keep = sink; (void)keep;
  return best;
}

// TLB / page-walk latency: one node per PAGE across far more pages than any
// L2 TLB holds, but only 64 B touched per page -- the node lines (P x 64 B,
// ~1 MB) stay cache-resident while every hop lands on a new page and misses
// the TLB.  The result is "cache hit + page walk", isolating the walker from
// DRAM latency (the plain DRAM row above mixes both).  Node line offsets are
// scattered within the page so the nodes don't alias to one cache set.
// Resident set = P x pagesize (pages commit on first touch).
static double tlbChaseNs()
{
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  const size_t pageBytes = (size_t)si.dwPageSize;
#else
  long ps = sysconf(_SC_PAGESIZE);
  const size_t pageBytes = ps > 0 ? (size_t)ps : 4096;
#endif
  // 16384 pages = 64 MB span at 4 KB pages / 256 MB at Apple's 16 KB pages;
  // >5x the largest shipping L2 TLB (3072 entries) either way.
  const size_t nPages = 16384;
  const size_t linesPerPage = pageBytes / 64;
  std::vector<uint32_t> buf(nPages * pageBytes / 4, 0);

  std::mt19937 rng(0xC0FFEE);
  std::vector<uint32_t> lineOf(nPages);
  for (size_t p = 0; p < nPages; p++) lineOf[p] = rng() % (uint32_t)linesPerPage;
  auto nodeIdx = [&](size_t p) {
    return (uint32_t)(p * (pageBytes / 4) + (size_t)lineOf[p] * 16);
  };

  std::vector<uint32_t> order(nPages);
  std::iota(order.begin(), order.end(), 0u);
  for (size_t i = nPages - 1; i > 0; i--)              // Sattolo: single cycle
  {
    size_t j = rng() % i;
    std::swap(order[i], order[j]);
  }
  for (size_t i = 0; i < nPages; i++)
    buf[nodeIdx(order[i])] = nodeIdx(order[(i + 1) % nPages]);

  using clock = std::chrono::steady_clock;
  auto nsBetween = [](clock::time_point a, clock::time_point b) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
  };

  uint32_t cur = nodeIdx(0);
  uint64_t probe = 1ull << 20;
  auto p0 = clock::now();
  for (uint64_t k = 0; k < probe; k++) cur = buf[cur];
  double nsPer = nsBetween(p0, clock::now()) / (double)probe;
  if (nsPer < 0.1) nsPer = 0.1;

  uint64_t steps = (uint64_t)(300e6 / nsPer);
  steps = std::min<uint64_t>(std::max<uint64_t>(steps, 1ull << 20), 2000000000ull);

  double best = 1e30;
  for (int rep = 0; rep < 3; rep++)
  {
    auto t0 = clock::now();
    for (uint64_t k = 0; k < steps; k++) cur = buf[cur];
    best = std::min(best, nsBetween(t0, clock::now()) / (double)steps);
  }
  volatile uint32_t keep = cur; (void)keep;
  return best;
}

int CpuPeak::runMemoryLatency(benchmark_config_t &cfg)
{
  (void)cfg;
  logger::TestSpec spec{"s",
      "How long the core waits for one memory read when it has nothing else "
      "to do -- each read's address comes from the previous read, so the "
      "hardware cannot start the next one early.",
      TestShape::Heterogeneous, "memory level"};
  // One thread walks every chase, on the fastest core.
  spec.dims = {{Dim::Scope, dim::Scope::Core}};
  auto test = currentDeviceScope->beginTest(spec);

  // `gap` is why a cache level has no working set (cacheSizeGap): no L3 is a
  // real answer, and a size the OS withheld is not guessed at -- a walk sized
  // for a made-up cache times some other level.
  struct Level { uint64_t bytes; const char *gap; const char *note; dim::Level where; };
  // The DRAM walk must clear every cache, not just the L3: where the last
  // level is the L2 (Apple Silicon, Snapdragon X) there is no L3 to size off.
  // Its 256 MB floor clears any phone's caches where the OS sizes none.
  const uint64_t cacheTotal = info.l1dTotalBytes + info.l2TotalBytes +
                              std::max(info.l3TotalBytes, info.l3CacheBytes);
  const Level levels[] = {
    {std::max<uint64_t>(info.l1dCacheBytes / 2, 8192), cacheSizeGap(info, 1),
     "Reading from the small cache inside the core.", dim::Level::L1},
    {std::max<uint64_t>(info.l2CacheBytes  / 2, 65536), cacheSizeGap(info, 2),
     "Reading from the mid-level cache, after an L1 miss.", dim::Level::L2},
    {std::max<uint64_t>(info.l3CacheBytes / 2, 1u << 20), cacheSizeGap(info, 3),
     "Reading from the last-level cache shared between cores.", dim::Level::L3},
    {std::max<uint64_t>(cacheTotal * 4, 256ull << 20), nullptr,
     "Reading from main memory at random -- the worst case.", dim::Level::Dram},
  };

  // Run on worker 0 -- pinned to the fastest core, whose caches the levels
  // above are sized from.
  std::vector<double> ns(4, -1.0);
  for (int i = 0; i < 4; i++)
  {
    if (levels[i].gap)
      continue;
    const uint64_t bytes = levels[i].bytes;
    pool->run(1, [&, bytes, i](int) { ns[(size_t)i] = chaseLatencyNs(bytes); });
  }

  // Every reading is one thread's (the test's scope), so each is named by
  // where it reads and how: `L2`, `DRAM linear`, `DRAM x8`, `page_stride`.
  const std::vector<Dim> named{Dim::Level, Dim::Pattern, Dim::InFlight};
  auto idOf = [&](const Dims &d) { return cpuReadingId(*this, d, named); };

  for (int i = 0; i < 4; i++)
  {
    const Dims where{{Dim::Level, levels[i].where}};
    if (levels[i].gap)
      test.skip(idOf(where), ResultStatus::Unsupported, levels[i].gap, levels[i].note, where);
    else if (ns[(size_t)i] > 0)
      test.emit(idOf(where), (float)(ns[(size_t)i] * 1e-9), levels[i].note, where);
    else
      test.skip(idOf(where), ResultStatus::Error, "latency walk failed", levels[i].note, where);
  }

  // Prefetch-assisted chase: the same DRAM-sized dependent-load walk with the
  // nodes laid out sequentially.  DRAM / (DRAM linear) is the upper bound on
  // what prefetching hides -- the best case for the hardware, against the
  // random row's worst case.
  {
    double nsLin = -1.0;
    const uint64_t dramB = levels[3].bytes;
    pool->run(1, [&](int) { nsLin = chaseLatencyNs(dramB, /*randomOrder=*/false); });
    const char *note = "Main memory again, but read in address order, so the "
                       "hardware can fetch ahead -- the best case DRAM gets.";
    const Dims linear{{Dim::Level, dim::Level::Dram}, {Dim::Pattern, dim::Pattern::Linear}};
    if (nsLin > 0) test.emit(idOf(linear), (float)(nsLin * 1e-9), note, linear);
    else           test.skip(idOf(linear), ResultStatus::Error, "latency walk failed", note,
                             linear);
  }

  // Memory-level parallelism: effective ns/access over the DRAM working set
  // at depth 8 and 32.  DRAM / (DRAM x32) is the MLP factor (outstanding
  // misses the core sustains) -- see chaseParallelNs.
  const uint64_t dramBytes = levels[3].bytes;
  double ns8 = -1.0, ns32 = -1.0, nsTlb = -1.0;
  pool->run(1, [&](int) { ns8 = chaseParallelNs<8>(dramBytes); });
  pool->run(1, [&](int) { ns32 = chaseParallelNs<32>(dramBytes); });
  const char *note8 = "Eight independent chases at once: the reads overlap "
                      "instead of waiting in turn, so each costs less.";
  const char *note32 = "Thirty-two chases at once -- deep enough that the core "
                       "runs out of room for further overlap, so the cost per "
                       "read stops falling.";
  const Dims x8{{Dim::Level, dim::Level::Dram}, {Dim::InFlight, 8}};
  const Dims x32{{Dim::Level, dim::Level::Dram}, {Dim::InFlight, 32}};
  if (ns8 > 0)  test.emit(idOf(x8),  (float)(ns8 * 1e-9), note8, x8);
  else          test.skip(idOf(x8),  ResultStatus::Error, "latency walk failed", note8, x8);
  if (ns32 > 0) test.emit(idOf(x32), (float)(ns32 * 1e-9), note32, x32);
  else          test.skip(idOf(x32), ResultStatus::Error, "latency walk failed", note32, x32);

  // TLB miss / page-walk: cache-resident nodes, one per page, across more
  // pages than any L2 TLB -- "cache hit + page walk" (vs the DRAM row, which
  // is "DRAM + page walk"); pointer-heavy object graphs see this cost.
  pool->run(1, [&](int) { nsTlb = tlbChaseNs(); });
  const char *noteTlb = "The address-translation cost on its own: the data is "
                        "cached, but every read lands on a different page.";
  // No level: the nodes sit in whichever cache holds a megabyte.
  const Dims pages{{Dim::Pattern, dim::Pattern::PageStride}};
  if (nsTlb > 0) test.emit(idOf(pages), (float)(nsTlb * 1e-9), noteTlb, pages);
  else           test.skip(idOf(pages), ResultStatus::Error, "latency walk failed", noteTlb,
                           pages);
  return 0;
}

#endif // ENABLE_CPU
