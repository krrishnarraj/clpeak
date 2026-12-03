#include <common/calibration.h>
#include <algorithm>

// The global-bandwidth working set has to be big enough that re-reading it
// misses the device's last-level cache.  Every backend warms the buffer up and
// then re-reads that same buffer for the whole timed phase, so whatever stays
// cache-resident is counted as memory traffic it never was: a Ryzen 7 5700X3D
// (96 MB of V-Cache) reads 70-99 GBPS through a 128 MB working set, twice the
// 47.6 GBPS its dual-channel DDR4-3600 actually delivers.  Eight times
// the cache leaves the residual hit rate in the low percent.  The ceiling is
// only a guard against a driver reporting nonsense: the working set reaches it
// solely on a device reporting half a gigabyte of cache, which is a machine
// with the memory to spare, and each backend still clamps to its own allocation
// budget (maxAllocSize / 2, totalGlobalMem / 4) underneath.
static const uint64_t GLOBAL_BW_CACHE_ESCAPE     = 8;
static const uint64_t GLOBAL_BW_MAX_WORKING_SET  = 4ULL << 30;

// Fraction of a discrete device's own memory to use when the reported cache
// size is missing or known to be incomplete.  Two APIs need it.  AMD's MALL /
// Infinity Cache sits in front of memory but is excluded from what HIP and
// OpenCL report as the cache -- 96 MB on an RX 7900 XTX, 256 MB on MI300X --
// so the reported figure escapes an L2 that was never the last level, and the
// working set falls back to the 512 MB floor: twice the MALL on MI300X, not
// eight times it.  Vulkan has no cache query at all and would sit on that same
// floor everywhere.  Board memory is the one number both APIs do report, and
// across current discrete parts the last level runs about 1/256 of it, so
// memory/32 reproduces the 8x escape -- on an RTX 5090 (128 MB L2, 32 GB) the
// two rules agree on 1 GB exactly.  It is a proxy, not a measurement: it only
// ever raises the working set, and the ceiling below still caps it.
static const uint64_t GLOBAL_BW_MEM_FRACTION     = 32;

benchmark_config_t benchmark_config_t::forDevice(DeviceType type,
                                                 uint64_t lastLevelCacheBytes,
                                                 uint64_t dedicatedMemBytes)
{
    benchmark_config_t cfg;
    if (type == DeviceType::Cpu) {
        // 512 MB, same as the GPU default: a CPU device's "global memory" is
        // system DRAM sitting behind an LLC that is routinely 32-128 MB, which
        // 128 MB does not clear.  It is only the fallback for a runtime that
        // reports no cache size -- the escape rule below is what sizes this on
        // a device that does.
        cfg.globalBWMaxSize   = 1 << 29;
        cfg.computeWgsPerCU   = 512;
        cfg.computeDPWgsPerCU = 256;
        cfg.transferBWMaxSize = 1 << 27;
    } else {  // Gpu / Accelerator
        cfg.globalBWMaxSize   = 1 << 29;
        cfg.computeWgsPerCU   = 2048;
        cfg.computeDPWgsPerCU = 512;
        cfg.transferBWMaxSize = 1 << 29;
    }

    uint64_t escape = std::max(lastLevelCacheBytes * GLOBAL_BW_CACHE_ESCAPE,
                               dedicatedMemBytes / GLOBAL_BW_MEM_FRACTION);
    if (escape) {
        if (escape > GLOBAL_BW_MAX_WORKING_SET)
            escape = GLOBAL_BW_MAX_WORKING_SET;
        if (escape > cfg.globalBWMaxSize)
            cfg.globalBWMaxSize = escape;
    }

    cfg.targetTimeUs       = DEFAULT_TARGET_TIME_US;
    cfg.kernelLatencyIters = 2000;
    return cfg;
}

unsigned int pickIters(double per_iter_us, unsigned int target_us,
                       unsigned int forced, unsigned int max_iters)
{
  if (forced) return forced;
  if (target_us == 0) target_us = 5000000; // the vendor GEMM tests' 5 s budget
  if (per_iter_us < 1.0) per_iter_us = 1.0;
  double want = (double)target_us / per_iter_us;
  if (want < 1.0)               want = 1.0;
  if (want > (double)max_iters) want = (double)max_iters;
  return (unsigned int)want;
}
