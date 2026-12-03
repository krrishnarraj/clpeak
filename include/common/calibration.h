#ifndef XPUPEAK_CALIBRATION_H
#define XPUPEAK_CALIBRATION_H

// How long a test may run and how big its working set is: the default time
// budgets, pickIters() -- the timed batch sized to a budget -- and the
// per-device knobs every backend reads (benchmark_config_t).

#include <cstdint>
#include <common/benchmark_enums.h>

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

// Default --max-time-gpu budget (microseconds): how long a GPU backend may
// keep a GPU busy in one go.  Every GPU backend sizes a test's timed batch
// to it -- Vulkan records that batch as a single submission.  A driver
// resets a GPU that one submission holds too long: Windows' TDR and older
// Qualcomm kernel drivers allow 2 s, and a Galaxy S24's Adreno 750 ran a
// 0.93 s submission and was reset 2.8 s into a 7.4 s one, so its limit lies
// between those.  500 ms is well under both, and past the M1's clock ramp
// (220-440 ms), so the batch is timed at steady clocks.  The ML runtimes on a
// GPU have their own budget (DEFAULT_ML_GPU_TARGET_TIME_US).  This is the
// single source of truth -- CliOptions, benchmark_config_t::forDevice, and
// the backend constructors all read it.  Keep the "500 ms" mention in the
// --help text in src/common/options.cpp in sync.
static const unsigned int DEFAULT_TARGET_TIME_US = 500000;

// Default --max-time-ml-gpu budget (microseconds): the longest one run of an
// ML runtime's graph on a GPU may be predicted to take (gpuRunCapUs).  The
// ONNX Runtime, LiteRT and Core ML backends size no batch to it: a run is
// the whole graph, and the cap can only end a ladder before a size whose one
// run would take longer.  So it sits above the GPU backends' 500 ms, which
// would stop the ladders short of the sizes a GPU peaks at, and under TDR's
// 2 s and the 2.8 s the S24 was reset at -- though above the 0.93 s it was
// seen to survive.  Keep the "1000 ms" mention in the --help text in
// src/common/options.cpp in sync.
static const unsigned int DEFAULT_ML_GPU_TARGET_TIME_US = 1000000;

// The native CPU backend has no GPU watchdog to dodge, and its per-test timed
// phases complete much faster, so a longer budget steadies the numbers against
// turbo / scheduler jitter.  Selectable separately via --max-time-cpu.
static const unsigned int DEFAULT_CPU_TARGET_TIME_US = 2000000;  // 2000 ms

// Pick an iteration count from a measured per-iter time and a per-test
// time budget.  Used by every backend's runKernel/runDispatches helper to
// size the timed batch so it lands at ~target_us regardless of device
// speed (avoids GPU watchdog hits on slow paths and clock-ramp
// under-measurement on fast paths).
//
//   per_iter_us  measured time per dispatch from a calibration run
//   target_us    per-test budget (cfg.targetTimeUs); 0 => a 5 s budget,
//                the one the vendor GEMM tests pass
//   forced       if non-zero, short-circuit and return this value (the
//                user passed --iters)
//
// Result is clamped to [1, max_iters].  max_iters defaults to 10000 so a single
// dispatch/copy can be used when one iteration already exceeds the target
// budget, while still bounding command-buffer / event-pool size on the GPU
// backends' fast paths.  The CPU backend has no such per-dispatch limit and
// passes a much larger cap so a cheap kernel actually fills its time budget
// instead of stopping at 10000 iterations.
unsigned int pickIters(double per_iter_us, unsigned int target_us,
                       unsigned int forced, unsigned int max_iters = 10000);

// ---------------------------------------------------------------------------
// Per-device benchmark tuning knobs
// ---------------------------------------------------------------------------

struct benchmark_config_t {
  uint64_t globalBWMaxSize;
  unsigned int computeWgsPerCU;
  unsigned int computeDPWgsPerCU;
  unsigned int targetTimeUs;          // per-test budget for the timed phase
  unsigned int kernelLatencyIters;    // separately-submitted dispatch count
  uint64_t transferBWMaxSize;

  // `lastLevelCacheBytes` is the device's last-level cache -- OpenCL's
  // CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, CUDA/HIP's L2 size, SYCL's
  // global_mem_cache_size.  Pass 0 when the API has no such query (Vulkan,
  // Metal) or the driver leaves it unset.
  //
  // `dedicatedMemBytes` is a stand-in for the cache levels no API reports, and
  // is used only when it asks for a larger working set than the reported cache
  // does.  Pass it ONLY for memory that is the device's own: on an iGPU or a
  // unified-memory part it is system RAM and the ratio forDevice() applies is
  // meaningless.  Both can only grow globalBWMaxSize, never shrink it.  See
  // forDevice() for why the working set has to outgrow the cache at all.
  static benchmark_config_t forDevice(DeviceType type,
                                      uint64_t lastLevelCacheBytes = 0,
                                      uint64_t dedicatedMemBytes = 0);
};

#endif  // XPUPEAK_CALIBRATION_H
