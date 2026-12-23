#ifndef XPUPEAK_ONEAPI_PEAK_H
#define XPUPEAK_ONEAPI_PEAK_H

#ifdef ENABLE_ONEAPI

#include <sycl/sycl.hpp>
#include <common/common.h>
#include <common/inventory.h>
#include <common/logger.h>
#include <common/peak.h>
#include <common/reading_id.h>
#include <oneapi/oneapi_backend.h>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

// Shared note for one reading of a vector-width sweep.
static inline const char *oneapiWidthNote(int width)
{
  switch (width)
  {
  case 1:  return "Scalar, one value per work-item.";
  case 2:  return "2-wide vector per work-item.";
  case 4:  return "4-wide vector per work-item.";
  case 8:  return "8-wide vector per work-item.";
  case 16: return "16-wide vector per work-item.";
  default: return "";
  }
}

// Rows of a vector-width sweep, skipped for one reason: each with its dims, and
// its id spelled from them.
static inline void oneapiSkipWidths(logger::TestScope &test, std::initializer_list<int> widths,
                                    ResultStatus status, const std::string &reason)
{
  using xpupeak::Dim;
  for (int w : widths)
    test.skip(xpupeak::readingId({{Dim::Width, w}}, {Dim::Width}), status, reason,
              oneapiWidthNote(w), {{Dim::Width, w}});
}

struct CliOptions;

struct oneapi_device_info_t {
  std::string deviceName;
  std::string vendor;

  DeviceType deviceType = DeviceType::Unknown;

  int      numCUs = 0;            // sycl::info::device::max_compute_units
  size_t   maxWorkGroupSize = 0;
  uint64_t totalGlobalMem = 0;
  // sycl::info::device::global_mem_cache_size -- the last level of cache in
  // front of global memory.  0 when the runtime does not report one.
  uint64_t globalMemCacheSize = 0;
  // sycl::info::device::local_mem_type == local.  `global` means the device has
  // no scratchpad and the runtime carves local memory out of global memory.
  bool localMemDedicated = true;
  int      clockRateMHz = 0;
  uint32_t preferredSubGroupSize = 0;
  std::vector<size_t> subGroupSizes;

  bool fp16Supported = false;
  bool fp64Supported = false;
  bool bf16Supported = false;     // assumed true — all Intel SYCL GPUs have native bf16
  bool xmxSupported = false;      // Xe-cores Matrix eXtensions (Arc / PVC / Battlemage)
};

class OneapiDevice
{
public:
  int deviceIndex = -1;
  sycl::device dev;
  sycl::queue  stream;
  oneapi_device_info_t info;

  OneapiDevice();
  ~OneapiDevice();

  bool init(int devIndex, const sycl::device &d);
  void cleanup();

  // Recreate the in-order queue on the same (default) context.  Used to recover
  // from a poisoned queue: on some runtimes a failed submission leaves the
  // in-order queue in an error state that makes every subsequent launch fail,
  // cascading errors across unrelated benchmarks.  USM allocations bound to the
  // device's default context stay valid across this reset.  Returns success.
  bool resetQueue();
};

// compute_kernel.cpp: how many work-groups a compute test launches, and the rate
// its time comes to.
namespace xpupeak_oneapi {
uint32_t pickComputeBlocks(const oneapi_device_info_t &info,
                           uint32_t blockSize, uint32_t outElemsPerBlock,
                           uint32_t elemSize);
float    computeFlops(uint64_t totalThreads, uint32_t workPerWI, float meanUs);
}

class OneapiPeak : public Peak
{
public:
  OneapiPeak();
  ~OneapiPeak();

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Oneapi;
  Backend backend() const override { return kBackend; }
  int  runAll() override;

  static BackendInventory enumerate();
  // The DPC++ compiler the build used ("DPC++ 2026.2.1"):
  // build.backends[].sdk.
  static std::string buildSdk();

  int runComputeSP(OneapiDevice &dev, benchmark_config_t &cfg);
  int runComputeHP(OneapiDevice &dev, benchmark_config_t &cfg);
  int runComputeDP(OneapiDevice &dev, benchmark_config_t &cfg);
  int runComputeMP(OneapiDevice &dev, benchmark_config_t &cfg);
  int runComputeBF16(OneapiDevice &dev, benchmark_config_t &cfg);
  int runComputeInt32(OneapiDevice &dev, benchmark_config_t &cfg);
  int runJointMatrix(OneapiDevice &dev, benchmark_config_t &cfg);
  int runOnemkl(OneapiDevice &dev, benchmark_config_t &cfg);
  int runGlobalBandwidth(OneapiDevice &dev, benchmark_config_t &cfg);
  int runLocalBandwidth(OneapiDevice &dev, benchmark_config_t &cfg);
  int runImageBandwidth(OneapiDevice &dev, benchmark_config_t &cfg);
  int runTransferBandwidth(OneapiDevice &dev, benchmark_config_t &cfg);

  int runKernelLatency(OneapiDevice &dev, benchmark_config_t &cfg);

  // Timed launcher used by every compute / bandwidth benchmark.  Runs
  // warmups + one probe + `pickIters(...)` timed launches via the supplied
  // submitter, returning the mean dispatch time in microseconds (or a
  // negative value on submission failure).
  using KernelSubmitter = std::function<sycl::event(sycl::queue &)>;
  float runKernel(OneapiDevice &dev,
                  const KernelSubmitter &submit,
                  unsigned int targetTimeUsLocal,
                  unsigned int forcedIters);

  logger::DeviceScope *currentDeviceScope = nullptr;

private:
  bool initialised;
  std::vector<sycl::device> devices;

  bool initRuntime();
};

#endif // ENABLE_ONEAPI
#endif // XPUPEAK_ONEAPI_PEAK_H
