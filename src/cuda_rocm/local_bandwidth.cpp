#include "gpu_api.h"
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim;

int GpuPeak::runLocalBandwidth(GpuDevice &dev, benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(
    {"bps",
     std::string("Bandwidth of ") + gpu::kLocalMemory + ", the on-chip scratchpad a block shares.",
     TestShape::Homogeneous, "vector width"});

  struct Variant
  {
    const char *kernelName;
    uint32_t width;
    Dims dims() const { return {{Dim::Width, width}}; }
    // Each width's id is its dims' words (`x4`).
    std::string id() const { return xpupeak::readingId(dims(), {Dim::Width}); }
  };
  static const Variant variants[] = {
      {"local_bandwidth_v1", 1},
      {"local_bandwidth_v2", 2},
      {"local_bandwidth_v4", 4},
  };

  const uint32_t blockSize = 256;
  const uint64_t globalThreads = targetGlobalThreads(gpu::computeUnits(dev));
  const uint32_t numBlocks = (uint32_t)(globalThreads / blockSize);

  gpu::Buffer out(globalThreads * sizeof(float));
  if (!out)
  {
    for (const auto &v : variants)
      test.skip(v.id(), ResultStatus::Error, "Buffer alloc failed",
                gpu::widthNote(v.width), v.dims());
    return -1;
  }

  for (const auto &v : variants)
  {
    GpuKernel k = dev.getKernel(gpu_kernels::local_bandwidth, v.kernelName);
    if (!k)
    {
      test.skip(v.id(), k.status, k.reason, gpu::widthNote(v.width), v.dims());
      continue;
    }
    void *args[1] = {&out.ptr};
    float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      test.skip(v.id(), ResultStatus::Error, "kernel launch failed",
                gpu::widthNote(v.width), v.dims());
      continue;
    }
    uint64_t bytes = (uint64_t)LMEM_REPS * 2 * v.width * sizeof(float) * globalThreads;
    test.emit(v.id(), (float)bytes / us * 1e6f, gpu::widthNote(v.width), v.dims());
  }
  return 0;
}
