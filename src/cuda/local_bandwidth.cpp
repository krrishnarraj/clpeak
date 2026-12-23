#ifdef ENABLE_CUDA

#include "cuda_peak.h"
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim;

int CudaPeak::runLocalBandwidth(CudaDevice &dev, benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(
    {"bps",
     "Bandwidth of shared memory, the on-chip scratchpad a block shares.",
     TestShape::Homogeneous, "vector width"});

  const uint32_t blockSize = 256;
  uint64_t globalThreads = targetGlobalThreads((uint32_t)dev.info.numSMs);
  uint32_t numBlocks = (uint32_t)(globalThreads / blockSize);

  CUdeviceptr outBuf = 0;
  if (cuMemAlloc(&outBuf, globalThreads * sizeof(float)) != CUDA_SUCCESS)
  {
    for (uint32_t width : {1u, 2u, 4u})
      test.skip(xpupeak::readingId({{Dim::Width, width}}, {Dim::Width}), ResultStatus::Error,
                "Buffer alloc failed", cudaWidthNote(width), {{Dim::Width, width}});
    return -1;
  }

  struct V
  {
    const char *kname;
    uint32_t width;
  };
  const V vs[] = {
      {"local_bandwidth_v1", 1},
      {"local_bandwidth_v2", 2},
      {"local_bandwidth_v4", 4},
  };
  for (const auto &v : vs)
  {
    // Each width's id is its dims' words (`x4`).
    const std::string key = xpupeak::readingId({{Dim::Width, v.width}}, {Dim::Width});
    CudaKernel k = dev.getKernel(cuda_kernels::local_bandwidth, v.kname);
    if (!k)
    {
      test.skip(key, k.status, k.reason, cudaWidthNote(v.width), {{Dim::Width, v.width}});
      continue;
    }
    void *args[1] = {&outBuf};
    float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      test.skip(key, ResultStatus::Error, "kernel launch failed",
                cudaWidthNote(v.width), {{Dim::Width, v.width}});
      continue;
    }
    uint64_t bytes = (uint64_t)LMEM_REPS * 2 * v.width * sizeof(float) * globalThreads;
    float bps = (float)bytes / us * 1e6f;
    test.emit(key, bps, cudaWidthNote(v.width), {{Dim::Width, v.width}});
  }

  cuMemFree(outBuf);
  return 0;
}

// ---------------------------------------------------------------------------
// Image (texture) bandwidth (CUDA -- cudaTextureObject_t via driver API)
// ---------------------------------------------------------------------------


#endif // ENABLE_CUDA
