#include "gpu_api.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <algorithm>
#include <memory>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int GpuPeak::runGlobalBandwidth(GpuDevice &dev, benchmark_config_t &cfg)
{
  const uint32_t blockSize = 256;
  const uint64_t itemsPerBlock = blockSize * FETCH_PER_WI;

  // A quarter of the memory at most: input, output and a margin.
  const uint64_t maxItems = std::min<uint64_t>(dev.info.totalGlobalMem / 4, cfg.globalBWMaxSize) /
                            sizeof(float);
  const uint64_t numItems = maxItems / itemsPerBlock * itemsPerBlock;

  // Opened before the sizing diagnostic below, so that line lands under
  // this test's header rather than under the previous test's readings.
  logger::TestSpec spec{"bps",
                        "Read bandwidth from GPU memory, over a buffer too large to cache.",
                        TestShape::Homogeneous, "vector width"};
  // Only the bytes read are counted: the CPU backend's read row is the same
  // measurement, which `op` is what tells apart from its copy and triad.
  spec.dims = {{Dim::Op, dim::Op::Read}};
  auto test = currentDeviceScope->beginTest(spec);

  // The one number that decides whether this test measured memory or cache:
  // the timed phase re-reads the same buffer, so a working set that fits behind
  // the last-level cache reports the cache.  benchmark_config_t::forDevice sizes
  // globalBWMaxSize to clear it; print both so an implausible reading can be
  // checked against them without a rebuild.
  XPUPEAK_VLOG("global-memory-bandwidth: working set %llu MB, device cache %llu MB%s, "
               "board memory %llu MB\n",
               (unsigned long long)(numItems * sizeof(float) >> 20),
               (unsigned long long)(dev.info.l2CacheSize >> 20), gpu::kCacheNote,
               (unsigned long long)(dev.info.totalGlobalMem >> 20));

  // Each variant takes input typed as floatN* so element index strides by
  // V floats per iteration -- matching the OpenCL backend.
  struct Variant
  {
    const char *kernelName;
    uint32_t width;
    Dims dims() const { return {{Dim::Width, width}}; }
    // Each width's id is its dims' words (`x4`).
    std::string id() const { return xpupeak::readingId(dims(), {Dim::Width}); }
  };
  static const Variant variants[] = {
      {"global_bandwidth_v1", 1},
      {"global_bandwidth_v2", 2},
      {"global_bandwidth_v4", 4},
  };
  auto failed = [&](const char *reason) {
    for (const auto &v : variants)
      test.skip(v.id(), ResultStatus::Error, reason, gpu::widthNote(v.width), v.dims());
    return -1;
  };

  gpu::Buffer in(numItems * sizeof(float));
  gpu::Buffer out(numItems * sizeof(float));
  if (!in || !out)
    return failed("Failed to allocate buffers");
  {
    // Pseudo-random, to defeat hardware memory compression.
    std::unique_ptr<float[]> host(new float[numItems]);
    populate(host.get(), numItems);
    if (gpu::upload(in, host.get(), numItems * sizeof(float)) != gpu::kOk)
      return failed("Failed to upload input buffer");
  }

  for (const auto &v : variants)
  {
    GpuKernel k = dev.getKernel(gpu_kernels::global_bandwidth, v.kernelName);
    if (!k)
    {
      test.skip(v.id(), k.status, k.reason, gpu::widthNote(v.width), v.dims());
      continue;
    }

    // Fewer blocks for a wider vector, so that every variant reads the buffer once.
    const uint32_t blocks = (uint32_t)std::max<uint64_t>(numItems / itemsPerBlock / v.width, 1);

    void *args[2] = {&in.ptr, &out.ptr};
    float us = runKernel(dev, k.fn, blocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      test.skip(v.id(), ResultStatus::Error, "kernel launch failed",
                gpu::widthNote(v.width), v.dims());
      continue;
    }
    double bytes = (double)blocks * blockSize * FETCH_PER_WI * v.width * sizeof(float);
    test.emit(v.id(), (float)(bytes / us * 1e6), gpu::widthNote(v.width), v.dims());
  }
  return 0;
}
