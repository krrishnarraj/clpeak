#ifdef ENABLE_ONEAPI

#include <oneapi/oneapi_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <sycl/sycl.hpp>
#include <chrono>

using xpupeak::Dim; namespace dim = xpupeak::dim;

// H2D / D2H peak via queue.memcpy with pinned (USM host) staging buffer.
// Equivalent to hipMemcpyAsync between pinned host and device memory in the
// ROCm backend.

int OneapiPeak::runTransferBandwidth(OneapiDevice &dev, benchmark_config_t &cfg)
{
  const uint64_t bytes = cfg.transferBWMaxSize ? cfg.transferBWMaxSize : (1ull << 27);
  unsigned int forced = forceIters ? specifiedIters : 0;

  logger::TestSpec spec{"bps",
                        "Copy bandwidth between host and device memory.  Both rows use pinned "
                        "host memory.",
                        TestShape::Heterogeneous, "direction"};
  // Both rows use pinned host memory; each says which way it went.
  spec.dims = {{Dim::Memory, dim::Memory::Pinned}};
  auto test = currentDeviceScope->beginTest(spec);

  const char *h2dNote = "Host to device.";
  const char *d2hNote = "Device to host.";
  const Dims h2dDims = {{Dim::Direction, dim::Direction::H2d}};
  const Dims d2hDims = {{Dim::Direction, dim::Direction::D2h}};
  // The test holds `memory: pinned`, so each id is its direction.
  const std::string h2dId = xpupeak::readingId(h2dDims, {Dim::Direction});
  const std::string d2hId = xpupeak::readingId(d2hDims, {Dim::Direction});

  void *dBuf    = sycl::malloc_device(bytes, dev.stream);
  void *hPinned = sycl::malloc_host(bytes, dev.stream);
  if (!dBuf || !hPinned)
  {
    test.skip(h2dId, ResultStatus::Error, "Failed to allocate buffers", h2dNote, h2dDims);
    test.skip(d2hId, ResultStatus::Error, "Failed to allocate buffers", d2hNote, d2hDims);
    if (dBuf)    sycl::free(dBuf, dev.stream);
    if (hPinned) sycl::free(hPinned, dev.stream);
    return -1;
  }

  populate((float *)hPinned, bytes / sizeof(float));

  auto timeXfer = [&](bool h2d) -> float
  {
    auto runBatch = [&](unsigned int n) -> float {
      try
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (unsigned i = 0; i < n; i++)
        {
          dev.stream.memcpy(h2d ? dBuf : hPinned,
                            h2d ? hPinned : dBuf,
                            bytes);
        }
        dev.stream.wait_and_throw();
        auto t1 = std::chrono::high_resolution_clock::now();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        return (float)((double)ns / 1000.0);
      }
      catch (const sycl::exception &e)
      {
        XPUPEAK_VLOG("SYCL transfer batch failed: %s\n", e.what());
        return -1.0f;
      }
    };

    try
    {
      for (unsigned w = 0; w < warmupCount; w++)
        dev.stream.memcpy(h2d ? dBuf : hPinned, h2d ? hPinned : dBuf, bytes);
      dev.stream.wait_and_throw();
    }
    catch (const sycl::exception &e)
    {
      XPUPEAK_VLOG("SYCL transfer warmup failed: %s\n", e.what());
      return -1.0f;
    }

    float probeUs = runBatch(1);
    if (probeUs <= 0.0f) return -1.0f;
    unsigned int iters = pickIters((double)probeUs, cfg.targetTimeUs, forced);
    float totalUs = runBatch(iters);
    return totalUs > 0.0f ? totalUs / iters : -1.0f;
  };

  float usH2D = timeXfer(true);
  if (usH2D > 0.0f) test.emit(h2dId, (float)bytes / usH2D * 1e6f, h2dNote, h2dDims);
  else              test.skip(h2dId, ResultStatus::Error, "transfer failed", h2dNote,
                              h2dDims);

  float usD2H = timeXfer(false);
  if (usD2H > 0.0f) test.emit(d2hId, (float)bytes / usD2H * 1e6f, d2hNote, d2hDims);
  else              test.skip(d2hId, ResultStatus::Error, "transfer failed", d2hNote,
                              d2hDims);

  sycl::free(hPinned, dev.stream);
  sycl::free(dBuf,    dev.stream);
  return 0;
}

#endif // ENABLE_ONEAPI
