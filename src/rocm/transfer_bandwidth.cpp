#ifdef ENABLE_ROCM

#include <rocm/rocm_peak.h>
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int RocmPeak::runTransferBandwidth(RocmDevice &dev, benchmark_config_t &cfg)
{
  const uint64_t bytes = cfg.transferBWMaxSize ? cfg.transferBWMaxSize : (1ull << 27);
  unsigned int forced = forceIters ? specifiedIters : 0;

  logger::TestSpec spec =
    {"bps",
     "Copy bandwidth between host and GPU memory, over PCIe on a discrete card.  "
     "Both rows use pinned host memory.",
     TestShape::Heterogeneous, "direction"};
  // Both rows use pinned host memory; each says which way it went.
  spec.dims = {{Dim::Memory, dim::Memory::Pinned}};
  auto test = currentDeviceScope->beginTest(spec);

  const char *h2dNote = "Host to GPU.";
  const char *d2hNote = "GPU to host.";
  const Dims h2dDims = {{Dim::Direction, dim::Direction::H2d}};
  const Dims d2hDims = {{Dim::Direction, dim::Direction::D2h}};
  // The test holds `memory: pinned`, so each id is its direction.
  const std::string h2dId = xpupeak::readingId(h2dDims, {Dim::Direction});
  const std::string d2hId = xpupeak::readingId(d2hDims, {Dim::Direction});

  void *dBuf = nullptr;
  if (hipMalloc(&dBuf, bytes) != hipSuccess)
  {
    test.skip(h2dId, ResultStatus::Error, "Failed to allocate device buffer", h2dNote,
              h2dDims);
    test.skip(d2hId, ResultStatus::Error, "Failed to allocate device buffer", d2hNote,
              d2hDims);
    return -1;
  }
  void *hPinned = nullptr;
  if (hipHostMalloc(&hPinned, bytes) != hipSuccess)
  {
    (void)hipFree(dBuf);
    test.skip(h2dId, ResultStatus::Error, "Failed to allocate pinned host buffer", h2dNote,
              h2dDims);
    test.skip(d2hId, ResultStatus::Error, "Failed to allocate pinned host buffer", d2hNote,
              d2hDims);
    return -1;
  }

  populate((float *)hPinned, bytes / sizeof(float));

  auto timeXfer = [&](bool h2d) -> float
  {
    hipEvent_t s = nullptr, e = nullptr;
    (void)hipEventCreate(&s);
    (void)hipEventCreate(&e);

    auto runBatch = [&](unsigned int n) -> float {
      (void)hipEventRecord(s, dev.stream);
      hipError_t status = hipSuccess;
      for (unsigned i = 0; i < n; i++)
      {
        status = hipMemcpyAsync(h2d ? dBuf : hPinned,
                                h2d ? hPinned : dBuf,
                                bytes,
                                h2d ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost,
                                dev.stream);
        if (status != hipSuccess)
          break;
      }
      if (status != hipSuccess)
        return -1.0f;
      (void)hipEventRecord(e, dev.stream);
      if (hipEventSynchronize(e) != hipSuccess)
        return -1.0f;
      float ms = 0.0f;
      (void)hipEventElapsedTime(&ms, s, e);
      return ms * 1000.0f;
    };

    for (unsigned w = 0; w < warmupCount; w++)
    {
      (void)hipMemcpyAsync(h2d ? dBuf : hPinned,
                           h2d ? hPinned : dBuf,
                           bytes,
                           h2d ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost,
                           dev.stream);
      (void)hipStreamSynchronize(dev.stream);
    }

    float probeUs = runBatch(1);
    if (probeUs <= 0.0f)
    {
      (void)hipEventDestroy(s);
      (void)hipEventDestroy(e);
      return -1.0f;
    }
    unsigned int iters = pickIters((double)probeUs, cfg.targetTimeUs, forced);
    float totalUs = runBatch(iters);

    (void)hipEventDestroy(s);
    (void)hipEventDestroy(e);
    return totalUs > 0.0f ? totalUs / iters : -1.0f;
  };

  float usH2D = timeXfer(true);
  if (usH2D > 0.0f)
    test.emit(h2dId, (float)bytes / usH2D * 1e6f, h2dNote, h2dDims);
  else
    test.skip(h2dId, ResultStatus::Error, "transfer failed", h2dNote, h2dDims);

  float usD2H = timeXfer(false);
  if (usD2H > 0.0f)
    test.emit(d2hId, (float)bytes / usD2H * 1e6f, d2hNote, d2hDims);
  else
    test.skip(d2hId, ResultStatus::Error, "transfer failed", d2hNote, d2hDims);

  (void)hipHostFree(hPinned);
  (void)hipFree(dBuf);
  return 0;
}

#endif // ENABLE_ROCM
