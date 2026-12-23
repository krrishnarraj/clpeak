#ifdef ENABLE_CUDA

#include "cuda_peak.h"
#include <common/reading_id.h>
#include <memory>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Shared compute-peak driver.  Mirrors vkPeak::runComputeKernel in spirit:
// allocate a single device-local output buffer and dispatch each variant of
// the same kernel against it, loading each from its embedded fatbin.
// ---------------------------------------------------------------------------

int CudaPeak::runComputeKernel(CudaDevice &dev, benchmark_config_t &cfg,
                               const cuda_compute_desc_t &d)
{
  std::unique_ptr<logger::TestScope> ownTest;
  if (!d.scope)
  {
    logger::TestSpec spec{d.unit,
                          d.description ? d.description : "",
                          d.shape, d.axis ? d.axis : ""};
    spec.dims     = d.dims;
    spec.revision = d.revision;
    ownTest.reset(new logger::TestScope(currentDeviceScope->beginTest(spec)));
  }
  logger::TestScope &test = d.scope ? *d.scope : *ownTest;

  struct Variant
  {
    std::string label;
    const char *kernelName;
    const cuda_kernels::Blob *blob;
    const char *description;
    Dims dims;
  };
  // A row's id is its own dims' words: a vector width or a chain count
  // (`x4`), a tensor-core row's data type, accumulator and sparsity
  // (`fp8_e4m3 acc_fp16 2:4`), and its tile where the desc says so.
  using xpupeak::Dim;
  auto idOf = [&](const Dims &dims, bool namesTile) {
    std::vector<Dim> keys = {Dim::Dtype, Dim::Acc, Dim::Sparsity, Dim::Width, Dim::Chains};
    if (namesTile)
      keys.push_back(Dim::Tile);
    return xpupeak::readingId(dims, keys, openFamily());
  };
  std::vector<Variant> variants;
  if (d.variants && d.numVariants > 0)
    for (uint32_t i = 0; i < d.numVariants; i++)
      variants.push_back({idOf(d.variants[i].dims, false), d.variants[i].kernelName,
                          d.variants[i].blob, d.variants[i].description,
                          d.variants[i].dims});
  else
    // Single-variant tests: one reading, documented by d.metricDescription.
    // The tensor-core tests use this path once per data type, all into the
    // same test.
    variants.push_back({idOf(d.metricDims, d.metricNamesTile), d.kernelName, d.blob,
                        d.metricDescription, d.metricDims});

  auto note = [](const char *text) { return text ? std::string(text) : std::string(); };

  // Unit override for the single-variant path: an integer member of an
  // otherwise floating-point family carries its own.  The reading's dims
  // ride on every path, skips included.
  auto emitOpts = [&](const Variant &v) {
    logger::EmitOptions o;
    o.description = note(v.description);
    if (d.metricUnit) o.unit = d.metricUnit;
    o.dims = v.dims;
    return o;
  };

  if (d.skip)
  {
    for (const auto &v : variants)
      test.skip(v.label, ResultStatus::Unsupported,
                d.skipMsg ? d.skipMsg : "Skipped", emitOpts(v));
    return 0;
  }

  // Scale to numSMs so high-SM parts (H100, B200, …) don't get under-saturated;
  // floor at 32M preserves behavior on small dev cards.  Clamp by VRAM below.
  const uint32_t blockSize = d.blockSize ? d.blockSize : 256;
  const uint32_t outPerBlock = d.outElemsPerBlock ? d.outElemsPerBlock : blockSize;
  uint64_t globalThreads = targetGlobalThreads((uint32_t)dev.info.numSMs);
  uint64_t bytesPerBlock = (uint64_t)outPerBlock * d.elemSize;
  uint64_t maxBlocks = dev.info.totalGlobalMem / 4 / bytesPerBlock; // cap at 1/4 VRAM
  uint64_t wantBlocks = globalThreads / blockSize;
  uint64_t pickBlocks = (wantBlocks < maxBlocks) ? wantBlocks : maxBlocks;
  uint32_t numBlocks = (uint32_t)pickBlocks;
  uint64_t bufferBytes = (uint64_t)numBlocks * bytesPerBlock;

  CUdeviceptr outputBuf = 0;
  if (cuMemAlloc(&outputBuf, bufferBytes) != CUDA_SUCCESS)
  {
    for (const auto &v : variants)
      test.skip(v.label, ResultStatus::Error, "Failed to allocate output buffer",
                emitOpts(v));
    return -1;
  }

  for (const auto &v : variants)
  {
    CudaKernel k = dev.getKernel(*v.blob, v.kernelName);
    if (!k)
    {
      test.skip(v.label, k.status, k.reason, emitOpts(v));
      continue;
    }

    void *args[2];
    args[0] = &outputBuf;
    args[1] = const_cast<void *>(d.scalarArg);

    float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      test.skip(v.label, ResultStatus::Error, "kernel launch failed", emitOpts(v));
      continue;
    }
    uint64_t totalThreads = (uint64_t)numBlocks * blockSize;
    float value = (float)((double)totalThreads * (double)d.workPerWI * 1e6 / us);

    test.emit(v.label, value, emitOpts(v));
  }

  cuMemFree(outputBuf);
  return 0;
}

#endif // ENABLE_CUDA
