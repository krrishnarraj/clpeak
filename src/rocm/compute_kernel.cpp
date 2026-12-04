#ifdef ENABLE_ROCM

#include <rocm/rocm_peak.h>
#include <common/reading_id.h>
#include <string>
#include <vector>

int RocmPeak::runComputeKernel(RocmDevice &dev, benchmark_config_t &cfg,
                               const rocm_compute_desc_t &d)
{
  logger::TestSpec spec{d.unit,
                        d.description ? d.description : "",
                        d.shape, d.axis ? d.axis : ""};
  spec.dims     = d.dims;
  spec.revision = d.revision;
  auto test = currentDeviceScope->beginTest(spec);

  struct Variant
  {
    std::string label;
    const char *kernelName;
    const rocm_kernels::Blob *blob;
    const char *description;
    Dims dims;
  };
  // A row's id is its own dims' words: a vector width or a chain count (`x4`).
  auto idOf = [&](const Dims &dims) {
    using xpupeak::Dim;
    return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc, Dim::Width, Dim::Chains},
                              openFamily());
  };
  std::vector<Variant> variants;
  if (d.variants && d.numVariants > 0)
    for (uint32_t i = 0; i < d.numVariants; i++)
      variants.push_back({idOf(d.variants[i].dims), d.variants[i].kernelName,
                          d.variants[i].blob, d.variants[i].description,
                          d.variants[i].dims});
  else
    // Single-variant tests: the reading restates the title, so the
    // test-level description covers it.
    variants.push_back({idOf(d.metricDims), d.kernelName, d.blob, nullptr, d.metricDims});

  auto note = [](const char *text) { return text ? std::string(text) : std::string(); };

  if (d.skip)
  {
    for (const auto &v : variants)
      test.skip(v.label, ResultStatus::Unsupported,
                d.skipMsg ? d.skipMsg : "Skipped", note(v.description), v.dims);
    return 0;
  }

  const uint32_t blockSize = d.blockSize ? d.blockSize : 256;
  const uint32_t outPerBlock = d.outElemsPerBlock ? d.outElemsPerBlock : blockSize;
  uint64_t globalThreads = targetGlobalThreads((uint32_t)dev.info.numCUs);
  uint64_t bytesPerBlock = (uint64_t)outPerBlock * d.elemSize;
  uint64_t maxBlocks = bytesPerBlock ? (dev.info.totalGlobalMem / 4 / bytesPerBlock) : 0;
  uint64_t wantBlocks = globalThreads / blockSize;
  uint64_t pickBlocks = (wantBlocks < maxBlocks) ? wantBlocks : maxBlocks;
  if (pickBlocks == 0)
    pickBlocks = 1;
  uint32_t numBlocks = (uint32_t)pickBlocks;
  uint64_t bufferBytes = (uint64_t)numBlocks * bytesPerBlock;

  void *outputBuf = nullptr;
  if (hipMalloc(&outputBuf, bufferBytes) != hipSuccess)
  {
    for (const auto &v : variants)
      test.skip(v.label, ResultStatus::Error, "Failed to allocate output buffer",
                note(v.description), v.dims);
    return -1;
  }

  for (const auto &v : variants)
  {
    RocmKernel k = dev.getKernel(*v.blob, v.kernelName, d.notBuilt);
    if (!k)
    {
      test.skip(v.label, k.status, k.reason, note(v.description), v.dims);
      continue;
    }

    void *args[2];
    args[0] = &outputBuf;
    args[1] = const_cast<void *>(d.scalarArg);

    float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      test.skip(v.label, ResultStatus::Error, "kernel launch failed",
                note(v.description), v.dims);
      continue;
    }

    uint64_t totalThreads = (uint64_t)numBlocks * blockSize;
    float value = (float)((double)totalThreads * (double)d.workPerWI * 1e6 / us);

    test.emit(v.label, value, note(v.description).c_str(), v.dims);
  }

  (void)hipFree(outputBuf);
  return 0;
}

#endif // ENABLE_ROCM
