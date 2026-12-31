#include "gpu_api.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <algorithm>
#include <memory>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int GpuPeak::runImageBandwidth(GpuDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"bps",
                        "Read bandwidth through the texture units, reading each pixel of an "
                        "image once.",
                        TestShape::Homogeneous};
  auto test = currentDeviceScope->beginTest(spec);

  // RGBA float image, so one fetch returns a whole pixel: four 32-bit values,
  // hence the reading's id -- a pixel format, not a vector width.
  const char *fetchNote = "One RGBA fp32 pixel (16 bytes) per fetch.";
  const Dims fetchDims = {{Dim::PixelFormat, dim::PixelFormat::Rgba32f}};
  const std::string fetchId = xpupeak::readingId(fetchDims, {Dim::PixelFormat});
  auto failed = [&](ResultStatus status, const std::string &reason) {
    test.skip(fetchId, status, reason, fetchNote, fetchDims);
    return status == ResultStatus::Unsupported ? 0 : -1;
  };

  int width = 4096, height = 4096;
  const uint32_t blockSize = 256;
  // Size the dispatch so each pixel is read exactly once per launch,
  // eliminating cache reuse that inflates apparent bandwidth.
  const uint64_t numPixels = (uint64_t)width * (uint64_t)height;
  const uint32_t numBlocks = (uint32_t)(numPixels / IMAGE_FETCH_PER_WI / blockSize);
  const uint64_t globalThreads = (uint64_t)numBlocks * blockSize;

  gpu::Texture tex;
  if (tex.allocate(width, height) != gpu::kOk)
    return failed(gpu::kNoImage, gpu::kNoImageReason);
  {
    // Pseudo-random, to defeat hardware memory compression.
    std::unique_ptr<float[]> pixels(new float[numPixels * 4]);
    populate(pixels.get(), numPixels * 4);
    if (tex.upload(pixels.get(), width, height) != gpu::kOk)
      return failed(ResultStatus::Error, "Image upload failed");
  }
  if (tex.bind() != gpu::kOk)
    return failed(ResultStatus::Error, "Texture object create failed");

  gpu::Buffer out(globalThreads * sizeof(float));
  if (!out)
    return failed(ResultStatus::Error, "Output buffer alloc failed");

  GpuKernel k = gpu::imageKernel(dev);
  if (!k)
    return failed(k.status, k.reason);

  // Two walk orders are raced and the faster reported -- why, and why neither
  // can flatter the result: *Image walks* in
  // include/common/kernel-rules.md.
  const uint64_t bytes = (uint64_t)IMAGE_FETCH_PER_WI * 4 * sizeof(float) * globalThreads;
  auto rateOf = [&](int walk) {
    void *args[5] = {&tex.object, &out.ptr, &width, &height, &walk};
    const float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                               cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    return us > 0.0f ? (float)bytes / us * 1e6f : 0.0f;
  };
  const float rowBps = rateOf(0);
  const float colBps = rateOf(1);
  XPUPEAK_VLOG("image-memory-bandwidth: row-major %.1f, column-major %.1f B/s\n",
               rowBps, colBps);

  const float best = std::max(rowBps, colBps);
  if (best <= 0.0f)
    return failed(ResultStatus::Error, "kernel launch failed");
  test.emit(fetchId, best, fetchNote, fetchDims);
  return 0;
}
