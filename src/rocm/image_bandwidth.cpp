#ifdef ENABLE_ROCM

#include <rocm/rocm_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <algorithm>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int RocmPeak::runImageBandwidth(RocmDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"bps",
                        "Read bandwidth through the texture units, reading each pixel of an image "
                        "once.",
                        TestShape::Homogeneous};
  // 2: both walk orders race since 2.1.4, the faster reported.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // RGBA float image, so one fetch returns a whole pixel: four 32-bit values,
  // hence the reading's id -- a pixel format.
  const char *fetchNote = "One RGBA fp32 pixel (16 bytes) per fetch.";
  const Dims fetchDims = {{Dim::PixelFormat, dim::PixelFormat::Rgba32f}};
  const std::string fetchId = xpupeak::readingId(fetchDims, {Dim::PixelFormat});

  const int imgW = 4096, imgH = 4096;
  const uint32_t blockSize = 256;
  uint64_t groups = ((uint64_t)imgW * (uint64_t)imgH) / IMAGE_FETCH_PER_WI / blockSize;
  if (groups == 0) groups = 1;
  uint64_t globalThreads = groups * blockSize;
  uint32_t numBlocks = (uint32_t)groups;

  hipChannelFormatDesc desc = hipCreateChannelDesc<float4>();
  hipArray_t arr = nullptr;
  if (hipMallocArray(&arr, &desc, imgW, imgH) != hipSuccess)
  {
    // CDNA data-center GPUs (gfx9xx / MI-series) have no texture/image
    // hardware, so the array allocation legitimately fails -- this is a
    // device capability gap, not a benchmark error. (The OpenCL backend
    // reports the same device as "Device has no image support".)
    test.skip(fetchId, ResultStatus::Unsupported,
               "Device has no image/texture support", fetchNote, fetchDims);
    return 0;
  }

  {
    size_t numFloats = (size_t)imgW * (size_t)imgH * 4;
    float *staging = new float[numFloats];
    populate(staging, numFloats);
    hipError_t copyStatus = hipMemcpy2DToArray(
        arr, 0, 0, staging, (size_t)imgW * 4 * sizeof(float),
        (size_t)imgW * 4 * sizeof(float), (size_t)imgH,
        hipMemcpyHostToDevice);
    delete[] staging;
    if (copyStatus != hipSuccess)
    {
      (void)hipFreeArray(arr);
      test.skip(fetchId, ResultStatus::Error,
               "Image upload failed", fetchNote, fetchDims);
      return -1;
    }
  }

  hipResourceDesc rd = {};
  rd.resType = hipResourceTypeArray;
  rd.res.array.array = arr;

  hipTextureDesc td = {};
  td.addressMode[0] = hipAddressModeClamp;
  td.addressMode[1] = hipAddressModeClamp;
  td.filterMode = hipFilterModePoint;
  td.readMode = hipReadModeElementType;
  td.normalizedCoords = 0;

  hipTextureObject_t tex = 0;
  if (hipCreateTextureObject(&tex, &rd, &td, nullptr) != hipSuccess)
  {
    (void)hipFreeArray(arr);
    test.skip(fetchId, ResultStatus::Error,
               "Texture object create failed", fetchNote, fetchDims);
    return -1;
  }

  void *outBuf = nullptr;
  if (hipMalloc(&outBuf, globalThreads * sizeof(float)) != hipSuccess)
  {
    (void)hipDestroyTextureObject(tex);
    (void)hipFreeArray(arr);
    test.skip(fetchId, ResultStatus::Error,
               "Output buffer alloc failed", fetchNote, fetchDims);
    return -1;
  }

  // Built for GCN5 and RDNA only: the compute-only CDNA dies have no texture
  // sampling.
  RocmKernel k = dev.getKernel(rocm_kernels::image_bandwidth, "image_bandwidth",
                               "Device has no image/texture support");
  if (!k)
  {
    (void)hipFree(outBuf);
    (void)hipDestroyTextureObject(tex);
    (void)hipFreeArray(arr);
    test.skip(fetchId, k.status, k.reason, fetchNote, fetchDims);
    return k.status == ResultStatus::Unsupported ? 0 : -1;
  }
  hipFunction_t fn = k.fn;

  int w = imgW, h = imgH;
  int walk = 0;
  void *args[5] = {&tex, &outBuf, &w, &h, &walk};
  const uint64_t bytes = (uint64_t)IMAGE_FETCH_PER_WI * 4 * sizeof(float) * globalThreads;

  // Two walk orders are raced and the faster reported -- why, and why neither
  // can flatter the result: the image-bandwidth block in
  // include/common/kernel_constants.h.
  auto timeWalk = [&](int w_) {
    walk = w_;
    return runKernel(dev, fn, numBlocks, blockSize, args,
                     cfg.targetTimeUs, forceIters ? specifiedIters : 0);
  };
  float rowUs = timeWalk(0);
  float colUs = timeWalk(1);
  float rowBps = rowUs > 0.0f ? (float)bytes / rowUs * 1e6f : 0.0f;
  float colBps = colUs > 0.0f ? (float)bytes / colUs * 1e6f : 0.0f;
  XPUPEAK_VLOG("image-memory-bandwidth: row-major %.1f, column-major %.1f B/s\n",
               rowBps, colBps);

  if (rowBps <= 0.0f && colBps <= 0.0f)
    test.skip(fetchId, ResultStatus::Error, "kernel launch failed", fetchNote, fetchDims);
  else
    test.emit(fetchId, std::max(rowBps, colBps), fetchNote, fetchDims);

  (void)hipFree(outBuf);
  (void)hipDestroyTextureObject(tex);
  (void)hipFreeArray(arr);
  return 0;
}

#endif // ENABLE_ROCM
