#ifdef ENABLE_CUDA

#include <cuda/cuda_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <algorithm>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int CudaPeak::runImageBandwidth(CudaDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"bps",
                        "Read bandwidth through the texture units, reading each pixel of an "
                        "image once.",
                        TestShape::Homogeneous};
  // 2: both walk orders race since 2.1.4, the faster reported.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // RGBA float image, so one fetch returns a whole pixel: four 32-bit values,
  // hence the reading's id -- a pixel format, not a vector width.
  const char *fetchNote = "One RGBA fp32 pixel (16 bytes) per fetch.";
  const Dims fetchDims = {{Dim::PixelFormat, dim::PixelFormat::Rgba32f}};
  const std::string fetchId = xpupeak::readingId(fetchDims, {Dim::PixelFormat});

  const int imgW = 4096, imgH = 4096;
  const uint32_t blockSize = 256;
  // Size the dispatch so each pixel is read exactly once per launch,
  // eliminating cache reuse that inflates apparent bandwidth.
  uint64_t groups = ((uint64_t)imgW * (uint64_t)imgH) / IMAGE_FETCH_PER_WI / blockSize;
  if (groups == 0) groups = 1;
  uint64_t globalThreads = groups * blockSize;
  uint32_t numBlocks = (uint32_t)groups;

  // Create CUarray (RGBA float).
  CUDA_ARRAY_DESCRIPTOR adesc = {};
  adesc.Width = imgW;
  adesc.Height = imgH;
  adesc.Format = CU_AD_FORMAT_FLOAT;
  adesc.NumChannels = 4;
  CUarray arr;
  if (cuArrayCreate(&arr, &adesc) != CUDA_SUCCESS)
  {
    test.skip(fetchId, ResultStatus::Error, "Image array create failed", fetchNote, fetchDims);
    return -1;
  }

  // Fill image with pseudo-random data to defeat hardware memory compression.
  {
    size_t numFloats = (size_t)imgW * (size_t)imgH * 4;
    float *staging = new float[numFloats];
    populate(staging, numFloats);
    CUDA_MEMCPY2D copy = {};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost       = staging;
    copy.srcPitch      = (size_t)imgW * 4 * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray      = arr;
    copy.WidthInBytes  = (size_t)imgW * 4 * sizeof(float);
    copy.Height        = (size_t)imgH;
    cuMemcpy2D(&copy);
    delete[] staging;
  }

  CUDA_RESOURCE_DESC rd = {};
  rd.resType = CU_RESOURCE_TYPE_ARRAY;
  rd.res.array.hArray = arr;
  CUDA_TEXTURE_DESC td = {};
  td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
  td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
  td.filterMode = CU_TR_FILTER_MODE_POINT;
  td.flags = 0; // no normalization needed for float textures
  CUtexObject tex = 0;
  if (cuTexObjectCreate(&tex, &rd, &td, nullptr) != CUDA_SUCCESS)
  {
    cuArrayDestroy(arr);
    test.skip(fetchId, ResultStatus::Error, "Texture object create failed", fetchNote, fetchDims);
    return -1;
  }

  CUdeviceptr outBuf = 0;
  cuMemAlloc(&outBuf, globalThreads * sizeof(float));

  CudaKernel k = dev.getKernel(cuda_kernels::image_bandwidth, "image_bandwidth");
  if (!k)
  {
    test.skip(fetchId, k.status, k.reason, fetchNote, fetchDims);
    cuTexObjectDestroy(tex);
    cuArrayDestroy(arr);
    cuMemFree(outBuf);
    return -1;
  }

  int w = imgW, h = imgH;
  int walk = 0;
  void *args[5] = {&tex, &outBuf, &w, &h, &walk};
  const uint64_t bytes = (uint64_t)IMAGE_FETCH_PER_WI * 4 * sizeof(float) * globalThreads;

  // Two walk orders are raced and the faster reported -- why, and why neither
  // can flatter the result: the image-bandwidth block in
  // include/common/kernel_constants.h.
  auto timeWalk = [&](int w_) {
    walk = w_;
    return runKernel(dev, k.fn, numBlocks, blockSize, args,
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

  cuTexObjectDestroy(tex);
  cuArrayDestroy(arr);
  cuMemFree(outBuf);
  return 0;
}

#endif // ENABLE_CUDA
