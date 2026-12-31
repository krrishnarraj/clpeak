#ifndef XPUPEAK_CUDA_API_H
#define XPUPEAK_CUDA_API_H

// CUDA's side of src/cuda_rocm/gpu_api.h.  src/rocm/rocm_api.h has the same
// names for HIP.

#include "cuda_peak.h"

using GpuPeak   = CudaPeak;
using GpuDevice = CudaDevice;
using GpuKernel = CudaKernel;
namespace gpu_kernels = cuda_kernels;

namespace cuda_api
{
constexpr const char *kName = "CUDA";

using Status = CUresult;
constexpr Status kOk = CUDA_SUCCESS;
inline const char *errorText(Status s) { return cudaErrStr(s); }

inline uint32_t computeUnits(const CudaDevice &dev) { return (uint32_t)dev.info.numSMs; }

// Memory on the device, freed with its scope; false where there was none.  A
// kernel's argument is &ptr.
struct Buffer
{
  CUdeviceptr ptr = 0;
  explicit Buffer(uint64_t bytes) { if (cuMemAlloc(&ptr, bytes) != kOk) ptr = 0; }
  ~Buffer() { if (ptr) cuMemFree(ptr); }
  Buffer(const Buffer &) = delete;
  explicit operator bool() const { return ptr != 0; }
};

// The same of pinned host memory.
struct PinnedBuffer
{
  void *ptr = nullptr;
  explicit PinnedBuffer(uint64_t bytes) { if (cuMemAllocHost(&ptr, bytes) != kOk) ptr = nullptr; }
  ~PinnedBuffer() { if (ptr) cuMemFreeHost(ptr); }
  PinnedBuffer(const PinnedBuffer &) = delete;
  explicit operator bool() const { return ptr != nullptr; }
};

inline Status upload(Buffer &to, const void *from, uint64_t bytes)
{
  return cuMemcpyHtoD(to.ptr, from, bytes);
}

// Queued on the stream.
using Function = CUfunction;
inline Status copyToDevice(Buffer &to, PinnedBuffer &from, uint64_t bytes, CUstream stream)
{
  return cuMemcpyHtoDAsync(to.ptr, from.ptr, bytes, stream);
}
inline Status copyToHost(PinnedBuffer &to, Buffer &from, uint64_t bytes, CUstream stream)
{
  return cuMemcpyDtoHAsync(to.ptr, from.ptr, bytes, stream);
}
inline Status launch(Function fn, uint32_t blocks, uint32_t blockSize, void **args,
                     CUstream stream)
{
  return cuLaunchKernel(fn, blocks, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr);
}
inline Status finish(CUstream stream) { return cuStreamSynchronize(stream); }

// A point in a stream, whose time the GPU stamps.
using Event = CUevent;
inline Status createEvent(Event *e) { return cuEventCreate(e, CU_EVENT_DEFAULT); }
inline void destroyEvent(Event e) { cuEventDestroy(e); }
inline Status recordEvent(Event e, CUstream stream) { return cuEventRecord(e, stream); }
inline Status waitForEvent(Event e) { return cuEventSynchronize(e); }
inline Status elapsedMs(float *ms, Event from, Event to) { return cuEventElapsedTime(ms, from, to); }

// An RGBA fp32 image, laid out as the driver likes, that a kernel reads by pixel
// and unfiltered.  A kernel's argument is &object.  What a refused call left
// behind is not freed.
struct Texture
{
  CUarray array = nullptr;
  CUtexObject object = 0;

  Texture() = default;
  ~Texture()
  {
    if (object) cuTexObjectDestroy(object);
    if (array) cuArrayDestroy(array);
  }
  Texture(const Texture &) = delete;

  Status allocate(int width, int height)
  {
    CUDA_ARRAY_DESCRIPTOR desc = {};
    desc.Width = (size_t)width;
    desc.Height = (size_t)height;
    desc.Format = CU_AD_FORMAT_FLOAT;
    desc.NumChannels = 4;
    const Status s = cuArrayCreate(&array, &desc);
    if (s != kOk) array = nullptr;
    return s;
  }
  Status upload(const float *pixels, int width, int height)
  {
    CUDA_MEMCPY2D copy = {};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost       = pixels;
    copy.srcPitch      = (size_t)width * 4 * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray      = array;
    copy.WidthInBytes  = copy.srcPitch;
    copy.Height        = (size_t)height;
    return cuMemcpy2D(&copy);
  }
  Status bind()
  {
    CUDA_RESOURCE_DESC rd = {};
    rd.resType = CU_RESOURCE_TYPE_ARRAY;
    rd.res.array.hArray = array;
    CUDA_TEXTURE_DESC td = {};
    td.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
    td.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    td.filterMode = CU_TR_FILTER_MODE_POINT;
    const Status s = cuTexObjectCreate(&object, &rd, &td, nullptr);
    if (s != kOk) object = 0;
    return s;
  }
};

// Every NVIDIA GPU has texture units, so one that makes no image is an error.
constexpr ResultStatus kNoImage = ResultStatus::Error;
constexpr const char *kNoImageReason = "Image array create failed";
inline CudaKernel imageKernel(CudaDevice &dev)
{
  return dev.getKernel(cuda_kernels::image_bandwidth, "image_bandwidth");
}

inline const char *widthNote(uint32_t width) { return cudaWidthNote(width); }

// The words of a test that are not the same for both.
constexpr const char *kLocalMemory = "shared memory";
constexpr const char *kCacheNote = "";
constexpr const char *kDispatchNote = "Host submit to kernel start, one way.  CUDA has no "
                                      "host/GPU shared clock to measure it.";
constexpr const char *kNoDispatch = "Not measurable via CUDA driver API";
constexpr const char *kLaunchFailed = "cuLaunchKernel/cuStreamSynchronize failed";
}

namespace gpu = cuda_api;

#endif // XPUPEAK_CUDA_API_H
