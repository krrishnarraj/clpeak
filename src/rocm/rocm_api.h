#ifndef XPUPEAK_ROCM_API_H
#define XPUPEAK_ROCM_API_H

// HIP's side of src/cuda_rocm/gpu_api.h.  src/cuda/cuda_api.h has the same names
// for CUDA's driver API.

#include "rocm_peak.h"

using GpuPeak   = RocmPeak;
using GpuDevice = RocmDevice;
using GpuKernel = RocmKernel;
namespace gpu_kernels = rocm_kernels;

namespace rocm_api
{
constexpr const char *kName = "ROCm";

using Status = hipError_t;
constexpr Status kOk = hipSuccess;
inline const char *errorText(Status s) { return hipErrStr(s); }

inline uint32_t computeUnits(const RocmDevice &dev) { return (uint32_t)dev.info.numCUs; }

// Memory on the device, freed with its scope; false where there was none.  A
// kernel's argument is &ptr.
struct Buffer
{
  void *ptr = nullptr;
  explicit Buffer(uint64_t bytes) { if (hipMalloc(&ptr, bytes) != kOk) ptr = nullptr; }
  ~Buffer() { if (ptr) (void)hipFree(ptr); }
  Buffer(const Buffer &) = delete;
  explicit operator bool() const { return ptr != nullptr; }
};

// The same of pinned host memory.
struct PinnedBuffer
{
  void *ptr = nullptr;
  explicit PinnedBuffer(uint64_t bytes) { if (hipHostMalloc(&ptr, bytes) != kOk) ptr = nullptr; }
  ~PinnedBuffer() { if (ptr) (void)hipHostFree(ptr); }
  PinnedBuffer(const PinnedBuffer &) = delete;
  explicit operator bool() const { return ptr != nullptr; }
};

inline Status upload(Buffer &to, const void *from, uint64_t bytes)
{
  return hipMemcpy(to.ptr, from, bytes, hipMemcpyHostToDevice);
}

// Queued on the stream.
using Function = hipFunction_t;
inline Status copyToDevice(Buffer &to, PinnedBuffer &from, uint64_t bytes, hipStream_t stream)
{
  return hipMemcpyAsync(to.ptr, from.ptr, bytes, hipMemcpyHostToDevice, stream);
}
inline Status copyToHost(PinnedBuffer &to, Buffer &from, uint64_t bytes, hipStream_t stream)
{
  return hipMemcpyAsync(to.ptr, from.ptr, bytes, hipMemcpyDeviceToHost, stream);
}
inline Status launch(Function fn, uint32_t blocks, uint32_t blockSize, void **args,
                     hipStream_t stream)
{
  return hipModuleLaunchKernel(fn, blocks, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr);
}
inline Status finish(hipStream_t stream) { return hipStreamSynchronize(stream); }

// A point in a stream, whose time the GPU stamps.
using Event = hipEvent_t;
inline Status createEvent(Event *e) { return hipEventCreate(e); }
inline void destroyEvent(Event e) { (void)hipEventDestroy(e); }
inline Status recordEvent(Event e, hipStream_t stream) { return hipEventRecord(e, stream); }
inline Status waitForEvent(Event e) { return hipEventSynchronize(e); }
inline Status elapsedMs(float *ms, Event from, Event to) { return hipEventElapsedTime(ms, from, to); }

// An RGBA fp32 image, laid out as the driver likes, that a kernel reads by pixel
// and unfiltered.  A kernel's argument is &object.  What a refused call left
// behind is not freed.
struct Texture
{
  hipArray_t array = nullptr;
  hipTextureObject_t object = nullptr;

  Texture() = default;
  ~Texture()
  {
    if (object) (void)hipDestroyTextureObject(object);
    if (array) (void)hipFreeArray(array);
  }
  Texture(const Texture &) = delete;

  Status allocate(int width, int height)
  {
    hipChannelFormatDesc desc = hipCreateChannelDesc<float4>();
    const Status s = hipMallocArray(&array, &desc, (size_t)width, (size_t)height);
    if (s != kOk) array = nullptr;
    return s;
  }
  Status upload(const float *pixels, int width, int height)
  {
    const size_t pitch = (size_t)width * 4 * sizeof(float);
    return hipMemcpy2DToArray(array, 0, 0, pixels, pitch, pitch, (size_t)height,
                              hipMemcpyHostToDevice);
  }
  Status bind()
  {
    hipResourceDesc rd = {};
    rd.resType = hipResourceTypeArray;
    rd.res.array.array = array;
    hipTextureDesc td = {};
    td.addressMode[0] = hipAddressModeClamp;
    td.addressMode[1] = hipAddressModeClamp;
    td.filterMode = hipFilterModePoint;
    td.readMode = hipReadModeElementType;
    const Status s = hipCreateTextureObject(&object, &rd, &td, nullptr);
    if (s != kOk) object = nullptr;
    return s;
  }
};

// The compute-only CDNA GPUs have no texture units: they refuse the image, and
// the kernel is built for GCN5 and RDNA alone.
constexpr ResultStatus kNoImage = ResultStatus::Unsupported;
constexpr const char *kNoImageReason = "Device has no image/texture support";
inline RocmKernel imageKernel(RocmDevice &dev)
{
  return dev.getKernel(rocm_kernels::image_bandwidth, "image_bandwidth", kNoImageReason);
}

inline const char *widthNote(uint32_t width) { return rocmWidthNote(width); }

// The words of a test that are not the same for both.
constexpr const char *kLocalMemory = "LDS";
constexpr const char *kCacheNote = " (MALL not included)";
constexpr const char *kDispatchNote = "Host submit to kernel start, one way.";
constexpr const char *kNoDispatch = "Not measurable via HIP runtime/module API";
constexpr const char *kLaunchFailed = "hipModuleLaunchKernel/hipStreamSynchronize failed";
}

namespace gpu = rocm_api;

#endif // XPUPEAK_ROCM_API_H
