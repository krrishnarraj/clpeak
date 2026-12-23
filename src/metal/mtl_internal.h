#ifndef XPUPEAK_MTL_INTERNAL_H
#define XPUPEAK_MTL_INTERNAL_H

// ---------------------------------------------------------------------------
// Internal header for Metal backend .mm files.
//
// Provides the ObjC imports, pimpl definitions, and shared helpers that
// every benchmark category file needs.  Not included from mtl_peak.h —
// that header stays pure C++ with only forward declarations.
// ---------------------------------------------------------------------------

#ifdef ENABLE_METAL

#include "mtl_peak.h"

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>
#if __has_include(<IOKit/IOKitLib.h>) && !TARGET_OS_IPHONE
#import <IOKit/IOKitLib.h>
#endif

#include <common/common.h>
#include <common/options.h>
#include <common/inventory.h>
#include <common/reading_id.h>

#include <algorithm>
#include <vector>
#include <string>
#include <sstream>
#include <chrono>
#include <cstring>

// Workload constant for simdgroup_matrix kernels: 256 outer iters of 16
// independent 8x8x8 matmul chains per simdgroup.  Per simdgroup ops =
// 256 * 16 * 8*8*8*2 = 4,194,304; per thread (32 threads/simdgroup) =
// 131,072 ops.  Distinct from COOPMAT_WORK_PER_WI (which assumes 16x16x16)
// because Apple silicon's simdgroup_matrix is fixed at 8x8x8.
static const uint32_t MTL_SIMDGROUP_WORK_PER_WI = 131072;

// ---------------------------------------------------------------------------
// Pimpl definitions (forward-declared in mtl_peak.h)
// ---------------------------------------------------------------------------

struct MetalDeviceImpl {
    id<MTLDevice>             device;
    id<MTLCommandQueue>       queue;
    NSMutableDictionary<NSValue*, id<MTLLibrary>>           *libraryCache;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>> *pipelineCache;
};

struct MetalPeakImpl {
    NSArray<id<MTLDevice>> *allDevices;
};

// ---------------------------------------------------------------------------
// Shared helpers used by benchmark files
// ---------------------------------------------------------------------------

NSArray<id<MTLDevice>> *copyXpuPeakMetalDevices();

id<MTLLibrary> mtlGetLibrary(MetalDevice &dev, const char *src, const char *srcName);

id<MTLComputePipelineState> mtlGetPipeline(MetalDevice &dev, const char *src,
                                           const char *srcName, const char *fnName);

// One dispatch of a kernel and what it binds: its texture, buffers 0 and 1, or
// a constant in buffer 1's place.  What is nil is not bound.
struct MtlDispatch {
    id<MTLComputePipelineState> pso;
    id<MTLTexture> texture;
    id<MTLBuffer>  outBuf;
    id<MTLBuffer>  secondBuf;
    const void    *scalarArg;
    uint32_t       scalarSize;
    MTLSize        gridSize;
    MTLSize        tgSize;
};

// GPU time in microseconds of `n` dispatches in one command buffer.
float mtlTimeBatch(MetalDevice &dev, const MtlDispatch &d, unsigned int n);

// Warm up and time one dispatch: how many of them fill ~targetTimeUs.
// forcedIters != 0 is the answer instead (matches --iters).
unsigned int mtlCalibrate(MetalDevice &dev, const MtlDispatch &d, unsigned int warmup,
                          unsigned int targetTimeUs, unsigned int forcedIters);

// Both of the above: mean microseconds per dispatch of a kernel without a
// texture.
float mtlRunDispatches(MetalDevice &dev, id<MTLComputePipelineState> pso,
                       id<MTLBuffer> outBuf, const void *scalarArg, uint32_t scalarSize,
                       id<MTLBuffer> secondBuf,
                       MTLSize gridSize, MTLSize tgSize,
                       unsigned int warmup,
                       unsigned int targetTimeUs, unsigned int forcedIters);

// Shared note for one reading of a vector-width sweep.
static inline const char *mtlWidthNote(uint32_t width)
{
    switch (width)
    {
    case 1:  return "Scalar, one value per thread.";
    case 2:  return "2-wide vector per thread.";
    case 4:  return "4-wide vector per thread.";
    case 8:  return "8-wide vector per thread.";
    case 16: return "16-wide vector per thread.";
    default: return "";
    }
}

static inline uint64_t mtlTargetGlobalThreads(const mtl_device_info_t &info)
{
#if TARGET_OS_IPHONE
    if (info.gpuCoreCount == 0)
        return 2ULL << 20;
#endif
    return targetGlobalThreads(info.gpuCoreCount);
}

#endif // ENABLE_METAL
#endif // XPUPEAK_MTL_INTERNAL_H
