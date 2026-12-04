#ifdef ENABLE_METAL
#include "mtl_internal.h"

using xpupeak::Dim;

// ---------------------------------------------------------------------------
// Local memory bandwidth (Metal -- threadgroup memory)
// ---------------------------------------------------------------------------

int MetalPeak::runLocalBandwidth(MetalDevice &dev, benchmark_config_t &cfg)
{
    auto test = currentDeviceScope->beginTest(
        {"bps",
         "Bandwidth of threadgroup memory, the on-chip scratchpad a "
         "threadgroup shares.",
         TestShape::Homogeneous, "vector width"});

    const uint32_t tgSize = 256;
    uint64_t globalThreads = mtlTargetGlobalThreads(dev.info);
    uint32_t numGroups = (uint32_t)(globalThreads / tgSize);

    id<MTLBuffer> outBuf = [dev.impl->device newBufferWithLength:globalThreads * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
    struct V { const char *kname; uint32_t width; };
    const V vs[] = {
        {"local_bandwidth_v1", 1},
        {"local_bandwidth_v2", 2},
        {"local_bandwidth_v4", 4},
        {"local_bandwidth_v8", 8},
    };
    // Each width's id is its dims' words (`x4`).
    auto idOf = [](const V &v) { return xpupeak::readingId({{Dim::Width, v.width}}, {Dim::Width}); };

    if (!outBuf)
    {
        for (const auto &v : vs)
            test.skip(idOf(v), ResultStatus::Error, "Buffer alloc failed",
                      mtlWidthNote(v.width), {{Dim::Width, v.width}});
        return -1;
    }
    MTLSize gridSize = MTLSizeMake(numGroups, 1, 1);
    MTLSize tgSizeM  = MTLSizeMake(tgSize, 1, 1);
    for (const auto &v : vs)
    {
        id<MTLComputePipelineState> pso = mtlGetPipeline(dev,
            mtl_kernels::local_bandwidth_src,
            mtl_kernels::local_bandwidth_name, v.kname);
        if (!pso) {
            test.skip(idOf(v), ResultStatus::Error, "Kernel compile failed",
                      mtlWidthNote(v.width), {{Dim::Width, v.width}});
            continue;
        }
        float us = mtlRunDispatches(dev, pso, outBuf, nullptr, 0, nil,
                                 gridSize, tgSizeM, warmupCount,
                                 cfg.targetTimeUs, forceIters ? specifiedIters : 0);
        uint64_t bytes = (uint64_t)LMEM_REPS * 2 * v.width * sizeof(float) * globalThreads;
        float bps = (float)bytes / us * 1e6f;
        test.emit(idOf(v), bps, mtlWidthNote(v.width), {{Dim::Width, v.width}});
    }

    return 0;
}


#endif // ENABLE_METAL
