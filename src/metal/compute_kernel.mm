#ifdef ENABLE_METAL

#include "mtl_internal.h"

// One command buffer of `n` dispatches, committed.
static id<MTLCommandBuffer> submit(MetalDevice &dev, const MtlDispatch &d, unsigned int n)
{
    id<MTLCommandBuffer> cmdBuf = [dev.impl->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
    [enc setComputePipelineState:d.pso];
    if (d.texture)   [enc setTexture:d.texture atIndex:0];
    if (d.outBuf)    [enc setBuffer:d.outBuf    offset:0 atIndex:0];
    if (d.secondBuf) [enc setBuffer:d.secondBuf offset:0 atIndex:1];
    if (d.scalarArg && d.scalarSize > 0)
        [enc setBytes:d.scalarArg length:d.scalarSize atIndex:1];
    for (unsigned int i = 0; i < n; i++)
        [enc dispatchThreadgroups:d.gridSize threadsPerThreadgroup:d.tgSize];
    [enc endEncoding];
    [cmdBuf commit];
    return cmdBuf;
}

float mtlTimeBatch(MetalDevice &dev, const MtlDispatch &d, unsigned int n)
{
    NSProcessInfo *pi = [NSProcessInfo processInfo];
    double t0 = pi.systemUptime;
    id<MTLCommandBuffer> b = submit(dev, d, n);
    [b waitUntilCompleted];
    double t1 = pi.systemUptime;
    CFTimeInterval gpuTime = b.GPUEndTime - b.GPUStartTime;
    CFTimeInterval wallTime = t1 - t0;
    // On the iOS simulator (or any configuration where the Metal driver
    // does not implement GPU profiling timestamps), GPUStartTime /
    // GPUEndTime may be zero or a tiny fraction of wall time.  Fall
    // back to host wall-clock time when the GPU time looks implausible
    // (< 1% of wall time, or zero).
    if (gpuTime > 0.0 && gpuTime >= wallTime * 0.01)
        return (float)(gpuTime * 1e6);
    return (float)(wallTime * 1e6);
}

unsigned int mtlCalibrate(MetalDevice &dev, const MtlDispatch &d, unsigned int warmup,
                          unsigned int targetTimeUs, unsigned int forcedIters)
{
    // Phase 1: untimed warmup. Keep each warmup as its own completed command
    // buffer so slow kernels do not get batched before calibration.
    for (unsigned int i = 0; i < warmup; i++)
        [submit(dev, d, 1) waitUntilCompleted];

    // Phase 2: timed calibration probe. Keep this to one dispatch so warmup
    // does not force a multi-dispatch command buffer on slow kernels.
    return pickIters((double)mtlTimeBatch(dev, d, 1), targetTimeUs, forcedIters);
}

float mtlRunDispatches(MetalDevice &dev, id<MTLComputePipelineState> pso,
                           id<MTLBuffer> outBuf, const void *scalarArg, uint32_t scalarSize,
                           id<MTLBuffer> secondBuf,
                           MTLSize gridSize, MTLSize tgSize,
                           unsigned int warmup,
                           unsigned int targetTimeUs, unsigned int forcedIters)
{
    const MtlDispatch d = {pso, nil, outBuf, secondBuf, scalarArg, scalarSize, gridSize, tgSize};
    const unsigned int iters = mtlCalibrate(dev, d, warmup, targetTimeUs, forcedIters);
    return mtlTimeBatch(dev, d, iters) / (float)iters;
}

// ---------------------------------------------------------------------------
// Shared compute-peak driver.  Mirrors vkPeak::runComputeKernel /
// CudaPeak::runComputeKernel: one output buffer, dispatch each variant.
// ---------------------------------------------------------------------------

int MetalPeak::runComputeKernel(MetalDevice &dev, benchmark_config_t &cfg,
                                const mtl_compute_desc_t &d)
{
    logger::TestSpec spec{d.unit, d.description ? d.description : "",
                          d.shape, d.axis ? d.axis : ""};
    if (d.variant) spec.variant = d.variant;
    spec.dims     = d.dims;
    spec.revision = d.revision;
    auto test = currentDeviceScope->beginTest(spec);

    struct Variant { std::string label; const char *kernelName; const char *src;
                     const char *srcName; const char *description;
                     const char *altKernelName; const char *skipMsg; Dims dims; };
    // A row's id is its own dims' words: a vector width (`x4`), a matrix
    // row's data type (`bf16`).
    auto idOf = [&](const Dims &dims) {
        using xpupeak::Dim;
        return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc, Dim::Width, Dim::Chains},
                                  openFamily());
    };
    std::vector<Variant> variants;
    if (d.variants && d.numVariants > 0)
        for (uint32_t i = 0; i < d.numVariants; i++)
            variants.push_back({idOf(d.variants[i].dims), d.variants[i].kernelName,
                                d.variants[i].src,   d.variants[i].srcName,
                                d.variants[i].description,
                                d.variants[i].altKernelName,
                                d.variants[i].skipMsg,
                                d.variants[i].dims});
    else
        variants.push_back({idOf(d.dims), d.kernelName, d.src, d.srcName, nullptr,
                            nullptr, nullptr, {}});
    auto note = [](const char *text) { return text ? std::string(text) : std::string(); };

    if (d.skip)
    {
        for (const auto &v : variants)
            test.skip(v.label, ResultStatus::Unsupported,
                      d.skipMsg ? d.skipMsg : "Skipped", note(v.description), v.dims);
        return 0;
    }

    const uint32_t tgSize = d.threadsPerGroup ? d.threadsPerGroup : 256;
    const uint32_t outPerGroup = d.outElemsPerGroup ? d.outElemsPerGroup : tgSize;
    uint64_t globalThreads = mtlTargetGlobalThreads(dev.info);
    uint64_t bytesPerGroup = (uint64_t)outPerGroup * d.elemSize;
    uint64_t maxGroups  = dev.info.maxBufferLength / bytesPerGroup;
    uint64_t wantGroups = globalThreads / tgSize;
    uint32_t numGroups  = (uint32_t)((wantGroups < maxGroups) ? wantGroups : maxGroups);
    uint64_t bufferBytes = (uint64_t)numGroups * bytesPerGroup;

    id<MTLBuffer> outBuf = [dev.impl->device newBufferWithLength:bufferBytes
                                                         options:MTLResourceStorageModeShared];
    if (!outBuf)
    {
        for (const auto &v : variants)
            test.skip(v.label, ResultStatus::Error,
                      "Failed to allocate output buffer", note(v.description), v.dims);
        return -1;
    }

    MTLSize gridSize = MTLSizeMake(numGroups, 1, 1);
    MTLSize tgSizeM  = MTLSizeMake(tgSize, 1, 1);

    for (const auto &v : variants)
    {
        // One reading the hardware cannot take, in a test the rest of which it
        // can: the family stays one test and this row moves to the GUI's
        // unavailable section.
        if (v.skipMsg)
        {
            test.skip(v.label, ResultStatus::Unsupported, v.skipMsg,
                      note(v.description), v.dims);
            continue;
        }

        id<MTLComputePipelineState> pso = mtlGetPipeline(dev, v.src, v.srcName, v.kernelName);
        if (!pso)
        {
            test.skip(v.label, ResultStatus::Error, "Kernel compile failed",
                      note(v.description), v.dims);
            continue;
        }

        float us = mtlRunDispatches(dev, pso, outBuf, d.scalarArg, d.scalarSize, nil,
                                 gridSize, tgSizeM, warmupCount,
                                 cfg.targetTimeUs, forceIters ? specifiedIters : 0);
        uint64_t totalThreads = (uint64_t)numGroups * tgSize;
        float value = (float)((double)totalThreads * (double)d.workPerWI * 1e6 / us);

        // Race the affine chain and keep the faster reading.  A failure here is
        // not an error -- the squaring chain already produced one.
        if (v.altKernelName)
        {
            id<MTLComputePipelineState> altPso =
                mtlGetPipeline(dev, v.src, v.srcName, v.altKernelName);
            if (altPso)
            {
                float altUs = mtlRunDispatches(dev, altPso, outBuf, d.scalarArg, d.scalarSize,
                                               nil, gridSize, tgSizeM, warmupCount,
                                               cfg.targetTimeUs,
                                               forceIters ? specifiedIters : 0);
                if (altUs > 0.0f)
                {
                    float altValue = (float)((double)totalThreads * (double)d.workPerWI
                                             * 1e6 / altUs);
                    XPUPEAK_VLOG("%s %s: squaring chain %.1f, alt chain %.1f %s\n",
                                 openFamily(), v.label.c_str(), value,
                                 altValue, d.unit);
                    if (altValue > value * MAX_ALT_CHAIN_RATIO)
                        XPUPEAK_VLOG("%s %s: alt chain %.1fx faster -- rejecting it as a "
                                     "compiler fold\n", openFamily(),
                                     v.label.c_str(), altValue / value);
                    else if (altValue > value)
                        value = altValue;
                }
            }
        }

        test.emit(v.label, value, note(v.description).c_str(), v.dims);
    }

    return 0;
}

#endif // ENABLE_METAL
