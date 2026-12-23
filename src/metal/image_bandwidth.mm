#ifdef ENABLE_METAL
#include "mtl_internal.h"
#include <memory>

using xpupeak::Dim; namespace dim = xpupeak::dim;

namespace {

// One reading of either test: a pixel format, and the kernel that reads it.
struct FormatRow {
    const char       *kname;
    MTLPixelFormat    fmt;
    uint32_t          bytesPerPixel;
    const char       *note;
    dim::PixelFormat  px;     // the reading's pixel_format, an identity dim

    Dims dims() const { return {{Dim::PixelFormat, px}}; }
    // Each row's id is its pixel format's word (`rgba32f`).
    std::string id() const { return xpupeak::readingId(dims(), {Dim::PixelFormat}); }
};

// A texture of `row`'s format, `size` pixels square, filled with pseudo-random
// data to defeat hardware compression; nil where Metal refuses one.
id<MTLTexture> newTexture(id<MTLDevice> device, const FormatRow &row, NSUInteger size)
{
    MTLTextureDescriptor *td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:row.fmt
                                     width:size height:size mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    if (!tex)
        return nil;

    const NSUInteger numFloats = size * size * row.bytesPerPixel / sizeof(float);
    std::unique_ptr<float[]> staging(new float[numFloats]);
    populate(staging.get(), numFloats);
    [tex replaceRegion:MTLRegionMake2D(0, 0, size, size)
           mipmapLevel:0
             withBytes:staging.get()
           bytesPerRow:size * row.bytesPerPixel];
    return tex;
}

// Every row of a test, each over a texture of its own `size` pixels square:
// `rateOf` times the dispatch it is handed, whose groups of 256 threads each
// write one float a thread.  A row that could not be set up is skipped.
template <typename RateOf>
int runFormatRows(MetalDevice &dev, logger::TestScope &test, const std::vector<FormatRow> &rows,
                  const char *src, const char *srcName, NSUInteger size, uint32_t numGroups,
                  RateOf rateOf)
{
    const uint32_t tgSize = 256;
    auto skip = [&](const FormatRow &row, const char *reason) {
        test.skip(row.id(), ResultStatus::Error, reason, row.note, row.dims());
    };

    id<MTLBuffer> outBuf =
        [dev.impl->device newBufferWithLength:(uint64_t)numGroups * tgSize * sizeof(float)
                                      options:MTLResourceStorageModeShared];
    if (!outBuf)
    {
        for (const auto &row : rows)
            skip(row, "Output buffer alloc failed");
        return -1;
    }

    for (const auto &row : rows)
    {
        id<MTLTexture> tex = newTexture(dev.impl->device, row, size);
        if (!tex)
        {
            skip(row, "Texture alloc failed");
            continue;
        }
        id<MTLComputePipelineState> pso = mtlGetPipeline(dev, src, srcName, row.kname);
        if (!pso)
        {
            skip(row, "Kernel compile failed");
            continue;
        }
        const MtlDispatch d = {pso, tex, outBuf, nil, nullptr, 0,
                               MTLSizeMake(numGroups, 1, 1), MTLSizeMake(tgSize, 1, 1)};
        test.emit(row.id(), rateOf(row, d), row.note, row.dims());
    }
    return 0;
}

} // namespace

// ---------------------------------------------------------------------------
// Image (texture) bandwidth (Metal -- MTLTexture + sampler)
// ---------------------------------------------------------------------------

int MetalPeak::runImageBandwidth(MetalDevice &dev, benchmark_config_t &cfg)
{
    logger::TestSpec spec{"bps",
                          "Read bandwidth through the texture units, reading each pixel of an "
                          "image once.",
                          TestShape::Heterogeneous, "pixel format"};
    auto test = currentDeviceScope->beginTest(spec);

    const std::vector<FormatRow> rows = {
        { "image_bandwidth",       MTLPixelFormatRGBA32Float, 16,
          "Four fp32 channels, 16 bytes per pixel.", dim::PixelFormat::Rgba32f },
        { "image_bandwidth_half4", MTLPixelFormatRGBA16Float, 8,
          "Four fp16 channels, 8 bytes per pixel.", dim::PixelFormat::Rgba16f },
        { "image_bandwidth",       MTLPixelFormatRGBA8Unorm,  4,
          "Four 8-bit unorm channels, 4 bytes per pixel.", dim::PixelFormat::Rgba8 },
        { "image_bandwidth_r32f",  MTLPixelFormatR32Float,    4,
          "One fp32 channel, 4 bytes per pixel.", dim::PixelFormat::R32f },
    };

    // As many threads as read each pixel exactly once per launch, eliminating
    // cache reuse that inflates apparent bandwidth.
    const NSUInteger size = 4096;
    const uint32_t numGroups = (uint32_t)(size * size / IMAGE_FETCH_PER_WI / 256);

    return runFormatRows(dev, test, rows, mtl_kernels::image_bandwidth_src,
                         mtl_kernels::image_bandwidth_name, size, numGroups,
                         [&](const FormatRow &row, MtlDispatch d) {
        // Two walk orders are raced and the faster reported -- why, and why
        // neither can flatter the result: *Image walks* in
        // include/common/kernel-rules.md.
        int walk = 0;
        d.scalarArg = &walk;
        d.scalarSize = sizeof(walk);
        const unsigned int iters = mtlCalibrate(dev, d, warmupCount, cfg.targetTimeUs,
                                                forceIters ? specifiedIters : 0);
        const double bytes = (double)size * size * row.bytesPerPixel * iters;
        const float rowBps = (float)(bytes / mtlTimeBatch(dev, d, iters) * 1e6);
        walk = 1;
        const float colBps = (float)(bytes / mtlTimeBatch(dev, d, iters) * 1e6);
        XPUPEAK_VLOG("image-memory-bandwidth %s: row-major %.1f, column-major %.1f B/s\n",
                     row.id().c_str(), rowBps, colBps);
        return std::max(rowBps, colBps);
    });
}

// ---------------------------------------------------------------------------
// Texture sample rate (bilinear texels/s) -- TMU throughput, not bandwidth.
// A small cache-resident texture is sampled with forced-fractional bilinear
// coordinates, so the filter units are the limiter rather than DRAM (that is
// what image_bandwidth measures).  Apple's TBDR parts sustain very high
// filtered-fetch rates from the SLC; this row makes that visible.
// ---------------------------------------------------------------------------

int MetalPeak::runTextureSampleRate(MetalDevice &dev, benchmark_config_t &cfg)
{
    auto test = currentDeviceScope->beginTest(
        {"texels",
         "Bilinear-filtered texture samples per second, from a texture small "
         "enough to stay cached.",
         TestShape::Heterogeneous, "pixel format"});

    const std::vector<FormatRow> rows = {
        { "texture_sample_rgba8",   MTLPixelFormatRGBA8Unorm,  4,
          "Four 8-bit unorm channels, 4 bytes per texel.", dim::PixelFormat::Rgba8 },
        { "texture_sample_rgba16f", MTLPixelFormatRGBA16Float, 8,
          "Four fp16 channels, 8 bytes per texel.", dim::PixelFormat::Rgba16f },
    };

    const unsigned int SAMPLES_PER_WI = 64;   // must match texture_sample.metal
    const NSUInteger size = 1024;             // 4 MB rgba8 -- SLC-resident
    const uint32_t numGroups =
        std::max<uint32_t>((uint32_t)(mtlTargetGlobalThreads(dev.info) / 256), 1);

    return runFormatRows(dev, test, rows, mtl_kernels::texture_sample_src,
                         mtl_kernels::texture_sample_name, size, numGroups,
                         [&](const FormatRow &, const MtlDispatch &d) {
        const unsigned int iters = mtlCalibrate(dev, d, warmupCount, cfg.targetTimeUs,
                                                forceIters ? specifiedIters : 0);
        const float us = mtlTimeBatch(dev, d, iters) / (float)iters;
        return (float)((uint64_t)SAMPLES_PER_WI * numGroups * 256) / us * 1e6f;
    });
}

#endif // ENABLE_METAL
