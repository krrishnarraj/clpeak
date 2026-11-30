#ifdef ENABLE_WEBGPU

#include "wgsl_shaders.h"
#include <webgpu/webgpu_peak.h>
#include <common/common.h>

using xpupeak::Dim; using xpupeak::DType;

// ---------------------------------------------------------------------------
// Floating-point compute benchmarks (WebGPU / WGSL).
//
// Revision 2: each family races its multiply-add spelled as fma() and as the
// contracted a*b + c, where it had one spelling -- fp32 and mixed precision
// read half their rate under fma() on Dawn over D3D12 (wgsl_shaders.h).
// ---------------------------------------------------------------------------

namespace
{

const char *const kFmaFirst[2] = {"fma()", "a*b + c"};
const char *const kContractedFirst[2] = {"a*b + c", "fma()"};

// One vector width's variant: both chain shapes, in the spelling the family
// starts from and in the other.  `make(width, alt, useFma)` writes one shader.
template <typename Make>
wgpu_compute_variant_t raceVariant(const char *label, uint32_t width,
                                   bool fmaFirst, Make make)
{
  wgpu_compute_variant_t v{label, make(width, false, fmaFirst),
                           wgpuWidthNote(width), {{Dim::Width, width}},
                           make(width, true, fmaFirst)};
  v.otherWgsl = make(width, false, !fmaFirst);
  v.otherAltWgsl = make(width, true, !fmaFirst);
  return v;
}

} // namespace

int WebgpuPeak::runComputeSP(WebgpuDevice &dev, benchmark_config_t &cfg)
{
  const float params[4] = {1.3f, 0.0f, 0.0f, 0.0f};
  wgpu_compute_desc_t d;
  d.title = "Single-precision compute";
  d.resultTag = "single_precision_compute";
  d.unit = "flops";
  d.description = "Peak fp32 arithmetic rate of the device's ALUs, with no memory traffic.";
  d.shape = TestShape::Homogeneous;
  d.axis = "vector width";
  d.dims = {{Dim::Dtype, DType::Fp32}};
  d.revision = 2;
  d.spelling[0] = kFmaFirst[0];
  d.spelling[1] = kFmaFirst[1];
  auto make = [](uint32_t w, bool alt, bool fma)
  { return wgpu_shaders::makeComputeFpWgsl(wgpu_shaders::ScalarType::F32, w, alt, fma); };
  d.variants = {
    raceVariant("float", 1, true, make),
    raceVariant("float2", 2, true, make),
    raceVariant("float4", 4, true, make),
  };
  d.workPerWI = COMPUTE_FP_WORK_PER_WI;
  d.elemSize = sizeof(float);
  d.uniformData = params;
  d.uniformSize = sizeof(params);
  return runComputeKernel(dev, cfg, d);
}

int WebgpuPeak::runComputeHP(WebgpuDevice &dev, benchmark_config_t &cfg)
{
  const float params[4] = {1.3f, 0.0f, 0.0f, 0.0f};
  wgpu_compute_desc_t d;
  d.title = "Half-precision compute fp16xfp16+fp16";
  d.resultTag = "half_precision_compute";
  d.unit = "flops";
  d.description = "Peak fp16 arithmetic rate, with fp16 inputs and accumulator.";
  d.shape = TestShape::Homogeneous;
  d.axis = "vector width";
  d.dims = {{Dim::Dtype, DType::Fp16}};
  d.revision = 2;
  d.spelling[0] = kContractedFirst[0];
  d.spelling[1] = kContractedFirst[1];
  auto make = [](uint32_t w, bool alt, bool fma)
  { return wgpu_shaders::makeComputeFpWgsl(wgpu_shaders::ScalarType::F16, w, alt, fma); };
  d.variants = {
    raceVariant("half", 1, false, make),
    raceVariant("half2", 2, false, make),
    raceVariant("half4", 4, false, make),
  };
  d.workPerWI = COMPUTE_FP_WORK_PER_WI;
  d.elemSize = sizeof(float);
  d.uniformData = params;
  d.uniformSize = sizeof(params);
  d.skip = !dev.info.float16Supported;
  d.skipMsg = "shader-f16 feature not supported! Skipped";
  return runComputeKernel(dev, cfg, d);
}

int WebgpuPeak::runComputeMP(WebgpuDevice &dev, benchmark_config_t &cfg)
{
  const float params[4] = {1.3f, 0.0f, 0.0f, 0.0f};
  wgpu_compute_desc_t d;
  d.title = "Mixed-precision compute fp16xfp16+fp32";
  d.resultTag = "mixed_precision_compute";
  d.unit = "flops";
  d.description = "Peak rate of fp16 multiplies accumulated in fp32, without the matrix engine.";
  d.shape = TestShape::Homogeneous;
  d.axis = "vector width";
  // The fp32 accumulator is what the family means, so it is its default.
  d.dims = {{Dim::Dtype, DType::Fp16}};
  d.revision = 2;
  d.spelling[0] = kFmaFirst[0];
  d.spelling[1] = kFmaFirst[1];
  auto make = [](uint32_t w, bool alt, bool fma)
  { return wgpu_shaders::makeComputeMpWgsl(w, alt, fma); };
  d.variants = {
    raceVariant("mp", 1, true, make),
    raceVariant("mp2", 2, true, make),
    raceVariant("mp4", 4, true, make),
  };
  d.workPerWI = COMPUTE_FP_WORK_PER_WI;
  d.elemSize = sizeof(float);
  d.uniformData = params;
  d.uniformSize = sizeof(params);
  d.skip = !dev.info.float16Supported;
  d.skipMsg = "shader-f16 feature not supported! Skipped";
  return runComputeKernel(dev, cfg, d);
}

#endif // ENABLE_WEBGPU
