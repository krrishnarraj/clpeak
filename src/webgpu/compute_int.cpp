#include "wgsl_shaders.h"
#include "webgpu_peak.h"
#include <common/common.h>

using xpupeak::Dim; using xpupeak::DType;

// ---------------------------------------------------------------------------
// Integer compute benchmarks (WebGPU / WGSL).
// ---------------------------------------------------------------------------

int WebgpuPeak::runComputeInt32(WebgpuDevice &dev, benchmark_config_t &cfg)
{
  const int32_t params[4] = {4, 0, 0, 0};
  wgpu_compute_desc_t d;
  d.unit = "ops";
  d.description = "Peak 32-bit integer arithmetic rate.";
  d.shape = TestShape::Homogeneous;
  d.axis = "vector width";
  d.dims = {{Dim::Dtype, DType::Int32}};
  d.variants = {
    {wgpu_shaders::makeComputeInt32Wgsl(1, false),
     wgpuWidthNote(1), {{Dim::Width, 1}},
     wgpu_shaders::makeComputeInt32Wgsl(1, true)},
    {wgpu_shaders::makeComputeInt32Wgsl(2, false),
     wgpuWidthNote(2), {{Dim::Width, 2}},
     wgpu_shaders::makeComputeInt32Wgsl(2, true)},
    {wgpu_shaders::makeComputeInt32Wgsl(4, false),
     wgpuWidthNote(4), {{Dim::Width, 4}},
     wgpu_shaders::makeComputeInt32Wgsl(4, true)},
  };
  d.workPerWI = COMPUTE_INT_WORK_PER_WI;
  d.elemSize = sizeof(int32_t);
  d.uniformData = params;
  d.uniformSize = sizeof(params);
  return runComputeKernel(dev, cfg, d);
}

// The readings key beside Vulkan's and OpenCL's int8_dp: the same measurement,
// the rate of a 4x8 int8 dot product, through whatever the implementation
// makes of dot4I8Packed.  Where the GPU has the instruction it is the
// instruction; where it has none, what is measured is the implementation's
// lowering.
//
// Apple's GPUs are the second kind: MSL has no 4x8 dot.  An M1 Pro reads 0.64x
// Vulkan's rate here (macOS 27.2.1), and the gap is naga's lowering
// (wgpu-native 29.0.1.1), not this test.  It reads the bytes of the operand
// that changes every dot as `as_type<packed_char4>(v)[i]`, where Mesa's
// KosmicKrisp uses a shift pair; with those reads rewritten, WebGPU reads
// Vulkan's figure.
int WebgpuPeak::runComputeInt8DP(WebgpuDevice &dev, benchmark_config_t &cfg)
{
  const int32_t params[4] = {4, 0, 0, 0};
  wgpu_compute_desc_t d;
  d.unit = "ops";
  d.description = "Peak rate of the 4-way int8 dot-product instruction, without the matrix engine.";
  d.shape = TestShape::Homogeneous;
  d.axis = "chains in flight";
  d.dims = {{Dim::Dtype, DType::Int8}};
  d.variants = {
    {wgpu_shaders::makeComputeInt8DpWgsl(1, false),
     "One dependent chain of dot products.", {{Dim::Chains, 1}},
     wgpu_shaders::makeComputeInt8DpWgsl(1, true)},
    {wgpu_shaders::makeComputeInt8DpWgsl(2, false),
     "2 independent chains.", {{Dim::Chains, 2}},
     wgpu_shaders::makeComputeInt8DpWgsl(2, true)},
    {wgpu_shaders::makeComputeInt8DpWgsl(4, false),
     "4 independent chains.", {{Dim::Chains, 4}},
     wgpu_shaders::makeComputeInt8DpWgsl(4, true)},
  };
  d.workPerWI = COMPUTE_INT8_DP_WORK_PER_WI;
  d.elemSize = sizeof(int32_t);
  d.uniformData = params;
  d.uniformSize = sizeof(params);
  d.skip = !dev.info.packed4x8DotProductSupported;
  d.skipMsg = "packed_4x8_integer_dot_product WGSL feature not supported! Skipped";
  return runComputeKernel(dev, cfg, d);
}
