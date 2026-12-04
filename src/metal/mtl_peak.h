#ifndef XPUPEAK_MTL_PEAK_H
#define XPUPEAK_MTL_PEAK_H

#ifdef ENABLE_METAL

#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <common/common.h>
#include <common/logger.h>
#include <common/peak.h>
#include <common/inventory.h>
#include <metal/metal_backend.h>

struct CliOptions; // forward decl

// Forward-declare the implementation as opaque pointers so this header can
// be included from pure C++ TUs (entry.cpp).  All Objective-C / Metal
// types live behind these void* pimpls in mtl_peak.mm.
struct MetalDeviceImpl;
struct MetalPeakImpl;

struct mtl_device_info_t {
  DeviceType deviceType = DeviceType::Unknown;
  std::string deviceName;

  uint64_t recommendedMaxWorkingSetSize;  // ~ usable VRAM-equivalent
  uint64_t maxBufferLength;
  uint32_t maxThreadsPerThreadgroup;

  bool isAppleSilicon;            // macOS gate; iOS devices are Apple GPUs
  bool fp16Supported;             // always true on Apple silicon
  bool simdgroupMatrixFP16Supported; // M1+ (Apple7)
  bool simdgroupMatrixBF16Supported; // M3+ (Apple9)
  bool mpsGraphSupported;         // MPSGraph can wrap this device (false on the iOS Simulator)
  bool mpsGraphBF16Supported;     // MPSGraph bf16 matmul: MPSGraph + OS support + Apple9
  uint32_t appleFamily;           // largest MTLGPUFamilyApple<N> the device supports
  uint32_t gpuCoreCount;          // GPU core count (e.g. 8 on M1 base, 32 on M1 Max). 0 = unknown.
};

class MetalDevice
{
public:
  MetalDevice();
  ~MetalDevice();

  bool init(int devIndex);
  void cleanup();

  mtl_device_info_t info;

  // Opaque -- defined in mtl_peak.mm.
  MetalDeviceImpl *impl;
};

// Variant of one compute-peak kernel (matches the Vulkan / CUDA shape).
struct mtl_compute_variant_t
{
  const char *kernelName;          // function name inside the .metal source
  const char *src;                 // .metal source text (may be shared by sibling variants)
  const char *srcName;
  const char *description;         // what this one reading means (nullptr = undocumented)

  // Affine-chain twin inside the same source (mad_chain.metal).  When set,
  // runComputeKernel times both and reports the faster: no single chain shape
  // reaches peak on every vendor.  nullptr = this variant races nothing.
  const char *altKernelName;

  // Why this one reading could not be taken, when the rest of the test can
  // still run.  nullptr = measure it.  This is what lets a family of data
  // types live in one test on hardware that supports only some of them --
  // `mtl_compute_desc_t::skip` gates the whole test, this gates one reading.
  const char *skipMsg;

  // This reading's coordinates over the test's (include/common/AGENTS.md
  // § dims): its vector width, a matrix row's data type.  Carried on every
  // path, skips included, and its id spelled from them (`x4`, `bf16`).
  Dims dims;
};

struct mtl_compute_desc_t
{
  // The test's id and title are its family's (the Benchmark admitted around
  // the runner).  `variant` names the mechanism where the family is reached
  // through one -- "simdgroup_matrix" -- and is nullptr for a vector family.
  const char *variant;
  const char *unit;                // "flops" / "ops"

  // One or two sentences on what the test measures; travels to
  // logger::TestSpec::description (nullptr = undocumented).
  const char *description;

  // Whether the variants below are interchangeable forms of one measurement
  // (Homogeneous -- a vector-width sweep) or separate measurements that only
  // share a kernel shape (Heterogeneous -- a family of data types).  See
  // include/common/AGENTS.md.
  TestShape   shape;

  // What varies across the variants: "vector width", "data type".  Optional.
  const char *axis;

  // Single-variant fallback: the test's one reading, its id its data type.
  const char *kernelName;
  const char *src;
  const char *srcName;

  // Multi-variant.
  const mtl_compute_variant_t *variants;
  uint32_t numVariants;

  uint32_t workPerWI;
  uint32_t elemSize;
  uint32_t threadsPerGroup;        // 0 => default 256.  Simdgroup tests use 32.
  uint32_t outElemsPerGroup;       // 0 => threadsPerGroup.

  // Scalar A passed at buffer index 1 (output buffer is index 0).
  const void *scalarArg;
  uint32_t    scalarSize;

  bool        skip;
  const char *skipMsg;

  // What every reading shares -- a vector test's data type, a matrix test's
  // tile -- and the test's method revision; both travel to logger::TestSpec.
  Dims dims;
  int  revision = 1;
};

class MetalPeak : public Peak
{
public:
  MetalPeak();
  ~MetalPeak();

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Metal;
  Backend backend() const override { return kBackend; }
  static BackendInventory enumerate();
  int runAll() override;

  int runComputeSP(MetalDevice &dev, benchmark_config_t &cfg);
  int runComputeHP(MetalDevice &dev, benchmark_config_t &cfg);
  int runComputeMP(MetalDevice &dev, benchmark_config_t &cfg);

  int runGlobalBandwidth(MetalDevice &dev, benchmark_config_t &cfg);
  int runKernelLatency(MetalDevice &dev, benchmark_config_t &cfg);
  int runSimdgroupMatrix(MetalDevice &dev, benchmark_config_t &cfg);
  int runMpsGemm(MetalDevice &dev, benchmark_config_t &cfg);
  int runMpsAttention(MetalDevice &dev, benchmark_config_t &cfg);
  int runLocalBandwidth(MetalDevice &dev, benchmark_config_t &cfg);
  int runImageBandwidth(MetalDevice &dev, benchmark_config_t &cfg);
  int runTextureSampleRate(MetalDevice &dev, benchmark_config_t &cfg);

  // Internal -- exposed only so they can be reached from mtl_peak.mm without
  // an extra friend declaration.
  MetalPeakImpl *impl;

  logger::DeviceScope *currentDeviceScope = nullptr;

private:
  int runComputeKernel(MetalDevice &dev, benchmark_config_t &cfg,
                       const mtl_compute_desc_t &d);
};

// Embedded Metal kernel source text (generated at build time by
// embed_metal_kernels()).  One pair of externs per .metal file.
namespace mtl_kernels {
  extern const char *compute_sp_src;
  extern const char *compute_sp_name;
  extern const char *compute_hp_src;
  extern const char *compute_hp_name;
  extern const char *compute_mp_src;
  extern const char *compute_mp_name;

  extern const char *global_bandwidth_src;
  extern const char *global_bandwidth_name;
  extern const char *kernel_latency_src;
  extern const char *kernel_latency_name;
  extern const char *simdgroup_matrix_fp16_src;
  extern const char *simdgroup_matrix_fp16_name;
  extern const char *simdgroup_matrix_bf16_src;
  extern const char *simdgroup_matrix_bf16_name;
  extern const char *local_bandwidth_src;
  extern const char *local_bandwidth_name;
  extern const char *image_bandwidth_src;
  extern const char *image_bandwidth_name;
  extern const char *texture_sample_src;
  extern const char *texture_sample_name;

}

#endif // ENABLE_METAL
#endif // XPUPEAK_MTL_PEAK_H
