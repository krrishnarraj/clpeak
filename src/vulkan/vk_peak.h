#ifndef XPUPEAK_VK_PEAK_H
#define XPUPEAK_VK_PEAK_H

#ifdef ENABLE_VULKAN

#include <vulkan/vulkan.h>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <bitset>
#include <common/common.h>
#include <common/logger.h>
#include <common/peak.h>
#include <common/inventory.h>
#include <vulkan/vulkan_backend.h>

struct CliOptions;       // forward decl
struct BackendInventory; // forward decl

// Convenience: defined if any cooperative-matrix shader compiled.  Used by
// vk_peak.cpp to gate extension / feature enablement and dispatch.
#if defined(VK_HAS_COOPMAT_FP8_E4M3) || defined(VK_HAS_COOPMAT_FP8_E5M2) || \
    defined(VK_HAS_COOPMAT_FP8_E4M3_F16ACC) || defined(VK_HAS_COOPMAT_FP8_E5M2_F16ACC)
#define VK_HAS_ANY_COOPMAT_FP8 1
#endif
#if defined(VK_HAS_COOPMAT_FP16) || defined(VK_HAS_COOPMAT_FP16_F16ACC) || defined(VK_HAS_COOPMAT_BF16) || defined(VK_HAS_COOPMAT_BF16_BF16ACC) || defined(VK_HAS_COOPMAT_INT8) || defined(VK_HAS_ANY_COOPMAT_FP8) || defined(VK_HAS_COOPMAT_FP32)
#define VK_HAS_ANY_COOPMAT 1
#endif

// One cooperative-matrix tile (subgroup scope) the driver advertised for a
// given dtype.  M/N/K are whatever it reported via
// vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR -- the shaders take these
// as specialization constants, so a single SPIR-V module runs any advertised
// shape (NVIDIA 8-bit types use K=32, fp16/bf16 use K=16, etc.).
struct coopmat_tile_t {
  uint32_t M = 0, N = 0, K = 0;
  // Subgroup width this tile was advertised at, or 0 when the device only has
  // the width-agnostic KHR query and we have no way to know.  The KHR list is
  // the union over every width the device supports, so a tile from it is not
  // necessarily valid at the width we pin -- see
  // VK_EXT_cooperative_matrix_maintenance1 in vk_peak.cpp.
  uint32_t subgroupSize = 0;
};

// Every tile advertised for one input/accumulator combination, best first
// (rankTiles in vk_peak.cpp).  The first is the one that runs; the rest are
// what runCoopMatrix falls back to, in order, when the driver refuses to
// build it.  Empty: none advertised.
using coopmat_tiles_t = std::vector<coopmat_tile_t>;

// "64x32x32", plus the width when the tile was advertised at one -- how a
// tile is named in notes and logs.
static inline std::string coopmatTileName(const coopmat_tile_t &t)
{
  std::string name = std::to_string(t.M) + "x" + std::to_string(t.N) + "x" +
                     std::to_string(t.K);
  if (t.subgroupSize)
    name += " at subgroup " + std::to_string(t.subgroupSize);
  return name;
}

// What the run's benchmarks need of a device.  What it shows is its
// DeviceDescription, built apart by vulkanDescribe() (vk_peak.cpp).
struct vk_device_info_t {
  std::string deviceName;
  // Which driver this is (VkPhysicalDeviceDriverProperties::driverID), 0 when
  // it does not say.  Not the vendor ID: one Adreno runs under Qualcomm's
  // driver or Mesa's Turnip, two different shader compilers, and a crash gate
  // (NOTES.md) keys on the compiler that crashes.
  VkDriverId driverID = (VkDriverId)0;

  unsigned int numCUs;            // 0 unless a vendor property reports it
  unsigned int maxWGSize;
  uint32_t maxWGCount;            // maxComputeWorkGroupCount[0]
  uint64_t maxAllocSize;          // maxStorageBufferRange
  uint64_t heapSize;              // device-local heap
  unsigned int maxClockFreq;      // not always available (0 if unknown)

  VkPhysicalDeviceType vkDeviceType;
  DeviceType deviceType = DeviceType::Unknown;
  uint32_t computeQueueFamily;

  // Optional feature / extension gates.  Every flag here is both "the device
  // reports it" and "we asked for it in vkCreateDevice": a SPIR-V capability
  // whose feature bit was not enabled is invalid usage, and drivers are free
  // to fault in their shader compiler rather than fail cleanly.
  bool int8DotProductSupported;   // VK_KHR_shader_integer_dot_product + shaderInt8
  bool int8Supported;             // VK_KHR_shader_float16_int8::shaderInt8
  bool float16Supported;          // VK_KHR_shader_float16_int8::shaderFloat16
  bool float64Supported;          // VkPhysicalDeviceFeatures::shaderFloat64
  bool bfloat16Supported;         // VK_KHR_shader_bfloat16::shaderBFloat16Type
  bool bfloat16CoopmatSupported;  // ...::shaderBFloat16CooperativeMatrix, which
                                  // the bf16 coopmat module's capability takes
  bool cooperativeMatrixSupported;// VK_KHR_cooperative_matrix + cooperativeMatrix
  bool vulkanMemoryModelDeviceScopeSupported; // vulkanMemoryModel itself is
                                  // implied by cooperativeMatrixSupported
  bool fp8Supported;              // VK_EXT_shader_float8 + shaderFloat8CoopMatrix
  bool calibratedTimestampsSupported; // VK_EXT_calibrated_timestamps
  bool coopmatMaintenance1Supported;  // VK_EXT_cooperative_matrix_maintenance1
                                  // + cooperativeMatrixProperties2.  Its query
                                  // takes a subgroup size and answers for that
                                  // width specifically, where the KHR one
                                  // reports the union over all widths.
  bool maintenance4Supported;     // VK_KHR_maintenance4 + maintenance4;
                                  // requested where present, not required.
                                  // It is the precondition for OpExecutionModeId
                                  // LocalSizeId (VUID-RuntimeSpirv-LocalSizeId-
                                  // 06434), which is how a specialized workgroup
                                  // size compiles at SPIR-V 1.6; the shaders
                                  // target 1.5, where the same GLSL becomes the
                                  // classic LocalSize mode plus a
                                  // gl_WorkGroupSize spec constant instead.

  // Subgroup sizing.  subgroupSize is what VkPhysicalDeviceSubgroupProperties
  // reports; min/max/subgroupSizeControl come from VK_EXT_subgroup_size_control.
  uint32_t subgroupSize;          // 0 = not reported
  uint32_t minSubgroupSize;       // 0 = no subgroup-size control
  uint32_t maxSubgroupSize;
  uint32_t maxComputeWorkgroupSubgroups; // 0 = no subgroup-size control
  bool     subgroupSizeControl;   // requiredSubgroupSize usable on compute
  bool     computeFullSubgroups;  // VK_EXT_subgroup_size_control's feature:
                                  // REQUIRE_FULL_SUBGROUPS usable on compute

  // The cooperative-matrix tiles advertised per dtype by
  // vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, best first.  We don't
  // assume a fixed shape: every subgroup-scope tile the driver advertises for
  // an input/accumulator combination is recorded here, and the coopmat
  // shaders take M/N/K as specialization constants so one SPIR-V module runs
  // any of them.  This is how fp8/int8 land on NVIDIA's K=32 tiles while
  // fp16/bf16 stay at K=16 -- no per-K shader variants needed.  Empty means
  // no matching subgroup-scope property was advertised.
  coopmat_tiles_t coopmatFP32;    // fp32 A/B,    fp32 C
  coopmat_tiles_t coopmatFP16;    // fp16 A/B,    fp32 C
  coopmat_tiles_t coopmatFP16F16; // fp16 A/B,    fp16 C -- a separate property,
                                  // and on GeForce a separate rate: consumer
                                  // parts run fp32 accumulation at half speed
  coopmat_tiles_t coopmatBF16;    // bf16 A/B,    fp32 C
  coopmat_tiles_t coopmatBF16BF16; // bf16 A/B,   bf16 C -- NVIDIA offers none
  coopmat_tiles_t coopmatFP8E4M3; // fp8 E4M3 A/B, fp32 C
  coopmat_tiles_t coopmatFP8E4M3F16; // fp8 E4M3 A/B, fp16 C -- on GeForce a
                                     // separate rate, as for fp16
  coopmat_tiles_t coopmatFP8E5M2; // fp8 E5M2 A/B, fp32 C
  coopmat_tiles_t coopmatFP8E5M2F16; // fp8 E5M2 A/B, fp16 C
  coopmat_tiles_t coopmatINT8;    // int8 A/B,    int32 C
};

// Dispatch-sizing helper used by runComputeKernel and several benchmark
// files (local_bandwidth, image_bandwidth, etc.).
static inline uint64_t targetVulkanGlobalThreads(const vk_device_info_t &info)
{
  if (info.numCUs > 0)
    return targetGlobalThreads(info.numCUs);

  // Mobile/integrated Vulkan drivers often do not expose a vendor CU-count
  // property.  The desktop 32M fallback can make the calibration probe itself
  // a multi-second dispatch on those GPUs, so start smaller and let timed
  // calibration batch more dispatches when the kernel is fast enough.
  if (info.vkDeviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
      info.vkDeviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
    return 2ULL << 20;

  return targetGlobalThreads(0);
}

// Cooperative-matrix shaders compute one MxN tile per *subgroup* and store it
// at the work-group's offset, so a work-group has to be exactly one subgroup:
// if the driver splits the 32-thread group into 2 (Intel SIMD16) or 4 (SIMD8)
// subgroups, every one of them redundantly computes the same tile into the
// same place and the reported rate comes out divided by that factor.  So the
// fix is to pin the stage's subgroup width to the work-group size wherever the
// device allows it -- NVIDIA, RDNA and Arc all do.
// Devices with no subgroup-size control, or whose subgroups can only be 64
// (CDNA/GCN), return 0, and runComputeKernel falls back to the width the
// device reports -- a no-op without size control.
// The width one coopmat work-group runs at.  32 unless overridden: it is what
// every device measured so far wants, and the shaders take it as a
// specialization constant so an override changes the work-group and the pinned
// subgroup together, keeping the one-subgroup-per-group invariant intact.
static inline uint32_t coopmatSubgroupWidth(const vk_device_info_t &info,
                                            uint32_t tileWidth)
{
  uint32_t want = tileWidth ? tileWidth : 32;
  if (info.subgroupSizeControl &&
      info.minSubgroupSize <= want && want <= info.maxSubgroupSize)
    return want;
  // No size control, or the width is out of range: run at whatever the device
  // says its subgroups are, so a group is still one subgroup.
  return info.subgroupSize ? info.subgroupSize : 32;
}

// The width to pin the stage to, or 0 when the device will not let us.
static inline uint32_t coopmatRequiredSubgroupSize(const vk_device_info_t &info,
                                                   uint32_t tileWidth)
{
  uint32_t want = tileWidth ? tileWidth : 32;
  if (info.subgroupSizeControl &&
      info.minSubgroupSize <= want && want <= info.maxSubgroupSize)
    return want;
  return 0;
}

// Every width a tile is timed at, coopmatSubgroupWidth()'s first.  A tile the
// driver advertised at a width runs at that width alone.  One from the
// width-agnostic KHR query leaves the width a guess -- that list is the union
// over every width the device supports, and nothing says the matrix unit is
// built around the widest.  Alchemist's DPAS is an 8-lane instruction: an Arc
// A380 (driver 8993, no maintenance1) read coopmat int8 at 22.0 TOPS pinned to
// 32, where joint_matrix, compiled to 8-wide sub-groups, read 31.0.  So each
// narrower width the device can pin is timed too, while it still divides the
// MxN tile spread across the lanes, and runCoopMatrix reports the fastest.
// Not wider ones: the guess already starts at 32.
static inline std::vector<uint32_t> coopmatSubgroupWidths(const vk_device_info_t &info,
                                                          const coopmat_tile_t &t)
{
  const uint32_t first = coopmatSubgroupWidth(info, t.subgroupSize);
  std::vector<uint32_t> widths(1, first);
  if (t.subgroupSize || !coopmatRequiredSubgroupSize(info, t.subgroupSize) ||
      info.minSubgroupSize == 0)
    return widths;
  for (uint32_t w = first / 2; w >= info.minSubgroupSize; w /= 2)
    if (((uint64_t)t.M * t.N) % w == 0)
      widths.push_back(w);
  return widths;
}

// Shared note for one reading of a vector-width sweep.  NOT for the int8-dot
// rows: those variants are independent chains -- see compute_int.cpp.
static inline const char *vkWidthNote(uint32_t width)
{
  switch (width)
  {
  case 1: return "Scalar, one value per thread.";
  case 2: return "2-wide vector per thread.";
  case 4: return "4-wide vector per thread.";
  case 8: return "8-wide vector per thread.";
  default: return "";
  }
}

// Runs `fn` as the scope it is declared in exits.  A test's setup declares
// one right after each object it makes, holding the call that frees it, so a
// setup failure returns having freed exactly what was made, newest first, as
// the test's own return does.  A handle whose create failed -- which that
// call leaves undefined -- is never read.
template <typename F>
class ScopeExit
{
public:
  explicit ScopeExit(F f) : fn(std::move(f)) {}
  ~ScopeExit() { fn(); }
  ScopeExit(const ScopeExit &) = delete;
  ScopeExit &operator=(const ScopeExit &) = delete;

private:
  F fn;
};

// Manages a single Vulkan device for benchmarking
class VulkanDevice
{
public:
  VkPhysicalDevice physicalDevice;
  VkDevice device;
  VkQueue computeQueue;
  VkCommandPool commandPool;
  vk_device_info_t info;

  VulkanDevice();
  ~VulkanDevice();

  bool init(VkInstance inst, VkPhysicalDevice physDev);
  void cleanup();

  // A buffer with memory of `memProps` bound to it.  On any failure both
  // handles come back VK_NULL_HANDLE, with nothing of it left allocated.
  bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags memProps,
                    VkBuffer &buffer, VkDeviceMemory &memory);

  // Create compute pipeline from SPIR-V.  specInfo (optional) supplies
  // specialization constants -- used by the coopmat shaders to bind the
  // selected M/N/K tile + loop count at pipeline-creation time.
  // requiredSubgroupSize (0 = leave it to the driver) pins the subgroup width
  // the stage is compiled for; only legal when info.subgroupSizeControl.
  // fullSubgroupsWgSize, when not 0, is the stage's local_size_x and asks for
  // VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, set where it
  // is legal (see the definition).
  bool createComputePipeline(const uint32_t *spirv, size_t spirvSize,
                             VkDescriptorSetLayout dsLayout,
                             VkPipelineLayout pipeLayout,
                             VkPipeline &pipeline,
                             const VkSpecializationInfo *specInfo = nullptr,
                             uint32_t requiredSubgroupSize = 0,
                             uint32_t fullSubgroupsWgSize = 0);

  // Whether createComputePipeline will pin a stage to this subgroup width
  // rather than drop the request: size control on compute, and the width
  // inside the device's range.
  bool canPinSubgroupSize(uint32_t width) const
  {
    return width && info.subgroupSizeControl &&
           width >= info.minSubgroupSize && width <= info.maxSubgroupSize;
  }

  // Submit a command buffer and wait.  Returns the worst VkResult seen
  // across vkQueueSubmit / vkQueueWaitIdle so callers can detect and skip
  // out-of-spec drivers (e.g. Adreno/Turnip silently losing the device on
  // shaders that use advertised-but-unsupported features).
  VkResult submitAndWait(VkCommandBuffer cmdBuf);

private:
  uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);
};

// Describes a single compute-peak benchmark: just the bits that differ
// between runComputeSP / MP / INT8-DP / etc.  The Vulkan
// scaffolding (buffer, descriptors, pipeline, dispatch loop, cleanup) is
// identical across all of them and lives in vkPeak::runComputeKernel.
//
// A benchmark can declare one or more *variants* (typically vector widths
// v1/v2/v4 matching the OpenCL kernels); they share the output buffer and
// descriptor set but each has its own SPIR-V module and metric row.  If
// variants == nullptr, runComputeKernel falls back to the single-variant
// (metricDims + spirv + spirvSize) fields.  A row's id is spelled from its
// own dims (reading_id.h): `x4`, `fp16 acc_fp16`.
struct vk_compute_variant_t
{
  const uint32_t *spirv;
  size_t spirvSize;
  const char *description;   // what this one reading means (nullptr = undocumented)

  // This reading's coordinates, beside the note that says the same in words:
  // `{{Dim::Width, 4}}` for a vector width, `{{Dim::Chains, 4}}` for int8_dp's
  // independent chains.  The test's own (its data type) are the desc's `dims`.
  Dims dims;

  // Second build of the same shader with the affine chain shape
  // (mad_chain.glsl).  When set, runComputeKernel times both and reports the
  // faster: no single chain shape reaches peak on every vendor, and picking
  // one costs Intel Alchemist or NVIDIA half its rate depending which.
  // nullptr = this variant has only the one shape.
  const uint32_t *altSpirv;
  size_t altSpirvSize;
};

struct vk_compute_desc_t
{
  // Reporting.  The test's id and title are its family's (the Benchmark
  // admitted around the runner), never the desc's.
  const char *unit;          // "flops" / "ops"

  // One or two plain-language sentences on what the test measures; travels to
  // logger::TestSpec::description (nullptr = undocumented).
  const char *description;

  // Whether the variants below are interchangeable forms of one measurement
  // (Homogeneous -- a vector-width sweep) or separate measurements sharing a
  // kernel shape (Heterogeneous -- a family of data types).  See
  // include/common/AGENTS.md.
  TestShape   shape;

  // What varies across the readings: "vector width", "data type".  Optional.
  const char *axis;

  // The coordinates every reading shares (logger::TestSpec::dims): a vector
  // family's data type, and its accumulator where that is not the family's
  // own (include/common/vocabulary.h).  Read only by a desc that opens its
  // own test.
  Dims dims;

  // Single-variant path only: what this one reading means, and the unit it is
  // measured in when that differs from the test's.  The unit override is what
  // lets the integer members of a data-type family share the test with the
  // floating-point ones instead of living in a `-int` twin.
  const char *metricDescription;
  const char *metricUnit;

  // Single-variant path only: this reading's coordinates -- a coopmat row's
  // data type and accumulator, and the tile it ran at -- on its row and on
  // every skip that stands in for it.
  Dims metricDims;

  // Single-variant shader (used when variants == nullptr), and the second
  // build raced against it the way a variant's alt is -- coopmat's four-
  // accumulator run.  nullptr: nothing to race.
  const uint32_t *spirv;
  size_t spirvSize;
  const uint32_t *altSpirv;
  size_t altSpirvSize;

  // Multi-variant shader list (takes precedence over single-variant fields)
  const vk_compute_variant_t *variants;
  uint32_t numVariants;

  // Scaling
  uint32_t workPerWI;        // matches the kernel's per-WI op budget
  uint32_t elemSize;         // output element size (sizeof float / int32 / ...)
  uint32_t wgSize;           // local_size_x in the shader; 0 => use default 256.
                             // Cooperative-matrix shaders use 32 (one
                             // subgroup -- see coopmatRequiredSubgroupSize).
  uint32_t requiredSubgroupSize; // the stage's subgroup width; 0 = the width the
                                 // device reports (see runComputeKernel).
  bool requireFullSubgroups;     // build with REQUIRE_FULL_SUBGROUPS where legal:
                                 // a SPIR-V 1.5 module using cooperative-matrix
                                 // instructions needs it (VUID-RuntimeSpirv-
                                 // OpTypeCooperativeMatrixKHR-10770).  coopmat.
  uint32_t outElemsPerWG;    // number of output buffer elements the shader
                             // writes per work-group.  0 => defaults to wgSize
                             // (one element per WI).  Coopmat shaders write an
                             // M*N tile (the selected tile's M*N) per WG.
  uint32_t globalDivisor;    // dispatch this many times fewer work-groups than
                             // the device would otherwise get (0 = 1), for a
                             // desc whose work-groups each do that many times
                             // the work -- coopmat's (kCoopGroupScale in
                             // coopmat.cpp).

  // Push-constant payload.  nullptr => no push constants bound.
  const void *pushData;
  uint32_t pushSize;

  // Optional specialization constants, applied to every variant's pipeline.
  // Used by the coopmat shaders to bind the selected M/N/K tile + loop count.
  // nullptr => none.
  const VkSpecializationInfo *specInfo;

  // Also time the variants' alt build pinned to half the subgroup width the
  // pipelines are pinned to, where the device offers it, and keep the faster
  // (see runComputeKernel).  The floating-point families set it -- Alchemist
  // runs their affine chain up to a third faster at SIMD16 than at the SIMD32
  // its driver needs for fp16's double rate -- and so does int8_dp, whose dot
  // chain an A380 ran ~23% faster at the SIMD16 its driver picks unpinned.
  bool raceHalfSubgroup;


  // Test to write into.  nullptr means "open one from the fields above" --
  // the ordinary case.  A family measured in several descs (every data type
  // its own #ifdef block) passes one scope instead, so the test opens and
  // closes once rather than once per reading.  The runner's --verbose lines
  // name the family either way (Peak::openFamily).
  logger::TestScope *scope;

  // Optional feature gate.  If skip==true, emit skipMsg and close the test.
  bool skip;
  const char *skipMsg;

  // Single-variant path only.  When set, a pipeline the driver refuses to
  // build is reported here and no row is emitted, because the caller has
  // another shape to offer -- runCoopMatrix walks the tiles the driver
  // advertised.  nullptr: a refusal is the row's error.
  bool *refused;

  // Single-variant path only.  When set, the reading is stored here instead of
  // emitted, and a build that could not run -- its buffer or its dispatch
  // failed -- leaves 0 instead of the row's error: the caller races several
  // builds of one reading and emits the fastest itself -- runCoopMatrix timing
  // a tile at each subgroup width it could run at.  A refusal to build still
  // goes to `refused`.
  float *reading;

  // With `reading` only.  When the reading is left at 0, the error its row
  // would have carried, for the caller to report if none of its builds ran.
  const char **failure;

  // Never retry a refused pinned build unpinned.  Set for a width raced beside
  // the one the stage would otherwise run at: unpinned, the driver would
  // choose a width of its own, which is another case and not this one.
  bool pinOnly;
};

// Top-level Vulkan benchmark runner
class vkPeak : public Peak
{
public:
  vkPeak();
  ~vkPeak();

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Vulkan;
  Backend backend() const override { return kBackend; }
  int runAll() override;

  // Individual benchmarks
  int runComputeSP(VulkanDevice &dev, benchmark_config_t &cfg);
#ifdef VK_HAS_COMPUTE_HP_V1
  int runComputeHP(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
#ifdef VK_HAS_COMPUTE_DP_V1
  int runComputeDP(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
#ifdef VK_HAS_COMPUTE_INT32_V1
  int runComputeInt32(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
#ifdef VK_HAS_COMPUTE_MP_V1
  int runComputeMP(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V1
  int runComputeInt8DP(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
#ifdef VK_HAS_COMPUTE_BF16_V1
  int runComputeBF16(VulkanDevice &dev, benchmark_config_t &cfg);
#endif
  // Cooperative matrix (tensor-core) umbrella -- runs each advertised dtype.
  int runCoopMatrix(VulkanDevice &dev, benchmark_config_t &cfg);
  int runGlobalBandwidth(VulkanDevice &dev, benchmark_config_t &cfg);
  int runLocalBandwidth(VulkanDevice &dev, benchmark_config_t &cfg);
  int runImageBandwidth(VulkanDevice &dev, benchmark_config_t &cfg);
  int runTransferBandwidth(VulkanDevice &dev, benchmark_config_t &cfg);
  int runKernelLatency(VulkanDevice &dev, benchmark_config_t &cfg);

  static BackendInventory enumerate();

private:
  VkInstance instance;
  std::vector<VkPhysicalDevice> physicalDevices;
  VkResult m_instanceResult = VK_SUCCESS;

  // VK_EXT_debug_utils messenger, when the loader offers the extension: what
  // the driver (or MoltenVK) has to say goes to the run log rather than only
  // to a console.  VK_NULL_HANDLE when unavailable.
  VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;

  bool initInstance();
  void cleanup();

  // Time a compute dispatch batched as `iters` dispatches, where `iters` is
  // calibrated from a one-shot warmup so the timed phase lands at
  // ~targetTimeUs.  Returns mean per-iter time in microseconds.  forcedIters
  // != 0 short-circuits calibration (matches --iters).
  //
  // serialize inserts a shader-memory barrier between the batched dispatches.
  // The global and image bandwidth tests need it: their byte count assumes
  // one pass over the buffer or image, and Vulkan otherwise lets consecutive
  // dispatches overlap, putting two passes over the same data in flight at
  // once.  The compute and local-memory tests pass false -- nothing there is
  // read twice, so the barrier would only cost them the tail overlap between
  // dispatches (~2% of the peak; a tenth of MoltenVK's local float reading).
  float runKernel(VulkanDevice &dev, VkPipeline pipeline,
                  VkPipelineLayout pipeLayout,
                  VkDescriptorSet descriptorSet,
                  uint32_t groupCountX,
                  unsigned int targetTimeUs, unsigned int forcedIters,
                  bool serialize,
                  const void *pushData = nullptr, uint32_t pushSize = 0);

  // Shared implementation of the single-buffer compute-peak pattern
  // used by every runCompute* benchmark.  Returns 0 on success (including
  // a clean skip) and -1 if buffer allocation itself failed.
  int runComputeKernel(VulkanDevice &dev, benchmark_config_t &cfg,
                       const vk_compute_desc_t &d);

  // Points to the current device scope during runAll().  Individual
  // benchmark methods use it to open TestScopes.
  logger::DeviceScope *currentDeviceScope = nullptr;
};

// Embedded SPIR-V shader data (generated at build time)
namespace vk_shaders {
  extern const uint32_t compute_sp_v1[];
  extern const size_t   compute_sp_v1_size;
#ifdef VK_HAS_COMPUTE_SP_V1_ALT
  extern const uint32_t compute_sp_v1_alt[];
  extern const size_t   compute_sp_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_SP_V2
  extern const uint32_t compute_sp_v2[];
  extern const size_t   compute_sp_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_SP_V2_ALT
  extern const uint32_t compute_sp_v2_alt[];
  extern const size_t   compute_sp_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_SP_V4
  extern const uint32_t compute_sp_v4[];
  extern const size_t   compute_sp_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_SP_V4_ALT
  extern const uint32_t compute_sp_v4_alt[];
  extern const size_t   compute_sp_v4_alt_size;
#endif

// -- second-build selection -------------------------------------------------
// A shader that includes one of the shared chain headers (shaders/
// mad_chain.glsl, coopmat_chain.glsl, dp4a_chain.glsl) is compiled a second
// time with that header's other shape; CompileShaders.cmake then defines
// VK_HAS_<NAME>_ALT.  VK_ALT_SHADER(name) expands to that build's
// (pointer, size) pair, or to (nullptr, 0) when the second build was skipped,
// so a variant table entry reads the same either way.  The #ifdefs cannot live
// inside the macro, hence one block per shader.
#define VK_ALT_SHADER(name) VK_ALT_##name

#ifdef VK_HAS_COMPUTE_SP_V1_ALT
  #define VK_ALT_compute_sp_v1 vk_shaders::compute_sp_v1_alt, vk_shaders::compute_sp_v1_alt_size
#else
  #define VK_ALT_compute_sp_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_SP_V2_ALT
  #define VK_ALT_compute_sp_v2 vk_shaders::compute_sp_v2_alt, vk_shaders::compute_sp_v2_alt_size
#else
  #define VK_ALT_compute_sp_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_SP_V4_ALT
  #define VK_ALT_compute_sp_v4 vk_shaders::compute_sp_v4_alt, vk_shaders::compute_sp_v4_alt_size
#else
  #define VK_ALT_compute_sp_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_HP_V1_ALT
  #define VK_ALT_compute_hp_v1 vk_shaders::compute_hp_v1_alt, vk_shaders::compute_hp_v1_alt_size
#else
  #define VK_ALT_compute_hp_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_HP_V2_ALT
  #define VK_ALT_compute_hp_v2 vk_shaders::compute_hp_v2_alt, vk_shaders::compute_hp_v2_alt_size
#else
  #define VK_ALT_compute_hp_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_HP_V4_ALT
  #define VK_ALT_compute_hp_v4 vk_shaders::compute_hp_v4_alt, vk_shaders::compute_hp_v4_alt_size
#else
  #define VK_ALT_compute_hp_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_DP_V1_ALT
  #define VK_ALT_compute_dp_v1 vk_shaders::compute_dp_v1_alt, vk_shaders::compute_dp_v1_alt_size
#else
  #define VK_ALT_compute_dp_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_DP_V2_ALT
  #define VK_ALT_compute_dp_v2 vk_shaders::compute_dp_v2_alt, vk_shaders::compute_dp_v2_alt_size
#else
  #define VK_ALT_compute_dp_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_DP_V4_ALT
  #define VK_ALT_compute_dp_v4 vk_shaders::compute_dp_v4_alt, vk_shaders::compute_dp_v4_alt_size
#else
  #define VK_ALT_compute_dp_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT32_V1_ALT
  #define VK_ALT_compute_int32_v1 vk_shaders::compute_int32_v1_alt, vk_shaders::compute_int32_v1_alt_size
#else
  #define VK_ALT_compute_int32_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT32_V2_ALT
  #define VK_ALT_compute_int32_v2 vk_shaders::compute_int32_v2_alt, vk_shaders::compute_int32_v2_alt_size
#else
  #define VK_ALT_compute_int32_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT32_V4_ALT
  #define VK_ALT_compute_int32_v4 vk_shaders::compute_int32_v4_alt, vk_shaders::compute_int32_v4_alt_size
#else
  #define VK_ALT_compute_int32_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_MP_V1_ALT
  #define VK_ALT_compute_mp_v1 vk_shaders::compute_mp_v1_alt, vk_shaders::compute_mp_v1_alt_size
#else
  #define VK_ALT_compute_mp_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_MP_V2_ALT
  #define VK_ALT_compute_mp_v2 vk_shaders::compute_mp_v2_alt, vk_shaders::compute_mp_v2_alt_size
#else
  #define VK_ALT_compute_mp_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_MP_V4_ALT
  #define VK_ALT_compute_mp_v4 vk_shaders::compute_mp_v4_alt, vk_shaders::compute_mp_v4_alt_size
#else
  #define VK_ALT_compute_mp_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_BF16_V1_ALT
  #define VK_ALT_compute_bf16_v1 vk_shaders::compute_bf16_v1_alt, vk_shaders::compute_bf16_v1_alt_size
#else
  #define VK_ALT_compute_bf16_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_BF16_V2_ALT
  #define VK_ALT_compute_bf16_v2 vk_shaders::compute_bf16_v2_alt, vk_shaders::compute_bf16_v2_alt_size
#else
  #define VK_ALT_compute_bf16_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_BF16_V4_ALT
  #define VK_ALT_compute_bf16_v4 vk_shaders::compute_bf16_v4_alt, vk_shaders::compute_bf16_v4_alt_size
#else
  #define VK_ALT_compute_bf16_v4 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V1_ALT
  #define VK_ALT_compute_int8_dp_v1 vk_shaders::compute_int8_dp_v1_alt, vk_shaders::compute_int8_dp_v1_alt_size
#else
  #define VK_ALT_compute_int8_dp_v1 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V2_ALT
  #define VK_ALT_compute_int8_dp_v2 vk_shaders::compute_int8_dp_v2_alt, vk_shaders::compute_int8_dp_v2_alt_size
#else
  #define VK_ALT_compute_int8_dp_v2 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V4_ALT
  #define VK_ALT_compute_int8_dp_v4 vk_shaders::compute_int8_dp_v4_alt, vk_shaders::compute_int8_dp_v4_alt_size
#else
  #define VK_ALT_compute_int8_dp_v4 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP32_ALT
  #define VK_ALT_coopmat_fp32 vk_shaders::coopmat_fp32_alt, vk_shaders::coopmat_fp32_alt_size
#else
  #define VK_ALT_coopmat_fp32 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP16_ALT
  #define VK_ALT_coopmat_fp16 vk_shaders::coopmat_fp16_alt, vk_shaders::coopmat_fp16_alt_size
#else
  #define VK_ALT_coopmat_fp16 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP16_F16ACC_ALT
  #define VK_ALT_coopmat_fp16_f16acc vk_shaders::coopmat_fp16_f16acc_alt, vk_shaders::coopmat_fp16_f16acc_alt_size
#else
  #define VK_ALT_coopmat_fp16_f16acc nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_BF16_ALT
  #define VK_ALT_coopmat_bf16 vk_shaders::coopmat_bf16_alt, vk_shaders::coopmat_bf16_alt_size
#else
  #define VK_ALT_coopmat_bf16 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_BF16_BF16ACC_ALT
  #define VK_ALT_coopmat_bf16_bf16acc vk_shaders::coopmat_bf16_bf16acc_alt, vk_shaders::coopmat_bf16_bf16acc_alt_size
#else
  #define VK_ALT_coopmat_bf16_bf16acc nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3_ALT
  #define VK_ALT_coopmat_fp8_e4m3 vk_shaders::coopmat_fp8_e4m3_alt, vk_shaders::coopmat_fp8_e4m3_alt_size
#else
  #define VK_ALT_coopmat_fp8_e4m3 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3_F16ACC_ALT
  #define VK_ALT_coopmat_fp8_e4m3_f16acc vk_shaders::coopmat_fp8_e4m3_f16acc_alt, vk_shaders::coopmat_fp8_e4m3_f16acc_alt_size
#else
  #define VK_ALT_coopmat_fp8_e4m3_f16acc nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2_ALT
  #define VK_ALT_coopmat_fp8_e5m2 vk_shaders::coopmat_fp8_e5m2_alt, vk_shaders::coopmat_fp8_e5m2_alt_size
#else
  #define VK_ALT_coopmat_fp8_e5m2 nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2_F16ACC_ALT
  #define VK_ALT_coopmat_fp8_e5m2_f16acc vk_shaders::coopmat_fp8_e5m2_f16acc_alt, vk_shaders::coopmat_fp8_e5m2_f16acc_alt_size
#else
  #define VK_ALT_coopmat_fp8_e5m2_f16acc nullptr, 0
#endif
#ifdef VK_HAS_COOPMAT_INT8_ALT
  #define VK_ALT_coopmat_int8 vk_shaders::coopmat_int8_alt, vk_shaders::coopmat_int8_alt_size
#else
  #define VK_ALT_coopmat_int8 nullptr, 0
#endif
#ifdef VK_HAS_COMPUTE_HP_V1
  extern const uint32_t compute_hp_v1[];
  extern const size_t   compute_hp_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_HP_V1_ALT
  extern const uint32_t compute_hp_v1_alt[];
  extern const size_t   compute_hp_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_HP_V2
  extern const uint32_t compute_hp_v2[];
  extern const size_t   compute_hp_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_HP_V2_ALT
  extern const uint32_t compute_hp_v2_alt[];
  extern const size_t   compute_hp_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_HP_V4
  extern const uint32_t compute_hp_v4[];
  extern const size_t   compute_hp_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_HP_V4_ALT
  extern const uint32_t compute_hp_v4_alt[];
  extern const size_t   compute_hp_v4_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V1
  extern const uint32_t compute_dp_v1[];
  extern const size_t   compute_dp_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V1_ALT
  extern const uint32_t compute_dp_v1_alt[];
  extern const size_t   compute_dp_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V2
  extern const uint32_t compute_dp_v2[];
  extern const size_t   compute_dp_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V2_ALT
  extern const uint32_t compute_dp_v2_alt[];
  extern const size_t   compute_dp_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V4
  extern const uint32_t compute_dp_v4[];
  extern const size_t   compute_dp_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_DP_V4_ALT
  extern const uint32_t compute_dp_v4_alt[];
  extern const size_t   compute_dp_v4_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V1
  extern const uint32_t compute_int32_v1[];
  extern const size_t   compute_int32_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V1_ALT
  extern const uint32_t compute_int32_v1_alt[];
  extern const size_t   compute_int32_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V2
  extern const uint32_t compute_int32_v2[];
  extern const size_t   compute_int32_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V2_ALT
  extern const uint32_t compute_int32_v2_alt[];
  extern const size_t   compute_int32_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V4
  extern const uint32_t compute_int32_v4[];
  extern const size_t   compute_int32_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_INT32_V4_ALT
  extern const uint32_t compute_int32_v4_alt[];
  extern const size_t   compute_int32_v4_alt_size;
#endif
  extern const uint32_t global_bandwidth_v1[];
  extern const size_t   global_bandwidth_v1_size;
#ifdef VK_HAS_GLOBAL_BANDWIDTH_V2
  extern const uint32_t global_bandwidth_v2[];
  extern const size_t   global_bandwidth_v2_size;
#endif
#ifdef VK_HAS_GLOBAL_BANDWIDTH_V4
  extern const uint32_t global_bandwidth_v4[];
  extern const size_t   global_bandwidth_v4_size;
#endif
  extern const uint32_t local_bandwidth_v1[];
  extern const size_t   local_bandwidth_v1_size;
  extern const uint32_t local_bandwidth_v2[];
  extern const size_t   local_bandwidth_v2_size;
  extern const uint32_t local_bandwidth_v4[];
  extern const size_t   local_bandwidth_v4_size;
  extern const uint32_t image_bandwidth_v1[];
  extern const size_t   image_bandwidth_v1_size;
  extern const uint32_t kernel_latency[];
  extern const size_t   kernel_latency_size;
#ifdef VK_HAS_COMPUTE_INT8_DP_V1
  extern const uint32_t compute_int8_dp_v1[];
  extern const size_t   compute_int8_dp_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V1_ALT
  extern const uint32_t compute_int8_dp_v1_alt[];
  extern const size_t   compute_int8_dp_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V2
  extern const uint32_t compute_int8_dp_v2[];
  extern const size_t   compute_int8_dp_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V2_ALT
  extern const uint32_t compute_int8_dp_v2_alt[];
  extern const size_t   compute_int8_dp_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V4
  extern const uint32_t compute_int8_dp_v4[];
  extern const size_t   compute_int8_dp_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V4_ALT
  extern const uint32_t compute_int8_dp_v4_alt[];
  extern const size_t   compute_int8_dp_v4_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V1
  extern const uint32_t compute_mp_v1[];
  extern const size_t   compute_mp_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V1_ALT
  extern const uint32_t compute_mp_v1_alt[];
  extern const size_t   compute_mp_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V2
  extern const uint32_t compute_mp_v2[];
  extern const size_t   compute_mp_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V2_ALT
  extern const uint32_t compute_mp_v2_alt[];
  extern const size_t   compute_mp_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V4
  extern const uint32_t compute_mp_v4[];
  extern const size_t   compute_mp_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_MP_V4_ALT
  extern const uint32_t compute_mp_v4_alt[];
  extern const size_t   compute_mp_v4_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V1
  extern const uint32_t compute_bf16_v1[];
  extern const size_t   compute_bf16_v1_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V1_ALT
  extern const uint32_t compute_bf16_v1_alt[];
  extern const size_t   compute_bf16_v1_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V2
  extern const uint32_t compute_bf16_v2[];
  extern const size_t   compute_bf16_v2_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V2_ALT
  extern const uint32_t compute_bf16_v2_alt[];
  extern const size_t   compute_bf16_v2_alt_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V4
  extern const uint32_t compute_bf16_v4[];
  extern const size_t   compute_bf16_v4_size;
#endif
#ifdef VK_HAS_COMPUTE_BF16_V4_ALT
  extern const uint32_t compute_bf16_v4_alt[];
  extern const size_t   compute_bf16_v4_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP16
  extern const uint32_t coopmat_fp16[];
  extern const size_t   coopmat_fp16_size;
#endif
#ifdef VK_HAS_COOPMAT_FP16_ALT
  extern const uint32_t coopmat_fp16_alt[];
  extern const size_t   coopmat_fp16_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP16_F16ACC
  extern const uint32_t coopmat_fp16_f16acc[];
  extern const size_t   coopmat_fp16_f16acc_size;
#endif
#ifdef VK_HAS_COOPMAT_FP16_F16ACC_ALT
  extern const uint32_t coopmat_fp16_f16acc_alt[];
  extern const size_t   coopmat_fp16_f16acc_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_BF16
  extern const uint32_t coopmat_bf16[];
  extern const size_t   coopmat_bf16_size;
#endif
#ifdef VK_HAS_COOPMAT_BF16_ALT
  extern const uint32_t coopmat_bf16_alt[];
  extern const size_t   coopmat_bf16_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_BF16_BF16ACC
  extern const uint32_t coopmat_bf16_bf16acc[];
  extern const size_t   coopmat_bf16_bf16acc_size;
#endif
#ifdef VK_HAS_COOPMAT_BF16_BF16ACC_ALT
  extern const uint32_t coopmat_bf16_bf16acc_alt[];
  extern const size_t   coopmat_bf16_bf16acc_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_INT8
  extern const uint32_t coopmat_int8[];       // M/N/K bound via spec constants
  extern const size_t   coopmat_int8_size;
#endif
#ifdef VK_HAS_COOPMAT_INT8_ALT
  extern const uint32_t coopmat_int8_alt[];
  extern const size_t   coopmat_int8_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3
  extern const uint32_t coopmat_fp8_e4m3[];
  extern const size_t   coopmat_fp8_e4m3_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3_ALT
  extern const uint32_t coopmat_fp8_e4m3_alt[];
  extern const size_t   coopmat_fp8_e4m3_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3_F16ACC
  extern const uint32_t coopmat_fp8_e4m3_f16acc[];
  extern const size_t   coopmat_fp8_e4m3_f16acc_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E4M3_F16ACC_ALT
  extern const uint32_t coopmat_fp8_e4m3_f16acc_alt[];
  extern const size_t   coopmat_fp8_e4m3_f16acc_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2
  extern const uint32_t coopmat_fp8_e5m2[];
  extern const size_t   coopmat_fp8_e5m2_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2_ALT
  extern const uint32_t coopmat_fp8_e5m2_alt[];
  extern const size_t   coopmat_fp8_e5m2_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2_F16ACC
  extern const uint32_t coopmat_fp8_e5m2_f16acc[];
  extern const size_t   coopmat_fp8_e5m2_f16acc_size;
#endif
#ifdef VK_HAS_COOPMAT_FP8_E5M2_F16ACC_ALT
  extern const uint32_t coopmat_fp8_e5m2_f16acc_alt[];
  extern const size_t   coopmat_fp8_e5m2_f16acc_alt_size;
#endif
#ifdef VK_HAS_COOPMAT_FP32
  extern const uint32_t coopmat_fp32[];
  extern const size_t   coopmat_fp32_size;
#endif
#ifdef VK_HAS_COOPMAT_FP32_ALT
  extern const uint32_t coopmat_fp32_alt[];
  extern const size_t   coopmat_fp32_alt_size;
#endif
}

#endif // ENABLE_VULKAN
#endif // XPUPEAK_VK_PEAK_H
