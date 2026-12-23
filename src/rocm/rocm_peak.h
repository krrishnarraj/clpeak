#ifndef XPUPEAK_ROCM_PEAK_H
#define XPUPEAK_ROCM_PEAK_H

#ifdef ENABLE_ROCM

#include <hip/hip_runtime.h>
#include <common/common.h>
#include <common/inventory.h>
#include <common/logger.h>
#include <common/peak.h>
#include <rocm/rocm_backend.h>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct CliOptions;

// One embedded kernel: a precompiled HIP code-object bundle (hipcc --genco at
// build time) plus its file stem for diagnostics.  Defined fully at the bottom
// of this header; forward-declared so the descriptor structs can point at it.
namespace rocm_kernels { struct Blob; }

struct rocm_device_info_t {
  std::string deviceName;
  std::string archName;

  DeviceType deviceType = DeviceType::Unknown;

  int numCUs = 0;
  int maxThreadsPerBlock = 0;
  uint64_t totalGlobalMem = 0;
  int clockRateKHz = 0;
  // hipDeviceProp_t::l2CacheSize -- the last level of cache HIP reports in
  // front of device memory (the MALL / Infinity Cache is not included).  0 when
  // the driver does not report one.
  uint64_t l2CacheSize = 0;
  // hipDeviceProp_t::integrated -- an APU whose "device memory" is system RAM.
  // The global-bandwidth working set must not be sized off it (see
  // benchmark_config_t::forDevice).
  bool integrated = false;
  int warpSize = 0;

  bool fp16Supported = false;
  bool bf16Supported = false;
};

// A kernel resolved from an embedded code object, or why it could not be:
// when `fn` is null, `status` and `reason` are what its reading reports.
struct RocmKernel
{
  hipFunction_t fn = nullptr;
  ResultStatus status = ResultStatus::Error;
  std::string reason;
  explicit operator bool() const { return fn != nullptr; }
};

class RocmDevice
{
public:
  int deviceIndex;
  hipStream_t stream;
  rocm_device_info_t info;

  // Whether this build carries code for the device's gfx arch at all.  False
  // for a GPU missing from the arch list the kernels were compiled for, or
  // newer than it: none of XpuPeak's own kernels can run on such a GPU.
  bool archCovered = true;

  // Why init() returned false: the HIP call and its error.
  std::string initError;

  RocmDevice();
  ~RocmDevice();

  bool init(int devIndex);
  void cleanup();

  // Load a precompiled code-object bundle into a module (the HIP runtime picks
  // the slice matching this device's gfx arch), then resolve a named kernel.
  // Caches by blob-data pointer; needs only the HIP runtime at run time -- no
  // HIPRTC, no ROCm headers.
  //
  // A bundle with no slice for this arch is read off its header rather than
  // learnt from a failed load, which HIP reports no differently from a corrupt
  // image.  If the build covers the arch, the kernel's arch group left it out
  // because the GPU lacks the instruction: the reading is `notBuilt`,
  // Unsupported.  If the build has no code for this GPU at all, it is an Error
  // naming the arch.  A slice that is present but will not load is an Error
  // with HIP's reason; details go to XPUPEAK_VLOG.
  RocmKernel getKernel(const rocm_kernels::Blob &blob, const char *kernelName,
                       const char *notBuilt = nullptr);

private:
  enum class Slice { Present, Absent, Unknown };
  Slice sliceFor(const rocm_kernels::Blob &blob) const;

  std::unordered_map<const void *, hipModule_t> moduleCache;
  std::string archBase;   // gcnArchName without its feature flags
};

// Shared note for one reading of a vector-width sweep.  NOT for the int8-dot
// rows: those are independent chains, documented where they are declared.
// Nor for half2, a packed instruction rather than a vector (compute_float.cpp).
static inline const char *rocmWidthNote(uint32_t width)
{
  switch (width)
  {
  case 1: return "Scalar, one value per thread.";
  case 2: return "2-wide vector per thread.";
  case 4: return "4-wide vector per thread.";
  default: return "";
  }
}

static inline const char *hipErrStr(hipError_t r)
{
  const char *s = hipGetErrorString(r);
  return s ? s : "unknown HIP error";
}

// The gfx processor in a gcnArchName or a bundle's target id, without the
// feature flags after it: "gfx942" of "gfx942:sramecc+:xnack-".
static inline std::string rocmArchBase(const std::string &archName)
{
  return archName.substr(0, archName.find(':'));
}

// The data type a matrix row's operands are in on `archBase` (gfx942, no
// feature suffix), where the row names `type`.  Only fp8 depends on the GPU:
// CDNA3 (gfx94x) has only its FNUZ encodings -- no negative zero, NaN at 0x80,
// exponent bias one higher -- and CDNA4 and RDNA4 the OCP ones, which are what
// a row names (fp8_e4m3, fp8_e5m2).
static inline xpupeak::DType rocmFp8Format(xpupeak::DType type, const std::string &archBase)
{
  using xpupeak::DType;
  if (archBase.compare(0, 5, "gfx94") != 0) return type;
  if (type == DType::Fp8E4m3) return DType::Fp8E4m3Fnuz;
  if (type == DType::Fp8E5m2) return DType::Fp8E5m2Fnuz;
  return type;
}

// A matrix instruction's shape as a reading's `tile`: "16x16x32" (M x N x K).
static inline std::string rocmTile(uint32_t M, uint32_t N, uint32_t K)
{
  return std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
}

struct rocm_compute_variant_t
{
  const char *kernelName;
  const rocm_kernels::Blob *blob;
  const char *description;   // what this one reading means (nullptr = undocumented)

  // This reading's coordinates over the test's (include/common/AGENTS.md
  // § dims): a vector width, a chain count.  Carried on every path, and its
  // id spelled from them (`x4`).
  Dims dims;
};

struct rocm_compute_desc_t
{
  // The test's id and title are its family's (the Benchmark admitted around
  // the runner), never the desc's.
  const char *unit;              // "flops" / "ops"

  // One or two sentences on what the test measures; travels to
  // logger::TestSpec::description (nullptr = undocumented).
  const char *description;

  // Whether the variants below are interchangeable forms of one measurement
  // (Homogeneous -- a vector-width sweep) or separate measurements sharing a
  // kernel shape (Heterogeneous).  See include/common/AGENTS.md.
  TestShape   shape;

  // What varies across the readings: "vector width", "data type".  Optional.
  const char *axis;

  Dims        metricDims;        // single-variant path: its reading's coordinates
  const char *kernelName;
  const rocm_kernels::Blob *blob;

  const rocm_compute_variant_t *variants;
  uint32_t numVariants;

  uint32_t workPerWI;
  uint32_t elemSize;
  uint32_t blockSize;
  uint32_t outElemsPerBlock;

  const void *scalarArg;
  uint32_t    scalarSize;

  bool        skip;
  const char *skipMsg;

  // Why a GPU the build covers has no slice of this kernel -- its arch group
  // leaves out parts without the instruction.  nullptr for kernels built for
  // every covered arch.
  const char *notBuilt;

  // What every reading shares -- a vector test's data type -- and the test's
  // method revision; both travel to logger::TestSpec.
  Dims dims;
  int  revision = 1;
};

// The kernel behind one row of a matrix-core test: WMMA's, MFMA's or rocWMMA's.
struct rocm_matrix_kernel_t
{
  const rocm_kernels::Blob *blob;
  const char *kernelName;
  // Why a GPU the kernel's arch group leaves out has no slice of it.
  const char *notBuilt;
  uint32_t M, N, K;         // the instruction's tile; K is dense-equivalent on a sparse row
  uint32_t perWave;         // matrix instructions one wave issues
  uint32_t blockSize;       // threads in a block, which is one wave
  uint32_t outPerBlock;     // fp32 or int32 values a block writes
};

class RocmPeak : public Peak
{
public:
  RocmPeak();
  ~RocmPeak();

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Rocm;
  Backend backend() const override { return kBackend; }
  int runAll() override;

  static BackendInventory enumerate();
  // The ROCm release the build used ("ROCm 7.2.3"): build.backends[].sdk.
  static std::string buildSdk();

  int runComputeSP(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeHP(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeDP(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeMP(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeBF16(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeInt32(RocmDevice &dev, benchmark_config_t &cfg);
  int runComputeInt8DP(RocmDevice &dev, benchmark_config_t &cfg);

  int runWmma(RocmDevice &dev, benchmark_config_t &cfg);
  int runRocwmma(RocmDevice &dev, benchmark_config_t &cfg);
  int runMfma(RocmDevice &dev, benchmark_config_t &cfg);
  int runRocblas(RocmDevice &dev, benchmark_config_t &cfg);
  int runHipblasLt(RocmDevice &dev, benchmark_config_t &cfg);
  int runGlobalBandwidth(RocmDevice &dev, benchmark_config_t &cfg);
  int runLocalBandwidth(RocmDevice &dev, benchmark_config_t &cfg);
  int runImageBandwidth(RocmDevice &dev, benchmark_config_t &cfg);
  int runTransferBandwidth(RocmDevice &dev, benchmark_config_t &cfg);

  int runKernelLatency(RocmDevice &dev, benchmark_config_t &cfg);

private:
  bool initialised;
  std::vector<int> devIndices;
  hipError_t m_initResult = hipSuccess;
  logger::DeviceScope *currentDeviceScope = nullptr;

  bool initRuntime();

  // Time work batched on dev.stream: `submit` queues one launch or copy and
  // returns HIP's answer, `what` is its name for the log.  The batch is
  // calibrated from one timed submit so it lands at ~targetTimeUs;
  // forcedIters != 0 short-circuits that (matches --iters).  Returns the mean
  // microseconds per submit, or -1 where HIP refused a call (its error is on
  // XPUPEAK_VLOG), which the caller reports as an Error row.
  float timeOnStream(RocmDevice &dev, const char *what,
                     const std::function<hipError_t()> &submit,
                     unsigned int targetTimeUs, unsigned int forcedIters);

  // timeOnStream() of one kernel's launches.
  float runKernel(RocmDevice &dev, hipFunction_t fn,
                  uint32_t blocks, uint32_t blockSize, void **args,
                  unsigned int targetTimeUs, unsigned int forcedIters);

  int runComputeKernel(RocmDevice &dev, benchmark_config_t &cfg,
                       const rocm_compute_desc_t &d);

  // Size, launch and report one row of a matrix-core test: its rate, or why
  // there is none, under `id` with `opts`.
  void runMatrixRow(RocmDevice &dev, benchmark_config_t &cfg, logger::TestScope &test,
                    const rocm_matrix_kernel_t &mk, const std::string &id,
                    const logger::EmitOptions &opts);
};

// Embedded HIP kernel code objects (hipcc-compiled at build time, generated
// into rocm_kernels_generated by EmbedRocmKernels.cmake).
namespace rocm_kernels {
  struct Blob {
    const unsigned char *data;   // code-object bundle bytes
    unsigned int         len;    // byte count
    const char          *name;   // file stem, e.g. "compute_sp.hip"
  };

  extern const Blob compute_sp;
  extern const Blob compute_hp;
  extern const Blob compute_dp;
  extern const Blob compute_mp;
  extern const Blob compute_bf16;
  extern const Blob compute_int32;
  extern const Blob compute_int8_dp;
  extern const Blob wmma_fp16;
  extern const Blob wmma_bf16;
  extern const Blob wmma_fp8;
  extern const Blob wmma_int8;
  extern const Blob rocwmma_fp16;
  extern const Blob rocwmma_int8;
  extern const Blob mfma_fp16;
  extern const Blob mfma_bf16;
  extern const Blob mfma_int8;
  extern const Blob mfma_fp8;
  extern const Blob mfma_mxfp4;
  extern const Blob smfmac_fp16;
  extern const Blob smfmac_bf16;
  extern const Blob smfmac_int8;
  extern const Blob smfmac_fp8;
  extern const Blob global_bandwidth;
  extern const Blob local_bandwidth;
  extern const Blob image_bandwidth;
  extern const Blob kernel_latency;
}

#endif // ENABLE_ROCM
#endif // XPUPEAK_ROCM_PEAK_H
