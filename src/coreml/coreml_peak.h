#ifndef XPUPEAK_COREML_PEAK_H
#define XPUPEAK_COREML_PEAK_H

#ifdef ENABLE_COREML

#include <common/ml/answer_check.h>
#include <common/arith_proof.h>
#include <common/common.h>
#include <common/inventory.h>
#include <common/logger.h>
#include <common/ml/ml_block.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_ladder.h>
#include <common/peak.h>
#include <coreml/coreml_backend.h>

#include <map>
#include <string>
#include <tuple>
#include <vector>

struct CliOptions;
enum class CoremlWeight;   // src/coreml/coreml_model.h

// Which piece of silicon a Core ML compute device is.  Core ML has no
// exclusive mode -- every configuration keeps the CPU as a fallback -- so a
// "device" here is the strictest MLComputeUnits request that prefers it, and
// the compute plan (coreml_session.h) proves per operation that the request
// was honoured.
enum class CoremlDeviceKind { NeuralEngine, Gpu, Cpu };

// One benchmarkable device of this backend: an entry of MLAllComputeDevices(),
// presented the way the ONNX backend presents an execution provider.  Running
// the same micro-graphs on the Neural Engine, the GPU and the CPU through one
// framework is what makes the three comparable on one machine -- and the ANE
// is reachable through no other public API at all.
struct coreml_device_info_t
{
  CoremlDeviceKind kind = CoremlDeviceKind::Cpu;
  // What the hardware is called (include/common/hardware_names.h): "Apple
  // Neural Engine", the GPU's Metal name ("Apple M1 Pro"), "CPU".
  std::string displayName;
  std::string typeStr;       // "NPU" / "GPU" / "CPU"
  DeviceType deviceType = DeviceType::Unknown;
  int coreCount = 0;         // ANE only
  int gpuIndex = -1;         // index into MTLCopyAllDevices order, GPU only
  // The Metal device's registry ID, which links this device to the Metal
  // backend's view of the same GPU, and whether its memory is unified.
  // GPU only.
  uint64_t gpuRegistryId = 0;
  bool gpuUnifiedMemory = false;
};

class CoreMLPeak : public Peak
{
public:
  CoreMLPeak();
  ~CoreMLPeak() override;

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Coreml;
  Backend backend() const override { return kBackend; }
  void applyOptions(const CliOptions &opts) override;
  int runAll() override;

  static BackendInventory enumerate();

  // Per-benchmark entry points (one .cpp each, like the other backends).
  int runGemm(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runNumericError(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runConv(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runBlock(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runMemoryBandwidth(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runTransferBandwidth(const coreml_device_info_t &dev, benchmark_config_t &cfg);
  int runDispatchLatency(const coreml_device_info_t &dev, benchmark_config_t &cfg);

  logger::DeviceScope *currentDeviceScope = nullptr;

  // numeric-error's measurement of one weight format on one compute
  // unit, memoised: the relative RMS error of its 1024-cubed answer against
  // the host's double-precision reference, in each of the two orders the
  // weights can be stored in, or why there is none
  // (include/common/ml/answer_check.h).  A layout can change the kernel, so
  // each is checked on its own, and the rate rows race only the layouts
  // that answer right.  With `conv1x1` it is the product written as a 1x1
  // convolution instead, one layout, which the convolution rows ask.
  struct AnswerCheck
  {
    xpupeak::AnswerCheck layout[2];   // [in, out] and [out, in]
    // The layout the accuracy row reads -- of those that answer right, the
    // faster -- or -1 when neither could be built.
    int read = -1;
    // The row's sentence on its layout.
    std::string note;
  };
  const AnswerCheck &answerCheck(const coreml_device_info_t &dev, CoremlWeight w, bool conv1x1 = false);
  // Empty when the format's answer stored `transposed` -- or written as a
  // 1x1 convolution -- is right or could not be checked; otherwise the
  // reason a rate row is refused with.
  std::string wrongAnswer(const coreml_device_info_t &dev, CoremlWeight w, bool transposed,
                          bool conv1x1 = false);

  // Whether the format's product on this compute unit, its weights stored
  // `transposed`, is exact integer arithmetic (proof.cpp): int8_qdq's, and
  // for a weight-only format whether its kernel quantized the activations
  // and multiplied integers.  Unknown where it could not be run on the unit,
  // and for a float format.  Built and run once, then memoised.
  const xpupeak::ArithProof &proof(const coreml_device_info_t &dev, CoremlWeight w, bool transposed);
  // Empty when the format may have a rate here; otherwise the reason its rate
  // row is skipped with, as Unsupported.  int8_qdq may where its answer stored
  // `transposed` proves an integer multiply, and fp16 and bf16 on any unit but
  // a CPU with no arithmetic in them.  The other formats claim neither, the
  // weight-only ones over fp16 activations included: their rows say what
  // multiplied (weightOnlyKernel, runningTotal).  `conv1x1` as wrongAnswer's.
  std::string unprovenAnswer(const coreml_device_info_t &dev, CoremlWeight w, bool transposed,
                             bool conv1x1 = false);
  // The type an fp16 matmul's products are added up in here, with its
  // weights stored `transposed`, and an fp16 convolution's as the rows run
  // it: what an fp16 row's `acc` and description are written from
  // (xpupeak::totalAcc, totalClause).  Memoised too.
  // With `w` a weight-only format's, whose graph a unit may run through
  // another kernel than fp16's: the CPU does blocked int4 stored [in, out].
  const xpupeak::TotalProof &runningTotal(const coreml_device_info_t &dev, bool transposed);
  const xpupeak::TotalProof &runningTotal(const coreml_device_info_t &dev, CoremlWeight w, bool transposed);
  const xpupeak::TotalProof &convRunningTotal(const coreml_device_info_t &dev, int64_t kernel, int64_t stride);
  // What a weight-only format's kernel multiplied in, its weights stored
  // `transposed`: proof()'s verdict, or where that is Unknown the size of the
  // answer's error (include/common/ml/ml_block.h).
  xpupeak::MultiplyShown weightOnlyKernel(const coreml_device_info_t &dev, CoremlWeight w, bool transposed);

private:
  // (compute unit, GPU index, weight format, conv1x1)
  std::map<std::tuple<int, int, int, bool>, AnswerCheck> answerChecks_;
  // (compute unit, GPU index, weight format, transposed)
  std::map<std::tuple<int, int, int, bool>, xpupeak::ArithProof> proofs_;
  // (compute unit, GPU index, weight format, kernel, stride); for the matmul
  // 0 and transposed
  std::map<std::tuple<int, int, int, int64_t, int64_t>, xpupeak::TotalProof> totals_;
};

// The compute devices Core ML reports on this machine, accelerators first.
// Empty, with `why` set, on an OS too old to enumerate them.  Shared by
// enumerate() and runAll() so listing and runs agree.
std::vector<coreml_device_info_t> coremlDevices(std::string *why = nullptr);

// Core ML specification version this OS accepts (8 on macOS 14 / iOS 17, 9
// on macOS 15 / iOS 18, 10 on macOS 26 / iOS 26), which is what decides
// which MIL operations -- and therefore which datatypes -- a model may use.
int coremlSpecVersion();

// The OS's major version (26, 27, ...), for fences on an OS release's faults.
int coremlOsMajorVersion();

#endif // ENABLE_COREML
#endif // XPUPEAK_COREML_PEAK_H
