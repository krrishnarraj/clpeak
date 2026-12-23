#ifndef XPUPEAK_LITERT_PEAK_H
#define XPUPEAK_LITERT_PEAK_H

#ifdef ENABLE_LITERT

#include <common/ml/answer_check.h>
#include <common/arith_proof.h>
#include <common/common.h>
#include <common/inventory.h>
#include <common/logger.h>
#include <common/ml/ml_block.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_ladder.h>
#include <common/peak.h>
#include <litert/litert_backend.h>

#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

class JsonWriter;
struct CliOptions;
struct LitertRuntime;

// Which hardware accelerator a device row drives.  LiteRT's model of the
// machine is a bitmask of three -- CPU (XNNPACK), GPU (its ML Drift
// accelerator over OpenCL, Metal or WebGPU) and NPU (a vendor dispatch
// library) -- and, as in the Core ML backend, each is presented as one
// device so the same micro-graphs run side by side on all of them.
enum class LitertFormat;   // src/litert/litert_model.h

enum class LitertAccel { Cpu, Gpu, Npu };
const char *litertAccelName(LitertAccel a);   // "CPU" / "GPU" / "NPU"

// How a raced format's graph is written and run (gemm.cpp, conv.cpp,
// block.cpp, each with its numbers): the operator its layers are, whether a
// GPU may use its 8-bit kernels, which of its graph pipelines builds it, and
// whether an integer graph's inputs and outputs are float.  All but the last
// are raced on rate; that one is settled by the answer
// (LitertPeak::resolveIo), since it moves no rate.
struct LitertForm
{
  // The layers as 1x1 CONV_2Ds over a grid of positions, not FULLY_CONNECTED.
  bool conv1x1 = false;
  // GPU: allow_src_quantized_fc_conv_ops -- the accelerator's 8-bit FC and
  // convolution kernels, which it otherwise disallows -- with the
  // enable_constant_tensors_sharing its documentation requires where the
  // graph's constants allow it (LitertPlan::gpuShareConstants).
  bool gpuInt8Kernels = false;
  // An integer format's graph takes and returns float32, quantized inside it
  // (QUANTIZE in, DEQUANTIZE out), the converter's default form.
  bool floatIo = false;
  // GPU: use_ir_model -- the accelerator builds its GPU graph through the
  // IrModel pipeline LiteRT 2.3.0 added beside the GraphFloat32 one
  // (LitertPlan::gpuPipelineChoice).
  bool gpuIrModel = false;
};

struct litert_device_info_t
{
  LitertAccel accel = LitertAccel::Cpu;
  // What the hardware is called (include/common/hardware_names.h): the NPU's
  // unit name, the adapter the WebGPU accelerator selected, else "GPU", "CPU".
  std::string displayName;
  std::string typeStr;       // "NPU" / "GPU" / "CPU"
  DeviceType deviceType = DeviceType::Unknown;
  std::string vendor;        // NPU: which dispatch library ("Qualcomm", "MediaTek", ...); GPU: the backend name
  std::string socModel;      // NPU: the SoC's model, where Android gives one ("SM8650")
  // GPU: the adapter the accelerator selected, as its WebGPU environment
  // logs it (litertSelectedAdapter): its vendor in Dawn's word ("nvidia")
  // and whether it is integrated (-1 when not said).  Its name is `displayName`.
  std::string adapterVendor;
  int adapterIntegrated = -1;
  // ... and its Windows LUID, where its log leaves two GPUs it could be and
  // the memory the accelerator took says which (litertAdapterByMemory).
  std::string adapterLuid;
};

class LitertPeak : public Peak
{
public:
  LitertPeak();
  ~LitertPeak() override;

  static constexpr Backend kBackend = Backend::Litert;
  Backend backend() const override { return kBackend; }
  void applyOptions(const CliOptions &opts) override;
  int runAll() override;

  static BackendInventory enumerate();

  // The run's runtime setup -- --litert-lib, --litert-npu-dir -- before the
  // first enumeration loads the runtime (BackendEntry::configure).
  static void configure(const CliOptions &opts);
  // litertRuntimeStatus() for the app's settings (BackendEntry::runtimeStatus).
  static void writeRuntimeStatus(JsonWriter &w);

  // Per-benchmark entry points (one .cpp each, like the other backends).
  int runGemm(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runConv(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runNumericError(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runBlock(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runMemoryBandwidth(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runTransferBandwidth(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);
  int runDispatchLatency(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg);

  logger::DeviceScope *currentDeviceScope = nullptr;

  // numeric-error's measurement for one format on one device,
  // memoised: the relative RMS error of the accelerator's 1024-cubed matmul
  // against the host's double-precision reference, in ppm, or the status
  // and reason when it could not be measured.  The rate tests ask before
  // publishing a format's rate -- a kernel that returns a wrong answer
  // (Mali's int8 path on a Pixel 7a was 250% off) is not a capability, and
  // its speed is not a number anyone should divide by.  The line and the
  // words are the three ML backends' (include/common/ml/answer_check.h).
  struct AnswerCheck : xpupeak::AnswerCheck
  {
    // The output is filled with a marker before the run.  The share of its
    // elements still holding it once the run returned, and -- read only for
    // a wrong answer -- after a second run, with that run's figure: a marker
    // that survives both is an answer never written, one the second run
    // replaces is an answer that lands after the run returns.
    double unwritten = -1.0, unwrittenRerun = -1.0, rerunPpm = -1.0;
  };
  // The format's answer in one form (LitertForm): `conv1x1` is the same
  // product written as a 1x1 CONV_2D, `gpuInt8Kernels` with the GPU's 8-bit
  // kernels allowed, `floatIo` an integer graph with float inputs and outputs.
  const AnswerCheck &answerCheck(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                 const LitertForm &form = LitertForm());
  // Empty when the format's answer in that form is right or could not be
  // checked; otherwise the reason a rate row is refused with.
  std::string wrongAnswer(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                          const LitertForm &form = LitertForm());
  // What a timed graph that failed to run says of its format: `status`,
  // which its own error gave it (litertFailureStatus), unless that is Error
  // and the CPU declines the format's check graph too.  Then the format is
  // Unsupported, and `error` becomes the check's reason.
  ResultStatus runFailure(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                          const LitertForm &form, ResultStatus status, std::string &error);
  // The inputs and outputs an integer format's graph takes in `form` on this
  // device: its own int8 or int16 ones while its answer is right with them,
  // float ones quantized inside the graph when only those answer right --
  // LiteRT's OpenCL accelerator never converts an integer graph's inputs
  // and outputs (its definition in numeric_error.cpp has the source).  Any other
  // format's are float already, and `form` comes back as it went in.
  LitertForm resolveIo(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                       LitertForm form);

  // What an answer shows of the arithmetic behind it (proof.cpp), each graph
  // built and run once, then memoised.  They ask the form's own operator,
  // FULLY_CONNECTED or a 1x1 CONV_2D, or with `kernel` 3 the convolution
  // rows' 3x3 at `stride`, for which the form's conv1x1 means nothing.
  //
  // Whether the format's product in that form is exact integer arithmetic:
  // a full-integer format's, and for a weight-only one whether its kernel
  // quantized the activations and multiplied integers.  Unknown where it
  // could not be run on the accelerator, and for a float format.  A matmul's
  // holds up to a depth (ArithProof::upTo).
  const xpupeak::ArithProof &proof(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                   const LitertForm &form, int64_t kernel = 1, int64_t stride = 1);
  // The type an fp16, bf16 or weight-only format's products are added up in,
  // which its rows' `acc` and text are written from (litertNameTotal,
  // xpupeak::nameWeightOnly).
  const xpupeak::TotalProof &runningTotal(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                          const LitertForm &form, int64_t kernel = 1, int64_t stride = 1);
  // What a weight-only format's kernel multiplied in, in `form`: proof()'s
  // verdict, or where that is Unknown the size of the answer's error
  // (include/common/ml/ml_block.h).
  xpupeak::MultiplyShown weightOnlyKernel(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                          const LitertForm &form);
  // Why a rate in that form would not be the format's, the reason its row is
  // skipped with, as Unsupported: a full-integer format whose answer is not
  // proven integer arithmetic, over sums of `depth` products where that is
  // given, or fp16 or bf16 on a host CPU that has no arithmetic in it.  Empty
  // for every other.  Asked after wrongAnswer().
  std::string unprovenAnswer(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                             const LitertForm &form, int64_t kernel = 1, int64_t stride = 1, int64_t depth = 0);
  // Whether fp16_acc32 is only fp16 again: off the GPU, which alone has the
  // policy, and on one whose answers show both policies adding products up
  // in the same type in every form of `forms`.  It then has no row.
  bool acc32IsFp16(const LitertRuntime &rt, const litert_device_info_t &dev, const std::vector<LitertForm> &forms);

private:
  // (accelerator, format, conv1x1, gpuInt8Kernels, floatIo, gpuIrModel)
  using FormKey = std::tuple<int, int, bool, bool, bool, bool>;
  static FormKey formKey(const litert_device_info_t &dev, LitertFormat f, const LitertForm &form);
  std::map<FormKey, AnswerCheck> answerChecks_;
  // ... and the kernel and stride asked of.
  std::map<std::tuple<FormKey, int64_t, int64_t>, xpupeak::ArithProof> proofs_;
  std::map<std::tuple<FormKey, int64_t, int64_t>, xpupeak::TotalProof> totals_;
};

// The accelerators this machine can actually run, accelerators first and the
// CPU last: each has compiled and run one tiny model with nothing handed
// back to the CPU.  Shared by enumerate() and runAll() so listing and runs
// agree.  `skipped` receives the accelerators that were tried and declined,
// with the reason, for the verbose-only notes.
std::vector<litert_device_info_t> litertUsableDevices(
    const LitertRuntime &rt,
    std::vector<std::pair<litert_device_info_t, std::string>> *skipped = nullptr);

// Why the runtime failed to load, ready to show a user; empty when it loaded.
std::string litertLoadDiagnostic();

// What a settings screen needs to say about the runtime in one place.
struct LitertRuntimeStatus
{
  bool available = false;
  std::string version;   // the ABI version this build speaks; LiteRT has no runtime version string
  std::string path;      // what was loaded
  std::string error;     // populated only when !available
  // A library chosen after the runtime loaded, which loads at the next start
  // (src/litert/litert_runtime.h): `pendingPath` empty for the default search.
  bool pending = false;
  std::string pendingPath;
};
LitertRuntimeStatus litertRuntimeStatus();

#endif // ENABLE_LITERT
#endif // XPUPEAK_LITERT_PEAK_H
