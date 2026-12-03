#ifndef XPUPEAK_ONNX_PEAK_H
#define XPUPEAK_ONNX_PEAK_H

#ifdef ENABLE_ONNX

#include <common/answer_check.h>
#include <common/common.h>
#include <common/inventory.h>
#include <common/logger.h>
#include <common/ml_ladder.h>
#include <common/peak.h>

#include <map>
#include <string>
#include <vector>

class JsonWriter;
struct CliOptions;
struct OrtRuntime;
struct OrtEpDevice; // ONNX Runtime's (EP, hardware device) pair; opaque here

// How the doubling ladders (onnx-gemm, onnx-conv) decide to stop.
//
// Every device climbs to a plateau: the rate rises with size while dispatch
// and the passes around the arithmetic still matter, and levels off -- or
// falls off a cliff -- once they do not.  Where that happens differs by an
// order of magnitude between a phone and a workstation, so no fixed size or
// time budget is right for both.  The ladder climbs while each size beats the
// best so far by more than kOnnxPlateauGain, and stops once
// kOnnxPlateauStrikes sizes in a row have not.  The grace of one is not
// optional: a size that lands badly and the next that recovers is ordinary --
// QNN's unsigned int8 matmul read 3.98, 3.66, 13.2 TOPS across 2048..8192,
// and ONNX Runtime's CPU EP 1.01, 1.02, 1.27, 1.49 across 1024..8192 -- and a
// ladder stopped at the first flat step reports a third of the device.  The
// grace is withheld only from a size that fell where the next one would cost
// seconds a run (ladderDropEnds, include/common/ml_ladder.h).  A slow device
// plateaus early and pays for fewer compiles.
constexpr double kOnnxPlateauGain = 1.10;
constexpr int kOnnxPlateauStrikes = 2;

// Every ONNX graph's compile cap, the block's included: the gemm chain's
// (xpupeak::kMlMaxChainCreateUs, include/common/ml_ladder.h), where Core ML
// and LiteRT cap their other graphs lower.  The cap's evidence is this
// backend's providers' compiles, a single matmul's among them.
constexpr double kOnnxMaxCreateUs = xpupeak::kMlMaxChainCreateUs;
constexpr double kOnnxMaxBlockCreateUs = xpupeak::kMlMaxChainCreateUs;

// Tiny probe budget: 64^3 model should compile in <10s even on AOT.
// If it exceeds this, the dtype is emulated/slow and the full 1024
// ladder will be minutes - skip the variant early.
constexpr double kOnnxTinyMaxCreateUs = 10.0e6;
// How many sizes a doubling ladder climbs past a provider's runtime sending
// the work to another compute unit (onnx_session.h, offDevice) before
// concluding the unit will never take the shape.  Core ML's planner is the
// case: it keeps a 1024-cube matmul and a 32-square convolution on the CPU
// under the Neural Engine configuration and sends the next sizes up, and
// its resident-tensor ladder was refused twice (8 and 32 MB) before the
// 128 MB rung landed.  Four covers that with one to spare, and bounds what
// an fp32 graph -- which the Neural Engine never takes -- costs in compiles
// before its row says so.
constexpr int kOnnxOffDevicePatience = 4;

// One benchmarkable "device" of this backend: an ONNX Runtime execution
// provider (EP).  NPUs are reachable only through such vendor runtimes --
// the EP is the closest thing to an ISA they expose -- so each EP the
// loaded runtime offers is enumerated as a device, including CPU/GPU EPs:
// running the same micro-graphs on them makes NPU-vs-GPU-vs-CPU numbers
// comparable on one machine.
//
// OpenVINO is the exception: one EP fronts three different pieces of
// silicon (NPU, GPU, CPU) selected by its `device_type` option, so it
// enumerates as three devices sharing one providerKey and differing only
// in epDevice.  A target with no hardware behind it (an Arc dGPU box has
// no NPU) is filtered by the viability probe before it ever lists.
//
// Providers can also arrive as *plugin libraries* (ONNX Runtime 1.22+):
// a separately shipped shared library registered on the environment --
// Qualcomm's QNN EP since its 2.0, the ones Windows ML installs from the
// Store.  Those the runtime enumerates per hardware device (`GetEpDevices`),
// so each (provider, device) pair is one entry here, with `epDevicePtr`
// naming the OrtEpDevice a session is appended for, `library` the
// registration it came from and `vendor` / `hardware` what the runtime
// says about the silicon.  The pointer belongs to the runtime's
// environment and is valid until its library is unregistered -- a change
// of plugin libraries between runs -- which is also when enumeration runs
// again.
struct onnx_ep_info_t
{
  std::string providerKey; // ORT registration name, e.g. "CoreMLExecutionProvider"
  std::string displayName; // e.g. "CoreML (Apple Neural Engine)"
  std::string typeStr;     // "NPU" / "GPU" / "CPU"
  DeviceType deviceType = DeviceType::Unknown;
  std::string epDevice; // OpenVINO `device_type` ("NPU"/"GPU"/"CPU"), a
                        // plugin's device label ("NPU", "GPU#1"); empty otherwise

  // Plugin-provider devices only.
  const OrtEpDevice *epDevicePtr = nullptr;
  std::string library;                                       // registration name of the plugin library
  std::string pluginVersion;                                 // the version the plugin reports for
                                                             // itself ("version" metadata); empty when
                                                             // it reports none
  std::string vendor;                                        // the hardware vendor the runtime reports
  std::vector<std::pair<std::string, std::string>> hardware; // device metadata, as reported

  // The hardware device the runtime pairs with this one: a plugin device's
  // own, and a built-in provider's when the environment pairs it with
  // exactly one (onnxAttachBuiltinHardware).  Its PCI ids, vendor and
  // metadata -- a LUID, a PCI address -- are what link the device to the
  // other backends' views of the same silicon (include/common/hardware_link.h).
  uint32_t hwVendorId = 0;
  uint32_t hwDeviceId = 0;
  std::string hwVendor;
  std::vector<std::pair<std::string, std::string>> hwMetadata;
};

// One plugin execution-provider library to register on the runtime's
// environment: `--onnx-ep NAME=PATH`, the FFI setter, or what the Windows ML
// catalog resolved.  `name` is the registration name the provider expects
// (Qualcomm's QNN insists on "QNNExecutionProvider"); `path` is what ORT
// loads, absolute or -- on Android, where a bare soname resolves out of the
// APK -- just the file name.  `named` says a person asked for it: a named
// library that will not register is reported in normal output, like a named
// runtime that will not load; an implicit one (a plugin the app bundles
// speculatively) fails into the verbose log only.
struct OnnxEpLibrary
{
  std::string name;
  std::string path;
  bool named = true;
};

// Replace the set of plugin libraries to register.  Unlike the runtime
// setup, this stays live for the whole process: the next use syncs the set
// onto the environment (what went is unregistered, what came registered),
// so it is between runs only -- no session may be using a library then.
void onnxSetEpLibraries(std::vector<OnnxEpLibrary> libs);
const std::vector<OnnxEpLibrary> &onnxEpLibraries();

// Windows ML's execution-provider catalog (`--onnx-winml [PATH]`): the
// vendor providers Windows 11 installs from the Microsoft Store (Qualcomm
// QNN, Intel OpenVINO, AMD Vitis AI, NVIDIA TensorRT for RTX) resolved
// through Microsoft.Windows.AI.MachineLearning.dll and registered as
// plugin libraries.  `path` names that DLL or its directory, or is empty
// to search beside the loaded runtime and the executable.  Installing a
// provider is a download, so this is opt-in.  A no-op off Windows, where
// the status simply says so.  Part of the runtime setup, which the first
// runtime to load fixes for the process: src/onnx/onnx_runtime.h.
void onnxSetWinml(bool enabled, const std::string &path);

// How each requested plugin library fared on the environment: registered,
// or the runtime's reason.  Filled when the set is synced onto the
// environment; empty until then.  Both the run's notes and a settings screen read it.
struct OnnxEpLibraryStatus
{
  OnnxEpLibrary lib;
  bool registered = false;
  std::string error; // when !registered
  // The Windows ML providers left out because this library, added by hand,
  // provides the same execution provider or took its registration name:
  // each "<name> <version>", the version when the catalog gave one.
  std::vector<std::string> replaces;
};
std::vector<OnnxEpLibraryStatus> onnxEpLibraryStatus();

class OnnxPeak : public Peak
{
public:
  OnnxPeak();
  ~OnnxPeak() override;

  // Which backend this is -- the one place that says so; the registry,
  // the inventory and the device selector all read it from here.
  static constexpr Backend kBackend = Backend::Onnx;
  Backend backend() const override { return kBackend; }
  void applyOptions(const CliOptions &opts) override;
  int runAll() override;

  static BackendInventory enumerate();

  // The run's runtime setup -- --onnx-lib, --onnx-ep, --onnx-winml -- before
  // the first enumeration loads the runtime (BackendEntry::configure).
  static void configure(const CliOptions &opts);
  // onnxRuntimeStatus() for the app's settings (BackendEntry::runtimeStatus).
  static void writeRuntimeStatus(JsonWriter &w);

  // Per-benchmark entry points (one .cpp each, like the other backends).
  int runGemm(const OrtRuntime &rt, const onnx_ep_info_t &ep,
              benchmark_config_t &cfg);
  int runConv(const OrtRuntime &rt, const onnx_ep_info_t &ep,
              benchmark_config_t &cfg);
  int runNumericError(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg);
  int runBlock(const OrtRuntime &rt, const onnx_ep_info_t &ep,
               benchmark_config_t &cfg);
  int runActivation(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                    benchmark_config_t &cfg);
  int runTensorBandwidth(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                         benchmark_config_t &cfg);
  int runTransferBandwidth(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                           benchmark_config_t &cfg);
  int runDispatchLatency(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                         benchmark_config_t &cfg);

  logger::DeviceScope *currentDeviceScope = nullptr;

  // onnx_numeric_error's measurement of one format on one provider,
  // memoised: the relative RMS error of the provider's 1024-cubed answer
  // against the CPU provider's fp32 one, or why there is none
  // (include/common/answer_check.h).  `label` is a gemm row's, or a
  // convolution precision's product written as a 1x1 convolution
  // ("fp16_conv1x1").  The rate tests ask before they publish -- a kernel
  // that returns a wrong answer is not a capability -- and run before the
  // accuracy test, so the first to ask measures.  `note` is what the
  // accuracy row adds to its description.
  struct AnswerCheck : xpupeak::AnswerCheck
  {
    std::string note;
  };
  const AnswerCheck &answerCheck(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                 const std::string &label);
  // Empty when `label`'s answer on this provider is right or could not be
  // checked; otherwise the reason a rate row is refused with.
  std::string wrongAnswer(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                          const std::string &label);

private:
  // (provider, device, label)
  std::map<std::string, AnswerCheck> answerChecks_;
};

// List the loaded runtime's execution providers in benchmark order
// (accelerators first, CPU last).  Shared by enumerate() and runAll().
std::vector<onnx_ep_info_t> onnxAvailableEps(const OrtRuntime &rt);

// The providers from onnxAvailableEps that can actually run here: each
// has created at least one tiny session (see onnxEpViable).  A provider
// the build contains but the hardware cannot serve -- OpenVINO NPU with
// no NPU, NNAPI declining every graph -- is dropped instead of listing
// as a device that only ever reports Unsupported.  When `skipped` is
// given it also receives each dropped entry with its refusal reason, for
// the verbose-only notes in runAll() and --list-devices (a missing
// accelerator is the normal case, not a warning).
std::vector<onnx_ep_info_t> onnxUsableEps(
    const OrtRuntime &rt,
    std::vector<std::pair<onnx_ep_info_t, std::string>> *skipped = nullptr);

// Choose which onnxruntime library to load, ahead of the platform's
// conventional names; empty clears the choice.  Backs
// `--onnx-lib` (OnnxPeak::configure) and the FFI's xpupeak_set_onnx_library().
// Re-declared here so the FFI can set it without reaching into the backend's
// private loader header (and its ONNX Runtime include).  Details, including why a
// choice made after a runtime has loaded waits for the next start:
// src/onnx/onnx_runtime.h.
void onnxSetLibraryOverride(const std::string &path);

// Why the runtime failed to load, ready to show a user; empty when it loaded.
// Details: src/onnx/onnx_runtime.h.
std::string onnxLoadDiagnostic();

// What a settings screen needs to say about the runtime in one place: which
// one is loaded and from where, or why none is.  The device catalog carries
// the version and the provider list already, but not the reason a chosen
// library was refused -- and that reason is the whole feedback loop for
// picking one.
struct OnnxRuntimeStatus
{
  bool available = false;
  bool linkedIn = false; // built in rather than loaded (iOS)
  std::string version;   // "1.29.0"
  std::string path;      // what was loaded; the resolved file even when found
                           // by name, empty only when statically linked
  std::string error;     // populated only when !available
  // The plugin libraries and how they registered (see onnxEpLibraryStatus);
  // the Windows ML catalog's own state when it is enabled.
  std::vector<OnnxEpLibraryStatus> epLibraries;
  bool winmlEnabled = false;
  std::string winmlPath;  // the catalog DLL that answered; empty when none
  std::string winmlError; // why the catalog gave nothing, when enabled;
                          // both empty while nothing has resolved it yet
  // A runtime setup chosen after the runtime loaded, which takes effect at
  // the next start (src/onnx/onnx_runtime.h): the library (empty = the
  // default search) and the Windows ML catalog.
  bool pending = false;
  std::string pendingLibrary;
  bool pendingWinml = false;
  std::string pendingWinmlPath;
};
OnnxRuntimeStatus onnxRuntimeStatus();

#endif // ENABLE_ONNX
#endif // XPUPEAK_ONNX_PEAK_H
