#ifdef ENABLE_ONNX

#include "onnx_session.h"
#include "onnx_coreml_plan.h"
#include "onnx_model.h"
#include "onnx_plugin.h"

#include <common/ml/answer_check.h>
#include <common/common.h>
#include <common/console_mute.h>
#include <common/dynlib.h>
#include <common/ml/ml_build.h>
#include <common/text.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

std::string onnxDtypeUnsupportedReason(const OrtRuntime &rt, int dtype)
{
  const int      opset  = onnxOpsetForDtype(dtype);
  const uint32_t needApi = onnxMinOrtApiForOpset(opset);
  if (needApi && rt.apiVersion < needApi)
    return "needs opset " + std::to_string(opset) +
           ", which arrived in ONNX Runtime 1." + std::to_string(needApi) +
           "; this runtime is " + rt.versionString;

  // 1.18 is the first release that honours the request not to fuse.
  if (onnxIsQuantElem(dtype) && !onnxQdqFusionIsLegal(dtype) &&
      rt.apiVersion < 18)
    return "needs ONNX Runtime 1.18 or newer, the first that honours the "
           "request not to fuse a quantized matmul into QLinearMatMul -- which "
           "is an 8-bit integer operator and cannot carry this type; this "
           "runtime is " + rt.versionString;

  return std::string();
}

bool onnxProviderNeedsUnoptimizedGraph(const onnx_ep_info_t &ep)
{
  return ep.providerKey == "WinMLCGExecutionProvider";
}

bool onnxProviderNeedsModelFile(const onnx_ep_info_t &ep)
{
  return ep.providerKey == "WinMLCGExecutionProvider";
}

static std::atomic<int> g_placementLogDepth{0};

void onnxLogPlacements(bool on)
{
  int d = g_placementLogDepth.load(std::memory_order_relaxed) + (on ? 1 : -1);
  g_placementLogDepth.store(d < 0 ? 0 : d, std::memory_order_relaxed);
}

bool onnxProviderHasOwnMemory(const onnx_ep_info_t &ep)
{
  return ep.providerKey == "TensorrtExecutionProvider" ||
         ep.providerKey == "NvTensorRTRTXExecutionProvider" ||
         ep.providerKey == "CUDAExecutionProvider" ||
         ep.providerKey == "MIGraphXExecutionProvider" ||
         ep.providerKey == "ROCMExecutionProvider";
}

uint64_t onnxHeldBytes(const onnx_ep_info_t &ep, uint64_t constants, uint64_t activations)
{
  return 3 * constants + (onnxProviderHasOwnMemory(ep) ? 0 : activations);
}

std::string onnxDeviceMemoryShortfall(const onnx_ep_info_t &ep, uint64_t constants,
                                      uint64_t activations)
{
  if (!ep.deviceMemoryBytes || !onnxProviderHasOwnMemory(ep))
    return std::string();
  const uint64_t resident = constants + activations;
  const uint64_t bound = ep.deviceMemoryBytes / 2;
  if (resident <= bound)
    return std::string();
  return "a session would hold " + std::to_string(resident >> 20) + " MB on a device of " +
         std::to_string(ep.deviceMemoryBytes >> 20) + " MB, past the half of it a session may take";
}

std::string onnxProviderFenceReason(const onnx_ep_info_t &ep, int dtype,
                                    bool qdq, int64_t blockSize)
{
  // The Windows ML Compute Graph provider on any float4 graph: it claims the
  // whole graph, and its compile ends the process with nothing logged after
  // the import began.  Its compiler has no float4 type at all -- the fp8
  // graphs just before it fail cleanly with the list of element types its
  // ONNX import takes ("'onnx.Blob' op result #0 must be ranked tensor of
  // bfloat16 ... or 8-bit unsigned integer values, but got
  // 'tensor<32x32xf8E4M3FN>'"), which names no 8-bit or 4-bit float -- so a
  // float4 graph only ever ends in that failure or this crash, and nvfp4,
  // whose weights are the same float4 initializers, is withheld with the
  // per-tensor row.  WinMLCGEp 0.4.0 (CGC 0.8.0) from Windows ML 2.9.42,
  // ONNX Runtime 1.30.1: the fp4_e2m1 32-cube probe on an Intel UHD 630 and
  // on an Adreno X1-45, 2026-12-10 (issue 238).
  if (ep.providerKey == "WinMLCGExecutionProvider" && dtype == ONNX_DT_FLOAT4E2M1)
    return "not run: Windows ML's Compute Graph provider has no float4 type "
           "(its compiler lists the types it takes, and float4 is not one), and "
           "given a float4 graph it ends the process instead of declining, so "
           "XpuPeak does not send it one";

  // TensorRT for RTX on a per-tensor float4 QDQ matmul: GetCapability takes
  // the whole graph and the engine build that follows dies with an access
  // violation (exit 0xC0000005 -- NvTensorRTRTX EP 0.3.0 from the Windows ML
  // package 2.30.43, ONNX Runtime 1.27.1, RTX 5060), after the fp32, fp16,
  // bf16 and fp8_e4m3 rows had built and run on the same provider.  It is
  // the graph classic TensorRT *declines*, with "CHECK(output_quantize_axis_
  // .has_value()) failed": a float4 path that wants a quantization axis,
  // which only block scaling has.  The RTX library does not survive its own
  // check.  The block-scaled float4 row (nvfp4) is a different graph -- the
  // one that check asks for -- and is still put to it.
  if (ep.providerKey == "NvTensorRTRTXExecutionProvider" &&
      dtype == ONNX_DT_FLOAT4E2M1 && qdq)
    return "TensorRT for RTX takes the process down (an access violation in "
           "its engine build) on a per-tensor float4 QDQ matmul instead of "
           "declining it as TensorRT does -- its float4 path wants a block "
           "scale, which the nvfp4 row has -- so this graph is not sent to it";

  // TensorRT on blocked int8 weights: DequantizeLinear of int8 codes with one
  // fp16 scale per 32 rows (opset 21, axis 0) into a MatMul.  TensorRT
  // documents block dequantize for FP4, FP8 and INT4 inputs only, and given
  // INT8 it does not decline: the build folds the dequantize as a plain
  // broadcast multiply, reading the [K/32, N] scales as though they were the
  // [K, N] weights, so 31 of every 32 scale reads land past the end of the
  // buffer.  Whatever lies there becomes the weights: every width from 128
  // comes back all NaN -- against the CPU provider, and through trtexec with
  // no ONNX Runtime at all -- and 64 comes back NaN, Inf and garbage that
  // changes from run to run, while 32, the probe's size, has a single scale
  // row that broadcasts correctly by accident, so the probe passes.  When the
  // memory past the buffer is unmapped, the fold segfaults inside the engine
  // build: a Debug build died at the 8192-wide chain after 1024..4096 had
  // timed NaN at 47-72 TFLOPS, and a Release build ran the same ladder to the
  // end.  TensorRT 11.2.1, ONNX Runtime 1.30.0, RTX 5060.  The int4 block,
  // which TensorRT does implement, comes back right (0.15% from the CPU
  // provider at 1024); int8_qdq, one scale per tensor, is another graph and
  // runs.
  if (ep.providerKey == "TensorrtExecutionProvider" &&
      dtype == ONNX_DT_INT8 && !qdq && blockSize > 0)
    return "TensorRT has no blocked int8 dequantize -- it documents block "
           "scales for FP4, FP8 and INT4 only -- and instead of declining it "
           "folds it at build time, reading the weight scales past the end of "
           "their buffer: the engine computes NaN, and a build whose read runs "
           "into unmapped memory takes the process down with a segfault.  So "
           "blocked int8 weights are not sent to it";

  return std::string();
}

// Device loss, latched.  Written from ORT's logger thread and from whatever
// thread a status came back on, read by runAll between tests.
static std::atomic<bool> g_deviceLost{false};

bool onnxReasonIsDeviceLoss(const std::string &reason)
{
  // What the WebGPU/Dawn EP says on a driver reset, in the three places it
  // surfaces: the device-lost callback, the failed readback that follows, and
  // the Vulkan error underneath.  "device lost" also covers D3D12's
  // DXGI_ERROR_DEVICE_REMOVED path, which ORT reports with the same words.
  static const char *kMarkers[] = {
      "Device] is lost",
      "device lost",
      "Device lost",
      "DEVICE_LOST",
      "DEVICE_REMOVED",
      "Failed to download data from buffer",
  };
  for (const char *m : kMarkers)
    if (reason.find(m) != std::string::npos)
      return true;
  return false;
}

bool onnxReasonIsOutOfMemory(const std::string &reason)
{
  // How the runtimes seen here say it, lower-cased: QNN's error name and its
  // text, ORT's own allocator, C++'s bad_alloc, and the CUDA, Vulkan and
  // Direct3D spellings of the same thing.
  static const char *kMarkers[] = {
      "mem_alloc",           "memory allocation",  "out of memory",
      "outofmemory",         "out_of_memory",      "out_of_device_memory",
      "out_of_host_memory",  "failed to allocate", "bad_alloc",
      "not enough memory",   "insufficient memory",
      "cudaerrormemoryallocation",
  };
  const std::string lower = xpupeak::lower(reason);
  for (const char *m : kMarkers)
    if (lower.find(m) != std::string::npos)
      return true;
  return false;
}

// Has this provider built a session since the latch was last cleared?
static std::atomic<bool> g_deviceOpened{false};

// A device the provider opened before and can no longer open.  QNN's HTP,
// after a 128 MB activation graph failed to finalize with
// QNN_COMMON_ERROR_SYSTEM on a Snapdragon X, answered every later session with
// "Failed to create device ... QNN_DEVICE_ERROR_INVALID_CONFIG" -- each after
// 182 s, sixteen times, 49 minutes of a run that measured nothing more on it.
// Only after a session has been built: a provider that never opens its device
// is declining the hardware, which is an unsupported row, not a lost device.
static bool reasonIsDeviceWedged(const std::string &reason)
{
  return g_deviceOpened.load(std::memory_order_relaxed) &&
         reason.find("Failed to create device") != std::string::npos;
}

static bool reasonIsLoss(const std::string &reason)
{
  return onnxReasonIsDeviceLoss(reason) || reasonIsDeviceWedged(reason);
}

// Latch when `text` carries the loss; harmless for anything else.
static void noteDeviceLost(const std::string &text)
{
  if (!g_deviceLost.load(std::memory_order_relaxed) && reasonIsLoss(text))
    g_deviceLost.store(true, std::memory_order_relaxed);
}

bool onnxDeviceLost() { return g_deviceLost.load(std::memory_order_relaxed); }
void onnxClearDeviceLost()
{
  g_deviceLost.store(false, std::memory_order_relaxed);
  g_deviceOpened.store(false, std::memory_order_relaxed);
}

ResultStatus onnxFailureStatus(const std::string &reason, ResultStatus current)
{
  if (current == ResultStatus::Error)
    return current;
  return reasonIsLoss(reason) ? ResultStatus::Error : ResultStatus::Unsupported;
}

std::string onnxNonFiniteReason(const void *data, int64_t count, int dtype,
                                const std::string &where)
{
  xpupeak::RowFormat f;
  if (dtype == ONNX_DT_FLOAT)
    f = xpupeak::RowFormat::Fp32;
  else if (dtype == ONNX_DT_FLOAT16)
    f = xpupeak::RowFormat::Fp16;
  else if (dtype == ONNX_DT_BFLOAT16)
    f = xpupeak::RowFormat::Bf16;
  else
    return std::string();   // a row of any other type is not read
  if (count <= 0)
    return std::string();
  return xpupeak::nonFiniteReason(data, (size_t)count, f, "this provider", "it",
                                  where);
}

double onnxTimeRuns(const OrtRuntime &rt, OrtSession *session, const char *const *inNames,
                    const OrtValue *const *ins, size_t nIns, const char *outName, OrtValue *out,
                    unsigned int n, std::string &error)
{
  const auto t0 = std::chrono::steady_clock::now();
  for (unsigned int i = 0; i < n; i++)
    if (OrtStatus *st = rt.api->Run(session, nullptr, inNames, ins, nIns, &outName, 1, &out))
    {
      error = onnxStatusText(rt, st);
      return -1.0;
    }
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (double)n;
}

std::string onnxStatusText(const OrtRuntime &rt, OrtStatus *st)
{
  if (!st)
    return "";
  const char *msg = rt.api->GetErrorMessage(st);
  std::string out = msg ? msg : "";
  rt.api->ReleaseStatus(st);
  // Before the first line is kept below: the loss is often named further down.
  noteDeviceLost(out);
  // A status with an empty message is as useless as no status: the row would
  // report a refusal with nothing in it, which is what a stock ONNX Runtime
  // 1.23 does for the float4 graphs.  Never hand back an empty reason.
  if (out.empty())
    return "the runtime refused it without saying why";
  // Session-creation errors from EP compilers can run to many lines; the
  // result rows are line-oriented, so keep the first line only.
  size_t nl = out.find('\n');
  if (nl != std::string::npos)
    out.resize(nl);
  return out;
}

namespace
{

// While the viability probe runs, the ORT logger's relay is demoted to
// debug: a target with no hardware behind it (OpenVINO NPU with no NPU)
// reports the refusal at ERROR severity, and with no LogSink installed
// (--list-devices, the GUI catalog) every Error reaches the terminal --
// past ScopedConsoleMute, which deliberately lets XpuPeak's own diagnostics
// through.  The probe already keeps the refusal reason from the returned
// status, so nothing is lost.  Nesting-safe; the latch in ortLogMessage
// stays first so a loss announced mid-probe is still caught.
std::atomic<int> g_relaySuppressDepth{0};

// OrtLoggingFunction: ORT's severities onto the run log's levels.  INFO is
// the session-creation narration -- providers registered, transformers
// applied -- which is debug material and dropped unless --verbose; ERROR
// includes a provider declining a graph, which is exactly why a reading is
// Unsupported, so it is kept.  May be called from ORT's own threads.
void ORT_API_CALL ortLogMessage(void *, OrtLoggingLevel severity,
                                const char *category, const char *,
                                const char *codeLocation, const char *message)
{
  // Before any filtering: the WebGPU EP announces the loss at INFO
  // ("WebGPU device lost (1): vkWaitForFences failed with VK_ERROR_DEVICE_LOST"),
  // which is debug material here and dropped without --verbose -- so latching
  // after the filter would see it only in verbose runs, the ones least in need
  // of the guard.
  if (message)
    noteDeviceLost(message);

  xpupeak::LogLevel level;
  switch (severity)
  {
  case ORT_LOGGING_LEVEL_FATAL:
  case ORT_LOGGING_LEVEL_ERROR:   level = xpupeak::LogLevel::Error;   break;
  case ORT_LOGGING_LEVEL_WARNING: level = xpupeak::LogLevel::Warning; break;
  default:                        level = xpupeak::LogLevel::Debug;   break;
  }
  if (level != xpupeak::LogLevel::Debug &&
      g_relaySuppressDepth.load(std::memory_order_relaxed) > 0)
    level = xpupeak::LogLevel::Debug;
  if (level == xpupeak::LogLevel::Debug && !xpupeak::verboseEnabled())
    return;
  // The optimizer narrates every pass over every session -- forty
  // "GraphTransformer X modified: 0" lines per session, none of them about
  // the device -- and XpuPeak creates sessions by the hundred.  The TensorRT
  // for RTX plugin's pool allocator does the same per *run*: a
  // "CudaMempoolAllocator::DoAlloc" and a "::DoFree" at INFO for every
  // Run(), which over a ladder is tens of thousands of lines saying the
  // output buffer came and went.  The CPU provider's arena does it too: a
  // "Reserving memory in BFCArena" per allocation per Run() was 44,373 of a
  // Galaxy S24's verbose lines, 3.3 MB of the 4 MiB the log was capped at
  // then, and pushed the run's last 8,452 entries out.  Everything else INFO says (provider
  // registration, partitioning, the session options, the pool's creation
  // and the arena's growth) is kept.
  if (level == xpupeak::LogLevel::Debug && message &&
      (std::strncmp(message, "GraphTransformer ", 17) == 0 ||
       std::strncmp(message, "Running graph optimizations", 27) == 0 ||
       std::strncmp(message, "CudaMempoolAllocator::DoAlloc", 29) == 0 ||
       std::strncmp(message, "CudaMempoolAllocator::DoFree", 28) == 0 ||
       std::strncmp(message, "Reserving memory in BFCArena", 28) == 0))
    return;
  std::string text;
  if (category && *category && std::strcmp(category, "onnxruntime") != 0)
    text = std::string("[") + category + "] ";
  text += message ? message : "";
  if (codeLocation && *codeLocation)
    text += std::string(" (") + codeLocation + ")";
  xpupeak::logMessage(level, "onnxruntime", text);
}

} // namespace

void onnxSuppressOrtRelay(bool on)
{
  int d = g_relaySuppressDepth.load(std::memory_order_relaxed) + (on ? 1 : -1);
  if (d < 0)
    d = 0;
  g_relaySuppressDepth.store(d, std::memory_order_relaxed);
}

// Why the last onnxEnv() refused, for the rows that report it.  Written
// and read under onnxEnv()'s lock or on the same thread after it returned
// null, so a plain string will do.
static std::string g_envError;

// The process's one OrtEnv, created on first use and never released.  One
// runtime per process (onnx_runtime.h) means nothing ever needs a second
// environment, and releasing one is where runtimes have crashed on their own
// teardown: before 1.25 the WebGPU provider's device-lost callback logs
// through the logger the environment has just destroyed (ReleaseEnv ->
// WebGpuContextFactory::Cleanup -> the Dawn device's DeviceLostEvent ->
// LOGS_DEFAULT, "Attempt to use DefaultLogger but none has been
// registered", thrown out of a destructor, so std::terminate; ORT 1.24.4
// for macOS, reproduced; microsoft/onnxruntime#27569), and before 1.29 a
// plugin provider's allocators held references teardown could outlive (an
// access violation AppVerifier caught; microsoft/onnxruntime#29770) -- the
// likeliest reading of the GUI dying as it left DirectML's 1.24.4 with
// Windows ML providers registered.  A change of plugin libraries is synced
// onto the live environment instead (onnxSyncEpLibraries).
static std::mutex g_envLock;
static OrtEnv *g_env = nullptr;
static const OrtApiBase *g_envBase = nullptr;   // the runtime it belongs to
// The plugin configuration the environment was last synced to (onnx_plugin.h).
static uint64_t g_envGeneration = 0;
// A runtime that refused once refuses again: remembered, so enumeration
// does not pay for the same failed attempt at every probe.
static const OrtApiBase *g_failedBase = nullptr;

OrtEnv *onnxEnv(const OrtRuntime &rt)
{
  std::lock_guard<std::mutex> lock(g_envLock);
  const uint64_t generation = onnxEpConfigGeneration();
  if (g_env && g_envBase == rt.base)
  {
    if (g_envGeneration != generation)
    {
      g_envGeneration = generation;
      onnxSyncEpLibraries(rt, g_env);
    }
    return g_env;
  }
  if (!g_env && g_failedBase == rt.base)
    return nullptr;
  // An environment of another runtime cannot be here -- the runtime is fixed
  // for the process -- and would not be released if it were: its runtime is
  // still mapped, so leaving it costs nothing a crash would not.
  g_env = nullptr;
  // The runtime's own log goes to the run log (ortLogMessage) instead of
  // to stderr: a provider explaining why it declined a graph, or which
  // nodes fell back to the CPU, is the line that explains an Unsupported
  // row or a slow one, and on a phone there is no stderr to read it from.
  // The Env is created once and its level is fixed, while --verbose can
  // differ from run to run in the GUI, so it is opened at INFO and the
  // callback applies the current run's verbosity.
  OrtStatus *st = rt.api->CreateEnvWithCustomLogger(
      ortLogMessage, nullptr, ORT_LOGGING_LEVEL_INFO, "xpupeak", &g_env);
  if (st || !g_env)
  {
    // Two package-built runtimes (Debian's, Homebrew's) share one system
    // libonnx, whose schema registry is process-wide: the second to create
    // an environment finds every schema "already registered" and refuses.
    // The reason is the runtime's own words, kept for the skip rows.
    g_envError = st ? onnxStatusText(rt, st)
                    : "the runtime returned no environment and no error";
    XPUPEAK_VLOG("onnx: CreateEnv failed: %s\n", g_envError.c_str());
    g_env = nullptr;
    g_failedBase = rt.base;
    return nullptr;
  }
  g_envBase = rt.base;
  g_envGeneration = generation;
  g_envError.clear();
  // Plugin providers live on the Env, so this is where they are registered
  // -- before anything enumerates or attaches them.
  onnxSyncEpLibraries(rt, g_env);
  return g_env;
}

std::string onnxEnvError()
{
  return g_envError;
}

// ---------------------------------------------------------------------------
// Per-EP registration.  These options are the ones a well-behaved app would
// pass to reach the vendor's accelerator, and they are part of what the
// backend measures, so every provider's wiring lives in this one place.
//
// Two registration shapes exist in the ORT C API and both are needed: most
// providers take a name plus string key/values, while CUDA, TensorRT, ROCm
// and MIGraphX have typed options structs of their own.
// ---------------------------------------------------------------------------

namespace
{

struct EpOptions
{
  const char *registrationName;     // name the generic append API expects
  std::vector<std::pair<std::string, std::string>> kv;
};

// The QNN backend library for a device: `backend_path` naming the file
// beside the plugin library when it is there to be named, else
// `backend_type` and the provider's own search.  A built-in QNN provider
// resolves a bare file name against its runtime's directory (and the
// plugin against its own), but naming the file outright when it is in
// sight leaves nothing to a loader search that depends on which
// directory the process started in.
void qnnBackend(const onnx_ep_info_t &ep, const char *type, const char *file,
                EpOptions &out)
{
  if (ep.epDevicePtr)
  {
    const std::string lib = onnxEpLibraryPath(ep.library);
    const size_t slash = lib.find_last_of("/\\");
    if (slash != std::string::npos)
    {
      const std::string beside = lib.substr(0, slash + 1) + file;
      std::error_code ec;
      if (std::filesystem::exists(beside, ec))
      {
        out.kv.emplace_back("backend_path", beside);
        return;
      }
    }
    out.kv.emplace_back("backend_type", type);
    return;
  }
  out.kv.emplace_back("backend_path", file);
}

// The compute units the CoreML provider is asked for.  CoreML has no
// NPU-only mode; CPUAndNeuralEngine is the strictest available request,
// and what Core ML then does with each operation is read back from its
// compute plan (onnx_coreml_plan.h).
constexpr const char *kCoremlComputeUnits = "CPUAndNeuralEngine";

// Providers registered through the generic string-keyed API -- and the
// plugin providers, which take the same key/value options through the
// OrtEpDevice append (onnx_plugin.h).  Returns false for anything not
// handled here; the caller then tries the typed paths.
// `wantPlan` asks the CoreML provider to log its compute plan while it
// loads the model (ProfileComputePlan, ORT 1.20+): the provider then loads
// the compiled model a second time to read MLComputePlan, which is what
// the native backend pays too and the price of knowing where the work ran.
// Off for the probes and the attach-only check, which never time a run.
bool genericEpOptions(const onnx_ep_info_t &ep, EpOptions &out, bool wantPlan)
{
  const std::string &providerKey = ep.providerKey;
  if (providerKey == "CoreMLExecutionProvider")
  {
    // MLProgram + Neural Engine: the fp16-native ANE path.
    out = {"CoreML",
           {{"ModelFormat", "MLProgram"},
            {"MLComputeUnits", kCoremlComputeUnits}}};
    if (wantPlan)
      out.kv.emplace_back("ProfileComputePlan", "1");
    return true;
  }
  if (providerKey == "QNNExecutionProvider")
  {
#if defined(_WIN32)
    const char *htpFile = "QnnHtp.dll";
    const char *gpuFile = "QnnGpu.dll";
    const char *cpuFile = "QnnCpu.dll";
#else
    const char *htpFile = "libQnnHtp.so";
    const char *gpuFile = "libQnnGpu.so";
    const char *cpuFile = "libQnnCpu.so";
#endif
    out = {"QNN", {}};
    // The plugin enumerates each backend's device on its own (the HTP as
    // an NPU, the Adreno as a GPU, the reference backend as a CPU), and
    // the row is the device it says.  The built-in provider enumerates
    // once, and there HTP is the NPU proper: without naming it the EP
    // would settle for the DSP or the CPU reference backend and the row
    // would not mean what it says.
    if (ep.epDevicePtr && ep.deviceType == DeviceType::Gpu)
      qnnBackend(ep, "gpu", gpuFile, out);
    else if (ep.epDevicePtr && ep.deviceType == DeviceType::Cpu)
      qnnBackend(ep, "cpu", cpuFile, out);
    else
    {
      qnnBackend(ep, "htp", htpFile, out);
      // Peak clocks.  The HTP's default performance mode is a power
      // saver; "burst" is what a benchmark -- and Qualcomm's own
      // profiling tools -- ask for, and the difference is a large
      // multiple on sustained work.
      out.kv.emplace_back("htp_performance_mode", "burst");
      out.kv.emplace_back("qnn_context_priority", "high");
      // The most optimised graph the finalizer will produce.  Costs
      // preparation time, which the session-creation budgets bound.
      out.kv.emplace_back("htp_graph_finalization_optimization_mode", "3");
      // Keep the graph-boundary QuantizeLinear/DequantizeLinear on the
      // HTP.  The default hands them to the CPU EP, which the fallback
      // guard then refuses -- and a quantized input arriving through
      // a dequantize is exactly what the numeric-error and live QDQ
      // graphs have at their boundary.
      out.kv.emplace_back("offload_graph_io_quantization", "0");
    }
    return true;
  }
  if (providerKey == "OpenVINOExecutionProvider")
  {
    // One registration per enumerated target (see onnxAvailableEps):
    // NPU, GPU and CPU are different silicon behind one provider name,
    // and the target is part of what the row measures.  A plugin OpenVINO
    // is appended for its OrtEpDevice, which already names the silicon.
    if (ep.epDevicePtr)
    {
      out = {"OpenVINO", {}};
      return true;
    }
    out = {"OpenVINO",
           {{"device_type", ep.epDevice.empty() ? "NPU" : ep.epDevice}}};
    return true;
  }
  if (providerKey == "VitisAIExecutionProvider")
  {
    out = {"VitisAI", {}};
    return true;
  }
  if (providerKey == "NvTensorRTRTXExecutionProvider")
  {
    out = {"NvTensorRtRtx", {}};
    return true;
  }
  if (providerKey == "XnnpackExecutionProvider")
  {
    out = {"XNNPACK", {}};
    return true;
  }
  if (providerKey == "DmlExecutionProvider")
  {
    // One device per adapter where the environment names several
    // (onnxSplitByAdapter): DXGI's adapter number, the one ONNX Runtime's
    // own DirectML factory passes for that adapter's device.  Without it
    // DirectML opens the first adapter of its own high-performance order.
    out = {"DML", {}};
    if (ep.dxgiAdapter >= 0)
      out.kv.emplace_back("device_id", std::to_string(ep.dxgiAdapter));
    return true;
  }
  if (providerKey == "WebGpuExecutionProvider")
  {
    out = {"WebGPU", {}};
    return true;
  }
  return false;
}

// Register `ep` on `so`.  Returns an empty string on success, or a
// one-line reason -- including "no wiring", so an unknown provider is
// reported as unsupported rather than silently run with defaults.
std::string appendProvider(const OrtRuntime &rt, OrtSessionOptions *so,
                           const onnx_ep_info_t &ep, bool wantPlan)
{
  const OrtApi *api = rt.api;
  const std::string &providerKey = ep.providerKey;

  // ---- Plugin providers: appended for their OrtEpDevice -----------------
  // The string-keyed append below knows the built-in names only and
  // answers "not supported in this build" for a plugin, however it was
  // registered.  The options are the same table: a plugin QNN takes the
  // HTP options a built-in one does.  A plugin XpuPeak has no wiring for
  // runs with the provider's own defaults -- the person naming the library
  // asked for exactly that, and the fallback guard still fails a session
  // the provider does not take whole.
  if (ep.epDevicePtr)
  {
    EpOptions opts;
    if (!genericEpOptions(ep, opts, wantPlan))
      opts = {"", {}};
    return onnxAppendPluginDevice(rt, so, ep, opts.kv);
  }

  EpOptions opts;
  if (genericEpOptions(ep, opts, wantPlan))
  {
    std::vector<const char *> keys, vals;
    for (auto &kvp : opts.kv)
    {
      keys.push_back(kvp.first.c_str());
      vals.push_back(kvp.second.c_str());
    }
    return onnxStatusText(rt, api->SessionOptionsAppendExecutionProvider(
        so, opts.registrationName, keys.data(), vals.data(), keys.size()));
  }

  // ---- NNAPI: an exported function, not an OrtApi entry -----------------
  // Android's EP predates the generic string-keyed API and never moved onto
  // it, so registration goes through a plain exported symbol taking a flag
  // word.  That symbol lives in the runtime we dlopen'd, which is also why
  // this path cannot exist on a statically linked build -- and does not need
  // to, NNAPI being Android-only.
  if (providerKey == "NnapiExecutionProvider")
  {
    if (!rt.lib)
      return "NNAPI needs a dynamically loaded onnxruntime";

    using AppendNnapiFn = OrtStatus *(ORT_API_CALL *)(OrtSessionOptions *,
                                                      uint32_t);
    auto append = reinterpret_cast<AppendNnapiFn>(xpupeak::dynSym(
        rt.lib, "OrtSessionOptionsAppendExecutionProvider_Nnapi"));
    if (!append)
      return "this onnxruntime was built without the NNAPI provider";

    // NNAPI_FLAG_CPU_DISABLED (0x004).  NNAPI falls back to its own
    // nnapi-reference CPU implementation for anything the accelerator will
    // not take, and a row that quietly measured that would be an NPU number
    // in name only -- the same reason QNN is pinned to HTP and CoreML to
    // CPUAndNeuralEngine above.  A model the NPU cannot take then fails
    // loudly here instead, which is the honest outcome.  Ignored below
    // Android API 29; the app's minSdk is 33.
    return onnxStatusText(rt, append(so, 0x004));
  }

  // ---- Typed-options providers -----------------------------------------
  // Device 0 throughout: this backend enumerates providers, not the physical
  // GPUs behind them, so a multi-GPU box benchmarks its first device.
  if (providerKey == "CUDAExecutionProvider")
  {
    OrtCUDAProviderOptionsV2 *cuda = nullptr;
    if (OrtStatus *st = api->CreateCUDAProviderOptions(&cuda))
      return onnxStatusText(rt, st);
    std::string err = onnxStatusText(
        rt, api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, cuda));
    api->ReleaseCUDAProviderOptions(cuda);
    return err;
  }
  if (providerKey == "TensorrtExecutionProvider")
  {
    OrtTensorRTProviderOptionsV2 *trt = nullptr;
    if (OrtStatus *st = api->CreateTensorRTProviderOptions(&trt))
      return onnxStatusText(rt, st);

    // Stop the partitioner bisecting a graph it cannot take.
    //
    // When TensorRT fails to parse a graph it does not give up: it splits it
    // and retries, up to trt_max_partition_iterations (1000 by default),
    // hunting for the largest subgraph it can claim.  Every attempt logs the
    // same import failure, which is where the flood of "cannot be imported
    // into TensorRT" lines comes from -- four seconds and dozens of identical
    // errors for one float8 E5M2 graph it was never going to accept.
    //
    // None of that search can help here.  Every session in this backend runs
    // with CPU fallback disabled, so a partition TensorRT only partly claims
    // fails the session exactly as a rejected one does.  One attempt answers
    // the only question XpuPeak asks: all of it, or none.
    {
      const char *keys[] = {"trt_max_partition_iterations"};
      const char *vals[] = {"1"};
      if (OrtStatus *st = api->UpdateTensorRTProviderOptions(trt, keys, vals, 1))
        XPUPEAK_VLOG("onnx: trt_max_partition_iterations rejected: %s\n",
                     onnxStatusText(rt, st).c_str());
    }

    std::string err = onnxStatusText(
        rt, api->SessionOptionsAppendExecutionProvider_TensorRT_V2(so, trt));
    api->ReleaseTensorRTProviderOptions(trt);
    return err;
  }
  if (providerKey == "DnnlExecutionProvider")
  {
    OrtDnnlProviderOptions *dnnl = nullptr;
    if (OrtStatus *st = api->CreateDnnlProviderOptions(&dnnl))
      return onnxStatusText(rt, st);
    std::string err = onnxStatusText(
        rt, api->SessionOptionsAppendExecutionProvider_Dnnl(so, dnnl));
    api->ReleaseDnnlProviderOptions(dnnl);
    return err;
  }
  if (providerKey == "ROCMExecutionProvider")
  {
    OrtROCMProviderOptions rocm{};
    rocm.device_id = 0;
    return onnxStatusText(
        rt, api->SessionOptionsAppendExecutionProvider_ROCM(so, &rocm));
  }
  if (providerKey == "MIGraphXExecutionProvider")
  {
    OrtMIGraphXProviderOptions mgx{};
    mgx.device_id = 0;
    return onnxStatusText(
        rt, api->SessionOptionsAppendExecutionProvider_MIGraphX(so, &mgx));
  }

  return "XpuPeak has no session wiring for " + providerKey + " yet";
}

} // namespace

// Attach-only check for the viability probe: provider registration with no
// model behind it.  A target the provider cannot serve (OpenVINO NPU with
// no NPU, a QNN backend_path pointing at a missing library) fails here,
// before any graph is built or compiled.
std::string onnxProviderAttach(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  // The CPU EP is implicit and needs no registration; it always attaches.
  if (ep.providerKey == "CPUExecutionProvider")
    return std::string();

  // Provider appends log through ORT's DefaultLogger, which only exists
  // once an Env has registered it.  Session creation always builds the
  // Env first; this attach-only path must do the same, or EPs that log at
  // registration (TensorRT, CUDA) fail with "Attempt to use DefaultLogger
  // but none has been registered" instead of attaching.
  if (!onnxEnv(rt))
    return "onnxruntime environment creation failed: " + onnxEnvError();

  OrtSessionOptions *so = nullptr;
  if (OrtStatus *st = rt.api->CreateSessionOptions(&so))
    return onnxStatusText(rt, st);
  // Appending a target with no hardware behind it (OpenVINO NPU with no
  // NPU) makes the provider log straight to the console, below any ORT
  // log level -- the same class of spam session creation already mutes.
  // Mute the append; the returned status still carries the reason.
  std::string err;
  {
    xpupeak::ScopedConsoleMute mute;
    err = appendProvider(rt, so, ep, /*wantPlan=*/false);
  }
  rt.api->ReleaseSessionOptions(so);
  return err;
}

// Where a profile file may be written.  Never the working directory: this is
// a benchmark, not something that should leave files where it was run from.
static std::string profilePrefixPath()
{
#ifdef _WIN32
#ifdef _MSC_VER
  char *tmpBuf = nullptr;
  size_t tmpLen = 0;
  if (_dupenv_s(&tmpBuf, &tmpLen, "TEMP") != 0) tmpBuf = nullptr;
  std::string out = std::string(tmpBuf ? tmpBuf : ".") + "\\xpupeak_onnx_prof";
  free(tmpBuf);
  return out;
#else
  const char *tmp = std::getenv("TEMP");
  return std::string(tmp ? tmp : ".") + "\\xpupeak_onnx_prof";
#endif
#else
#ifdef _MSC_VER
  char *tmpBuf = nullptr;
  size_t tmpLen = 0;
  if (_dupenv_s(&tmpBuf, &tmpLen, "TMPDIR") != 0) tmpBuf = nullptr;
  std::string dir = tmpBuf ? tmpBuf : "/tmp";
  free(tmpBuf);
#else
  const char *tmp = std::getenv("TMPDIR");
  std::string dir = tmp ? tmp : "/tmp";
#endif
  if (!dir.empty() && dir.back() == '/')
    dir.pop_back();
  return dir + "/xpupeak_onnx_prof";
#endif
}

// ORT appends a timestamp to the prefix when it writes the profile. Make the
// prefix itself unique so a failed session can remove only its own file.
static std::string uniqueProfilePrefixPath()
{
  static std::atomic<uint64_t> serial{0};
  const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
#ifdef _WIN32
  const uint64_t pid = static_cast<uint64_t>(_getpid());
#else
  const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
  return profilePrefixPath() + "_" + std::to_string(pid) + "_" +
         std::to_string(now) + "_" +
         std::to_string(serial.fetch_add(1, std::memory_order_relaxed));
}

// SessionEndProfiling gives us the exact path on success. A provider can
// reject the model while creating the session, though, after ORT has already
// opened a profile file and before there is a session to end. The unique
// prefix above gives that failure path a safe cleanup target.
//
// Names are compared in the platform's own encoding.  The walk crosses every
// file in the temp directory, and on Windows path::string() converts to the
// ANSI code page and *throws* on a name that has no spelling there -- one
// such file in %TEMP% then killed the run at the first refused session,
// whatever the runtime or provider.
static void removeProfileArtifacts(const std::string &prefix)
{
  if (prefix.empty())
    return;

  const std::filesystem::path prefixPath(prefix);
  const std::filesystem::path dir = prefixPath.parent_path().empty()
      ? std::filesystem::path(".") : prefixPath.parent_path();
  const std::filesystem::path::string_type namePrefix =
      prefixPath.filename().native();

  std::error_code ec;
  std::filesystem::directory_iterator it(dir, ec), end;
  for (; !ec && it != end; it.increment(ec))
  {
    const std::filesystem::path::string_type name =
        it->path().filename().native();
    if (name.compare(0, namePrefix.size(), namePrefix) != 0)
      continue;

    std::error_code removeEc;
    std::filesystem::remove(it->path(), removeEc);
    if (removeEc)
      XPUPEAK_VLOG("onnx: could not remove profile %s: %s\n",
                   it->path().string().c_str(), removeEc.message().c_str());
  }
}

// A model's bytes in a file of their own, for a provider that compiles only
// a model on disk, removed when this goes out of scope -- once the session is
// built, which is when the provider compiles it.  The path is built and
// handed to the runtime in the platform's own encoding (wide on Windows,
// which is what ORTCHAR_T is there), never through the ANSI code page: a
// %TEMP% under a user name with no spelling there must not fail the build.
struct ModelFile
{
  std::filesystem::path path;

  std::string write(const std::string &bytes)
  {
    static std::atomic<uint64_t> serial{0};
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec)
      return "no temporary directory to write the model to: " + ec.message();
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(_getpid());
#else
    const uint64_t pid = static_cast<uint64_t>(getpid());
#endif
    const auto now = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    const std::string name = "xpupeak_onnx_model_" + std::to_string(pid) + "_" +
                             std::to_string(now) + "_" +
                             std::to_string(serial.fetch_add(1, std::memory_order_relaxed)) +
                             ".onnx";
    const std::filesystem::path file = dir / name;
    {
      std::ofstream out(file, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), (std::streamsize)bytes.size());
      out.close();
      if (!out)
      {
        std::filesystem::remove(file, ec);
        return "could not write the model to the temporary directory";
      }
    }
    path = file;
    return std::string();
  }

  ~ModelFile()
  {
    if (path.empty())
      return;
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (ec)
      XPUPEAK_VLOG("onnx: could not remove the model file %s: %s\n",
                   path.u8string().c_str(), ec.message().c_str());
  }
};

const char *onnxProfileTypeName(int dtype)
{
  switch (dtype)
  {
  case ONNX_DT_FLOAT:    return "float";
  case ONNX_DT_FLOAT16:  return "float16";
  case ONNX_DT_BFLOAT16: return "bfloat16";
  default:               return ""; // quantized: no plain kernel to check
  }
}

// ONNX Runtime writes its profile as one JSON array of events,
//
//   {"cat" : "Node", ..., "name" :"n0_kernel_time","args" : {...}},
//
// and a kernel's event carries its op_name and input_type_shape together in
// its args -- in no fixed order, which differs from one event to the next, so
// either can come first.  A search that strays past the event's own braces
// reads a neighbour's field instead, and which neighbour depends on how long
// the lines in between happened to be: the fp16 probe's MatMul read as
// float16 on one run and float on the next, the float16 being the input of
// the Cast that runs before it.  So the events are delimited first, by
// matching braces outside strings, and every field is read from inside the
// one it belongs to.  That is all the structure needed; no JSON library.

static size_t profileSkipSpace(const std::string &s, size_t i)
{
  while (i < s.size() &&
         (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
    i++;
  return i;
}

// Just past the string that opens at `i`, or npos when it never closes.
static size_t profileSkipString(const std::string &s, size_t i)
{
  for (i++; i < s.size(); i++)
  {
    if (s[i] == '\\')
      i++;
    else if (s[i] == '"')
      return i + 1;
  }
  return std::string::npos;
}

// The next event at or after `from`, which moves past it; empty when there
// are no more.  A last event the file cuts off runs to the end of the file.
static std::string profileNextEvent(const std::string &json, size_t &from)
{
  const size_t begin = json.find('{', from);
  from = json.size();
  if (begin == std::string::npos)
    return std::string();
  int depth = 0;
  for (size_t i = begin; i < json.size();)
  {
    const char c = json[i];
    if (c == '"')
    {
      i = profileSkipString(json, i);
      continue;
    }
    if (c == '{' || c == '[')
      depth++;
    else if ((c == '}' || c == ']') && --depth == 0)
    {
      from = i + 1;
      break;
    }
    i++;
  }
  return json.substr(begin, from - begin);
}

// Where the value of `key` starts in one event, or npos.  ONNX Runtime
// writes `"op_name" : "QLinearMatMul"`, spaces around the colon included, so
// the separator is skipped rather than matched literally -- a fixed
// `"op_name":"` finds nothing.
static size_t profileValueAt(const std::string &ev, const char *key)
{
  const std::string quoted = std::string("\"") + key + "\"";
  for (size_t at = ev.find(quoted); at != std::string::npos;
       at = ev.find(quoted, at + 1))
  {
    const size_t colon = profileSkipSpace(ev, at + quoted.size());
    if (colon < ev.size() && ev[colon] == ':')
      return profileSkipSpace(ev, colon + 1);
  }
  return std::string::npos;
}

// The contents of the string that opens at `i`, or empty when none does.
static std::string profileStringAt(const std::string &ev, size_t i)
{
  if (i >= ev.size() || ev[i] != '"')
    return std::string();
  const size_t end = profileSkipString(ev, i);
  if (end == std::string::npos)
    return std::string();
  return ev.substr(i + 1, end - i - 2);
}

// The element type of the first tensor in one event's input_type_shape --
// `[{"float16":[32,32]},{"float16":[32,32]}]` -- or empty when it lists none.
static std::string profileFirstInputType(const std::string &ev)
{
  size_t i = profileValueAt(ev, "input_type_shape");
  if (i >= ev.size() || ev[i] != '[')
    return std::string();
  i = profileSkipSpace(ev, i + 1);
  if (i >= ev.size() || ev[i] != '{')
    return std::string();
  return profileStringAt(ev, profileSkipSpace(ev, i + 1));
}

std::vector<std::string> onnxCollectExecutedOps(const OrtRuntime &rt,
                                                OrtSession *session,
                                                std::string *opInType,
                                                const char *ofOp)
{
  std::vector<std::string> ops;
  if (opInType)
    opInType->clear();
  if (!session)
    return ops;

  OrtAllocator *alloc = nullptr;
  if (OrtStatus *st = rt.api->GetAllocatorWithDefaultOptions(&alloc))
  {
    rt.api->ReleaseStatus(st);
    return ops;
  }

  char *path = nullptr;
  if (OrtStatus *st = rt.api->SessionEndProfiling(session, alloc, &path))
  {
    XPUPEAK_VLOG("onnx: SessionEndProfiling failed: %s\n",
                 onnxStatusText(rt, st).c_str());
    return ops;
  }
  if (!path)
    return ops;

  std::string file(path);
  if (OrtStatus *st = rt.api->AllocatorFree(alloc, path))
    rt.api->ReleaseStatus(st);

  std::ifstream in(file, std::ios::binary);
  std::string json((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  in.close();
  XPUPEAK_VLOG("onnx: profile %s (%zu bytes)\n", file.c_str(), json.size());
  std::remove(file.c_str());

  // Every executed kernel's event carries an op_name; the session's own
  // events and each run's carry none.
  for (size_t at = 0;;)
  {
    const std::string ev = profileNextEvent(json, at);
    if (ev.empty())
      break;
    std::string name = profileStringAt(ev, profileValueAt(ev, "op_name"));
    if (name.empty())
      continue;

    // The element type of the kernel's first input, from its own event.
    const bool wanted = ofOp ? (name == ofOp)
                             : (name == "MatMul" || name == "FusedMatMul" ||
                                name == "Gemm");
    if (opInType && opInType->empty() && wanted)
      *opInType = profileFirstInputType(ev);

    ops.push_back(std::move(name));
  }
  return ops;
}

size_t onnxCountOp(const std::vector<std::string> &ops, const char *name)
{
  size_t n = 0;
  for (const auto &op : ops)
    if (op == name)
      n++;
  return n;
}

std::string onnxJoinOps(const std::vector<std::string> &ops)
{
  std::vector<std::string> seen;
  for (const auto &op : ops)
    if (std::find(seen.begin(), seen.end(), op) == seen.end())
      seen.push_back(op);
  return xpupeak::joined(seen);
}

// The kernels that do the multiply in integer arithmetic, across providers.
// Matched loosely because providers prefix and suffix their own fusions.
static const char *kQuantMarkers[] = {
  "QLinearMatMul", "MatMulInteger", "QGemm", "QLinearGemm",
  "MatMulIntegerToFloat", "QuantizeLinearMatMul", "QOrderedMatMul",
  // The same arithmetic as the int8_qdq_conv1x1 row spells it.
  "QLinearConv", "ConvInteger",
  // Weight-only: ORT's own kernel for narrow blocked weights against
  // floating-point activations, and what a quantized language model runs on.
  "MatMulNBits",
};

std::string onnxQuantizedKernelName(const std::vector<std::string> &ops)
{
  for (const auto &op : ops)
    for (const char *m : kQuantMarkers)
      if (op.find(m) != std::string::npos)
        return op;
  return std::string();
}

size_t onnxCountQuantizedKernels(const std::vector<std::string> &ops)
{
  size_t n = 0;
  for (const auto &op : ops)
    for (const char *m : kQuantMarkers)
      if (op.find(m) != std::string::npos)
      {
        n++;   // once per launch: MatMulIntegerToFloat also holds MatMulInteger
        break;
      }
  return n;
}

bool onnxOpsRanQuantizedMatMul(const std::vector<std::string> &ops)
{
  if (ops.empty())
    return true;          // no profile to judge by; do not reject on silence

  bool sawQuantizeNode = false, sawPlainMatMul = false;
  for (const auto &op : ops)
  {
    // Exact names: "MatMul" is a substring of QLinearMatMul and
    // MatMulInteger, so a loose match here would reject every success.  A
    // float Conv beside the quantize nodes is the int8_qdq_conv1x1 row left
    // unfused, the same failure spelled the other way.
    if (op == "MatMul" || op == "Gemm" || op == "FusedMatMul" ||
        op == "Conv" || op == "FusedConv" || op == "NhwcFusedConv")
      sawPlainMatMul = true;
    if (op == "DequantizeLinear" || op == "QuantizeLinear")
      sawQuantizeNode = true;
  }
  return !(sawPlainMatMul && sawQuantizeNode);
}

// Turns on the profile, whose files all start with the prefix this returns.
static std::string enableProfiling(const OrtRuntime &rt, OrtSessionOptions *so)
{
  const std::string prefix = uniqueProfilePrefixPath();
#ifdef _WIN32
  std::wstring wide(prefix.begin(), prefix.end());
  OrtStatus *st = rt.api->EnableProfiling(so, wide.c_str());
#else
  OrtStatus *st = rt.api->EnableProfiling(so, prefix.c_str());
#endif
  if (st)
    XPUPEAK_VLOG("onnx: EnableProfiling rejected: %s\n",
                 onnxStatusText(rt, st).c_str());
  return prefix;
}

// Which optimizers a session runs, and what its log says.  The flags are
// onnxCreateSession()'s.
static void setOptimizers(const OrtRuntime &rt, OrtSessionOptions *so, const onnx_ep_info_t &ep,
                          bool keepConstantsUnfolded, bool keepQdqUnfused, bool keepQdqInPlace)
{
  const OrtApi *api = rt.api;
  // Optimizers this backend turns off, set once: ORT keeps one value per
  // config key, so a second AddSessionConfigEntry for the same key silently
  // replaces the first and warns about it.
  //
  // MatMulAddFusion rewrites `MatMul` + `Add` into a single `Gemm`, and
  // several NPU providers implement MatMul but not Gemm -- the CoreML EP
  // accepts 20 of the transformer block's 22 nodes and refuses exactly the
  // two fused ones, failing the whole session under the fallback guard
  // (addProvider).  It is disabled for every provider, the CPU one included: the
  // point is that each runs the graph as authored, and a provider running a
  // differently-optimised graph is not being compared with the others.
  //
  // ConstantFolding is disabled only for the throughput models, whose two
  // operands are both constants and would otherwise be multiplied once at
  // load time.
  std::string disabled = "MatMulAddFusion";
  if (keepConstantsUnfolded)
    disabled += ";ConstantFolding";
  // See the header: QLinearMatMul cannot carry float8, so letting the QDQ
  // selector fire on a float8 graph turns a valid model into an invalid one.
  if (keepQdqUnfused)
    disabled += ";QDQSelectorActionTransformer";
  if (keepQdqInPlace)
    disabled += ";QDQPropagationTransformer";
  OrtStatus *st = api->AddSessionConfigEntry(
      so, "optimization.disable_specified_optimizers", disabled.c_str());
  if (st)
    XPUPEAK_VLOG("onnx: disable_specified_optimizers rejected: %s\n",
                 onnxStatusText(rt, st).c_str());

  // A provider that takes only the graph as authored (see the header).
  if (onnxProviderNeedsUnoptimizedGraph(ep))
  {
    st = api->SetSessionGraphOptimizationLevel(so, ORT_DISABLE_ALL);
    if (st)
      XPUPEAK_VLOG("onnx: graph optimization level rejected: %s\n",
                   onnxStatusText(rt, st).c_str());
    // Strict: a D3D12 Agility runtime other than the one the provider was
    // built against fails the session, instead of running it on whatever
    // D3D12 the OS has -- which Microsoft does not support for this provider,
    // and whose number would be reported under its name.
    st = api->AddSessionConfigEntry(so, "ep.winmlcgexecutionprovider.agility_sdk_strict", "1");
    if (st)
      XPUPEAK_VLOG("onnx: agility_sdk_strict rejected: %s\n", onnxStatusText(rt, st).c_str());
  }

  // Which provider took each node, for a probe under --verbose: ORT lists
  // the placements only when the session's logger is at VERBOSE, and does
  // it before the fallback guard refuses the session -- so the list
  // names the very nodes behind "assigned to the default CPU EP".
  if (g_placementLogDepth.load(std::memory_order_relaxed) > 0 && xpupeak::verboseEnabled() &&
      ep.providerKey != "CPUExecutionProvider")
  {
    st = api->SetSessionLogSeverityLevel(so, ORT_LOGGING_LEVEL_VERBOSE);
    if (st)
      XPUPEAK_VLOG("onnx: session log severity rejected: %s\n", onnxStatusText(rt, st).c_str());
  }
}

// Registers the provider, alone.  Returns why it could not be, or empty.
static std::string addProvider(const OrtRuntime &rt, OrtSessionOptions *so, const onnx_ep_info_t &ep, bool wantPlan)
{
  // The CPU EP is implicit -- every session already has it -- so it is the
  // one provider that needs no registration and keeps its fallback.
  if (ep.providerKey == "CPUExecutionProvider")
    return std::string();
  const std::string error = appendProvider(rt, so, ep, wantPlan);
  if (!error.empty())
    return error;

  // The honesty guard: a graph this EP cannot take entirely must fail
  // loudly, not fall back to the bundled CPU EP and report a CPU number
  // under an NPU heading.
  if (OrtStatus *st = rt.api->AddSessionConfigEntry(so, "session.disable_cpu_ep_fallback", "1"))
    XPUPEAK_VLOG("onnx: disable_cpu_ep_fallback rejected: %s\n",
                 onnxStatusText(rt, st).c_str());
  return std::string();
}

// The build itself, from the bytes or from `modelFile` where that was written.
// `console` receives what the build printed where the plan was asked for.
static OrtStatus *buildSession(const OrtRuntime &rt, OrtEnv *env, OrtSessionOptions *so,
                               const std::string &modelBytes, const ModelFile &modelFile, bool wantPlan,
                               OrtSession *&session, std::string &console)
{
  // Registering a provider can drag in a second copy of the ONNX schema
  // registry -- the XNNPACK EP emits hundreds of "Schema error: ... already
  // registered" lines from the bundled ONNX library, straight to the console
  // and below any ORT log level.  Mute the build; --verbose keeps it visible.
  // When the CoreML provider was asked for its compute plan, the console is
  // where it arrives (NSLog, one line per operation, before the session is
  // initialised), so that build is captured rather than discarded.
  xpupeak::ScopedConsoleMute mute(wantPlan ? xpupeak::ScopedConsoleMute::Capture::Always
                                           : xpupeak::ScopedConsoleMute::Capture::Verbose);
  OrtStatus *st = modelFile.path.empty()
                      ? rt.api->CreateSessionFromArray(env, modelBytes.data(), modelBytes.size(), so, &session)
                      : rt.api->CreateSession(env, modelFile.path.native().c_str(), so, &session);
  if (wantPlan)
  {
    mute.finish();
    console = mute.text();
  }
  return st;
}

// The placement guard: why a session's plan, in what its build printed, puts
// it on another unit than `unit`, or empty.  ORT's fallback guard proved the
// provider took every node; this proves its runtime ran them on the unit the
// row is named for, by the same 5%-of-cost rule the native Core ML backend
// applies to its own plans.  A plan that never arrived -- an OS before
// macOS 14.4 / iOS 17.4, where MLComputePlan does not exist and the
// provider says so through its logger -- leaves the session unverified
// rather than refused: it is what every other provider gets, and the
// verbose log says which it was.
static std::string placedElsewhere(const std::string &console, const OnnxCoremlUnit &unit)
{
  const OnnxCoremlPlan plan = onnxParseCoremlPlan(console);
  if (!plan.known)
  {
    XPUPEAK_VLOG("onnx: no compute plan from the CoreML provider (%s); placement unverified\n",
                 plan.failure.empty() ? "no placement lines on the console" : plan.failure.c_str());
    return std::string();
  }
  size_t onUnit = 0;
  for (const auto &op : plan.ops)
    onUnit += (op.device == unit.cls) ? 1 : 0;
  XPUPEAK_VLOG("onnx: compute plan: %zu of %zu operations on %s\n", onUnit, plan.ops.size(),
               unit.name.c_str());
  return onnxCoremlPlanOffDeviceReason(plan, unit.cls, unit.name);
}

OnnxSessionResult onnxCreateSession(const OrtRuntime &rt,
                                    const onnx_ep_info_t &ep,
                                    const std::string &modelBytes,
                                    bool keepConstantsUnfolded,
                                    bool profile,
                                    bool keepQdqUnfused,
                                    bool verifyPlacement,
                                    bool keepQdqInPlace)
{
  OnnxSessionResult res;
  const OrtApi *api = rt.api;

  // Every build states its plan first (include/common/ml/ml_build.h).
  res.error = xpupeak::mlBuildUnguarded();
  if (!res.error.empty())
    return res;

  // A lost device is not asked again: the runtime takes as long to say so as
  // it did the first time (182 s a session on a wedged HTP), and a test's
  // ladder or its next form would otherwise keep asking until the test ends.
  if (ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
  {
    res.error = "device lost earlier in this run; no further sessions are built on it";
    return res;
  }

  // The one provider whose runtime can be asked where the work went.  The
  // unit is the one its MLComputeUnits request names; a request no single
  // unit answers for is not verified.
  const OnnxCoremlUnit unit =
      (verifyPlacement && ep.providerKey == "CoreMLExecutionProvider")
          ? onnxCoremlUnitFor(kCoremlComputeUnits)
          : OnnxCoremlUnit{};
  const bool wantPlan = !unit.cls.empty();

  OrtEnv *env = onnxEnv(rt);
  if (!env)
  {
    res.error = "onnxruntime environment creation failed: " + onnxEnvError();
    return res;
  }

  OrtSessionOptions *so = nullptr;
  if (OrtStatus *st = api->CreateSessionOptions(&so))
  {
    res.error = onnxStatusText(rt, st);
    return res;
  }
  std::string profilePrefix;
  auto refuse = [&](const std::string &why) {
    if (so)
      api->ReleaseSessionOptions(so);
    removeProfileArtifacts(profilePrefix);
    res.error = why;
    return res;
  };

  if (profile)
    profilePrefix = enableProfiling(rt, so);
  setOptimizers(rt, so, ep, keepConstantsUnfolded, keepQdqUnfused, keepQdqInPlace);
  if (const std::string why = addProvider(rt, so, ep, wantPlan); !why.empty())
    return refuse(why);

  // A provider that compiles only a model on disk gets one: the bytes in a
  // file of their own, removed as soon as the session is built (see the
  // header).
  ModelFile modelFile;
  if (onnxProviderNeedsModelFile(ep))
  {
    if (const std::string why = modelFile.write(modelBytes); !why.empty())
      return refuse(why);
    XPUPEAK_VLOG("onnx: %s builds from a model file, %s (%zu bytes)\n", ep.providerKey.c_str(),
                 modelFile.path.u8string().c_str(), modelBytes.size());
  }

  OrtSession *session = nullptr;
  std::string console;
  OrtStatus *st = buildSession(rt, env, so, modelBytes, modelFile, wantPlan, session, console);
  api->ReleaseSessionOptions(so);
  so = nullptr;
  if (st)
    return refuse(onnxStatusText(rt, st));
  // Success and no session is a combination the API does not promise but has
  // been seen: the caller then reports a failure with an empty reason.
  if (!session)
    return refuse("the runtime returned no session and no error");

  if (wantPlan)
    if (const std::string why = placedElsewhere(console, unit); !why.empty())
    {
      api->ReleaseSession(session);
      res.offDevice = true;
      return refuse(why);
    }

  g_deviceOpened.store(true, std::memory_order_relaxed);
  res.session = session;
  return res;
}

#endif // ENABLE_ONNX
