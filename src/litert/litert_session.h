#ifndef XPUPEAK_LITERT_SESSION_H
#define XPUPEAK_LITERT_SESSION_H

// One compiled LiteRT model on one accelerator, with its input and output
// buffers, plus what the runtime says about where its operations ran.  Pure
// C++ surface over the dlopen'd C API; every test is a .cpp against this.

#include "litert_peak.h"
#include "litert_runtime.h"
#include "tflite_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Per-session knobs.  The accelerator comes from the device; these are the
// policies a test varies on top of it.
struct LitertSessionConfig
{
  // GPU: the precision the accelerator computes in.  Default lets ML Drift
  // choose (fp16 on mobile GPUs); Fp32 forces full precision; Fp16 forces
  // half storage and arithmetic; Fp16WithFp32Accum keeps fp32 accumulation
  // in the matmul-class operators.  Ignored elsewhere.
  LiteRtDelegatePrecision gpuPrecision = kLiteRtDelegatePrecisionDefault;
  // GPU: allow the accelerator's 8-bit FULLY_CONNECTED and convolution
  // kernels (allow_src_quantized_fc_conv_ops); without it the accelerator
  // computes a quantized layer in float.  LitertForm::gpuInt8Kernels.
  bool gpuInt8Kernels = false;
  // GPU: enable_constant_tensors_sharing, which the option above is
  // documented to need (LitertPlan::gpuShareConstants says for which graphs).
  // Never sent to the WebGPU accelerator, which crashes on it (create()).
  bool gpuShareConstants = false;
  // GPU: build the GPU graph through the IrModel pipeline (use_ir_model,
  // ABI 1.1.0).  LitertForm::gpuIrModel.
  bool gpuIrModel = false;
  // CPU: XNNPACK threads; 0 = every hardware thread.
  int cpuThreads = 0;
  // Record per-operation events so profileOps() can name what ran where.
  // Costs a little per run; used for placement checks, never for a timing.
  bool profile = false;
};

class LitertSession
{
public:
  // Loads the model bytes (kept alive by the session, LiteRT reads them in
  // place), compiles it for the device's accelerator, allocates its buffers.
  // Null with `error` set when any step fails: the runtime's own message,
  // with whatever LiteRT logged while failing, is the answer the row reports.
  static std::unique_ptr<LitertSession> create(const LitertRuntime &rt,
                                               const litert_device_info_t &dev,
                                               xpupeak_tflite::TfliteBytes &&model,
                                               const LitertSessionConfig &cfg,
                                               std::string &error);
  ~LitertSession();

  // Creation cost in microseconds: model load plus compilation (on an NPU,
  // the vendor compiler; on the GPU, shader compilation and weight upload).
  double createUs = 0.0;
  // The first inference, which finishes what creation deferred (XNNPACK
  // packs its weights then, the GPU accelerator uploads); zero until run.
  double firstRunUs = 0.0;

  // Did every operation land on the device this session was created for?
  // Always true on the CPU.  For the GPU and NPU this is LiteRT's own
  // answer (LiteRtCompiledModelIsFullyAccelerated): the runtime keeps the
  // CPU as a fallback for anything an accelerator declines, and a matmul
  // that fell back would otherwise be timed on the CPU under the
  // accelerator's name.  `offDevice()` names what fell back when the
  // profiler can say, and explains the refusal otherwise.
  bool onDevice() const { return fullyAccelerated_; }
  std::string offDevice() const;

  // Copy `bytes` into input `i`; fails when the size disagrees with the
  // buffer LiteRT allocated.
  bool writeInput(size_t i, const void *data, size_t bytes, std::string &error);

  // One inference.  The GPU accelerator may return before the GPU has
  // finished (its OpenCL path submits and does not wait by default), so a
  // run is complete only once sync() has returned.
  bool run(std::string &error);

  // Wait for every run so far to finish: a read lock on the first output
  // waits on whatever the accelerator left pending.  Free where the run
  // already waited.
  bool sync(std::string &error);

  // Mean microseconds per inference over `n` of them, the batch ended with
  // a sync() so the time covers the accelerator's completion and not just
  // its submissions; with `syncEach` every run is waited for on its own,
  // which is what a caller that reads each result pays.  On the WebGPU
  // accelerator a batch also waits every kWebGpuRunsPerRead runs: every run
  // left in flight holds a fence, and on NVIDIA a file descriptor.
  // Negative with `error` set on failure.
  double timeRuns(unsigned n, std::string &error, bool syncEach = false);

  // Bytes of output `i` after the last run().
  bool outputBytes(size_t i, std::vector<uint8_t> &out, std::string &error);

  // Set every byte of output `i` to `byte` -- a marker the run should
  // overwrite, so a check can tell an answer never written from a wrong one.
  bool fillOutput(size_t i, uint8_t byte, std::string &error);

  // One profiled run: the operator events LiteRT recorded, each as
  // "TAG [source]" where the source says whether the interpreter (CPU
  // reference kernels), a delegate (XNNPACK, the GPU accelerator) or the
  // LiteRT runtime itself executed it.  Empty when profiling is off;
  // `runFailed`, when given, says whether it was the graph's run that failed.
  std::vector<std::string> profileOps(std::string &error, bool *runFailed = nullptr);

  // GPU API reported by the compiled delegate's tensor buffer requirements
  // ("OpenCL", "OpenGL", "WebGPU", "Metal", "Vulkan"), or empty when no
  // tensor uses a GPU buffer type.  "OpenGL" too when the OpenCL accelerator
  // said it fell back to OpenGL ES, whatever its requirements list.
  const std::string &gpuBackend() const { return gpuBackend_; }

  // What LiteRT said while it loaded and compiled the model.  The WebGPU
  // accelerator brings its device up at the first model an environment
  // compiles, and names the adapter it selected there.
  const std::string &creationLog() const { return creationLog_; }

private:
  LitertSession() = default;

  // The steps of create(), in order, each saying what failed and LiteRT's status.
  bool compile(std::string &console, std::string &what, LiteRtStatus &st);
  void readPlacement();
  bool allocateBuffers(std::string &what, LiteRtStatus &st);

  const LitertRuntime *rt_ = nullptr;
  LiteRtEnvironment env_ = nullptr;      // shared per accelerator, not owned
  LiteRtOptions options_ = nullptr;
  LiteRtModel model_ = nullptr;
  LiteRtCompiledModel compiled_ = nullptr;
  xpupeak_tflite::TfliteBytes bytes_;
  std::vector<LiteRtTensorBuffer> inputs_, outputs_;
  std::vector<size_t> inputBytes_, outputBytes_;
  bool fullyAccelerated_ = true;
  std::string took_;     // partitionWords: what a compiler plugin took, when not all
  std::string placed_;   // delegationWords: where the runtime put the operators, when not all on target
  std::string gpuBackend_;
  std::string creationLog_;
  bool profile_ = false;
  bool holdsEnv_ = false;
  bool ran_ = false;
  unsigned runsPerRead_ = 0;   // timeRuns: most runs in flight before a sync; 0 = no limit
  LitertAccel accel_ = LitertAccel::Cpu;
  std::string accelName_;
};

// Drain LiteRT's sink logger into the run log (debug under --verbose, errors
// and warnings always) and return the drained text.  Called after every
// creation and failure so a refusal carries the runtime's own words.
std::string litertDrainLog(const LitertRuntime &rt);

// Bring up an accelerator's environment without compiling anything (a
// session would do the same on demand); false with `error` set when LiteRT
// refuses.  Lets a probe inspect which accelerator library loaded before it
// risks a compile.
bool litertPrepareEnvironment(const LitertRuntime &rt, LitertAccel accel, std::string &error);

// What LiteRT logged while creating an accelerator's environment (for
// example, which NPU dispatch library it loaded).
std::string litertEnvironmentLog(LitertAccel accel);

// Tear down an accelerator's environment; the next session rebuilds it.
// No session may be alive on it.  What its sessions taught -- the warnings
// they print anyway, the floor and the profiles below -- goes with it.
void litertResetEnvironment(const LitertRuntime &rt, LitertAccel accel);

// The least time a session on this accelerator has taken to create, in
// microseconds (0 before the first): what creating one costs whatever its
// graph, which a ladder sets apart before scaling the rest with the size.
// On a Dimensity 7300 every NPU session took 15 s, from a 64-value
// multiply up: LiteRT 2.3.0's MediaTek compiler plugin loads the
// NeuronAdapter three times a compile, and each load first spends 5 s
// failing to ask NeuroPilot's service its version
// (GetNeuroPilotMagicNumber; the "Magic number" line never comes).
double litertCreateFloorUs(LitertAccel accel);

// Whether a profile on this accelerator can still name a kernel: false once
// a profiled run that worked named none (litertNoteUnnamedProfile).  An NPU's
// dispatch is one operator to LiteRT's profiler, whatever its graph, so
// every profile there names nothing, and each costs a compile of its own.
bool litertProfilesNameKernels(LitertAccel accel);
void litertNoteUnnamedProfile(LitertAccel accel);

#endif // XPUPEAK_LITERT_SESSION_H
