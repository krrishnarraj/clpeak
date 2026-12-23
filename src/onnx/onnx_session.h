#ifndef XPUPEAK_ONNX_SESSION_H
#define XPUPEAK_ONNX_SESSION_H

// Session construction shared by every ONNX benchmark: one OrtEnv per
// process, per-EP registration options, and the honesty guard -- sessions
// on a non-CPU EP are created with ORT's CPU fallback disabled, so a graph
// the EP cannot run entirely fails session creation (and the row reports
// Unsupported) instead of silently measuring the CPU.

#include <cstdint>
#include <string>
#include <vector>

#include "onnx_runtime.h"
#include "onnx_peak.h"

// Process-wide OrtEnv (created on first use; log level follows --verbose),
// never released: a change of plugin libraries is synced onto it.  Null
// when the runtime refuses to create one, with the reason in
// onnxEnvError(); a refusal is remembered rather than retried.
OrtEnv *onnxEnv(const OrtRuntime &rt);
std::string onnxEnvError();

struct OnnxSessionResult
{
  OrtSession *session = nullptr;
  std::string error;               // set when session == nullptr
  // The provider took the graph but its runtime placed the work on another
  // unit (onnx_coreml_plan.h): a refusal about size or shape, not about the
  // format, so a ladder may climb past it where it would stop at any other.
  bool offDevice = false;
};

// Build a session for `ep` from in-memory model bytes (through a temporary
// file for a provider that needs one: onnxProviderNeedsModelFile).  For non-CPU EPs the
// EP is appended with XpuPeak's default options for that provider and CPU
// fallback is disabled.  On failure `error` carries a one-line reason
// suitable for a skip row.
// `keepConstantsUnfolded` stops ORT evaluating a subgraph of constants at
// load time.  Needed only by the throughput models whose operands are both
// initializers -- without it the whole matmul is computed once during session
// creation and every timed run measures nothing.
// `profile` records which kernels the provider actually runs; collect them
// afterwards with onnxCollectExecutedOps().
// `keepQdqUnfused` additionally holds off the QDQ selector, which rewrites
// DequantizeLinear/MatMul/QuantizeLinear into QLinearMatMul.  That fusion is
// what makes an int8 row an int8 row, but QLinearMatMul is an integer operator
// and has no float8 type constraint, so on a float8 graph the rewrite produces
// a model that fails its own type check -- "Type 'tensor(float8e4m3fn)' of
// input parameter (A_q) of operator (QLinearMatMul) is invalid".  A provider
// with real float8 matmul hardware consumes the QDQ nodes itself and never
// wanted the rewrite.
// `verifyPlacement` asks the provider's runtime where it put the work and
// refuses the session when that is not the unit the row is named for.
// Today that is the CoreML provider's compute plan (onnx_coreml_plan.h);
// every other provider is judged by the fallback guard alone.  It is off
// for the probes -- the viability check and the 32-cube fusion probe --
// which ask whether a graph builds and fuses, not where a real size runs:
// Core ML sends anything that small to the CPU, and verifying it would
// declare the provider dead on a machine whose Neural Engine takes every
// 2048-cube it is offered.
// `keepQdqInPlace` holds off QDQ propagation, which copies a quantize or a
// dequantize across a Reshape, Transpose, Squeeze, Unsqueeze, Slice or
// MaxPool, so that the quantized region grows past where the model ended it.
// A graph whose float parts are meant to stay float needs it: without it,
// ONNX Runtime's CPU provider ran the fp32 transformer block's attention
// scores as MatMulIntegerToFloat, int8 arithmetic that no Q/DQ node asked for.
OnnxSessionResult onnxCreateSession(const OrtRuntime &rt,
                                    const onnx_ep_info_t &ep,
                                    const std::string &modelBytes,
                                    bool keepConstantsUnfolded = false,
                                    bool profile = false,
                                    bool keepQdqUnfused = false,
                                    bool verifyPlacement = true,
                                    bool keepQdqInPlace = false);

// Names of the kernels a profiled session executed, one entry per kernel
// launch in execution order -- so a kernel that ran twice appears twice.
// Empty when profiling was off or unavailable.
//
// This answers a question no timing can: whether a row measured the operation
// its name claims.  ONNX Runtime rewrites graphs before running them, and a
// provider that declines to fuse a quantized matmul will dequantize the
// operands and multiply them in floating point instead -- producing a
// perfectly good number that is not an int8 number at all.  Duplicates are
// kept because counts matter too: a graph shape that adds one more Cast to
// a provider that already casts once is running an extra pass, and the
// shape probe compares the counts.
// When `opInType` is non-null it also receives the element type the compute
// kernel actually consumed, as ORT names it in the profile ("float",
// "float16", "bfloat16", ...), or empty when no such kernel ran.  `ofOp`
// picks which kernel to read it from; null means the MatMul family.
// SessionEndProfiling is one-shot, so this is the only chance to read it.
//
// It is the one signal that catches a provider quietly widening the
// arithmetic: ORT inserts a "precision-free" Cast in front of an fp16 kernel
// when the one it picks wants fp32, and the row then measures fp32 under the
// fp16 label -- the CPU EP's fp16 convolution rows land on its fp32 rows to
// three figures for exactly this reason.  A cast *count* cannot see it, since
// the widened graph can carry fewer Cast nodes than the narrow one.
std::vector<std::string> onnxCollectExecutedOps(const OrtRuntime &rt,
                                                OrtSession *session,
                                                std::string *opInType = nullptr,
                                                const char *ofOp = nullptr);

// The element type ORT names in a profile for `dtype` ("float", "float16",
// "bfloat16"), or "" for a type with no plain kernel to read.
const char *onnxProfileTypeName(int dtype);

// How many times `name` appears among `ops`.
size_t onnxCountOp(const std::vector<std::string> &ops, const char *name);

// `ops` distinct, in first-seen order, comma-joined -- for skip reasons and
// the verbose log.
std::string onnxJoinOps(const std::vector<std::string> &ops);

// Do the kernels say the provider did not take the quantized pattern?  A
// first filter, never the proof: it turns away a graph whose own profile
// shows a float multiply, and picks the scheme and shapes worth asking.  What
// was multiplied only the answer says (OnnxPeak::proof, proof.cpp).
//
// Evidence comes in two shapes.  A provider that executes ONNX operators one
// at a time names each kernel, and a fused quantized matmul shows up as
// something like QLinearMatMul.  A provider that compiles whole subgraphs --
// TensorRT, Core ML, QNN -- reports one opaque kernel of its own instead,
// whose name says nothing at all: TensorRT builds a perfectly good int8
// engine and calls it `TRTKernel_graph_xpupeak_7216741020808563463_0`.
//
// So the test looks for the *failure* rather than the success: a bare
// floating-point MatMul (or Conv, for the row spelled as convolutions)
// sitting beside the dequantize nodes, which is exactly what a provider that
// declined to fuse leaves behind.  Anything else passes, and it cannot have
// quietly run on the CPU instead, because the fallback guard would have
// failed the session.
bool onnxOpsRanQuantizedMatMul(const std::vector<std::string> &ops);

// The recognisable quantized kernel among `ops`, or an empty string when the
// provider fused everything into a kernel of its own naming.
std::string onnxQuantizedKernelName(const std::vector<std::string> &ops);

// How many of `ops` are recognisable quantized kernels: one per launch, so a
// graph of seven quantized matmuls that all fused counts seven.
size_t onnxCountQuantizedKernels(const std::vector<std::string> &ops);
// Empty when this runtime can be asked to run `dtype` at all; otherwise the
// reason it cannot, phrased for a skip row.
//
// Two constraints, and the binding one is named.  A datatype cannot be spelled
// below the opset that introduced it, and a model declaring a newer opset fails
// to *load*, with a message about IR versions that says nothing about the
// datatype.  And a quantized type QLinearMatMul cannot carry additionally needs
// a runtime that honours `disable_specified_optimizers`, since the QDQ selector
// would otherwise rewrite the graph into one that fails its own type check --
// ONNX Runtime before 1.18 accepts that request and ignores it, the same defect
// the constant-folding guard in gemm.cpp reports.
std::string onnxDtypeUnsupportedReason(const OrtRuntime &rt, int dtype);

// Empty when `ep` can be handed a `dtype` graph -- quantized in and out with
// a per-tensor scale when `qdq`, weight-only with one scale per `blockSize`
// rows when that is positive -- otherwise the reason it must not be, phrased
// for a skip row.
//
// Every other refusal in this backend is learned by asking: the provider
// builds the graph or says why not, and the row reports its words.  This is
// for the graphs a provider does not decline but takes the process down with,
// where asking is the fault -- the answer arrives as an access violation, and
// every row after it, on every provider, is never run.  Checked before the
// gemm probe builds a variant, which is what every test consults, and again
// by the accuracy row, which builds the same graph in its own shape.
//
// A fault only one test provokes belongs to that test instead (block.cpp's
// `variantFence`), so the rows it does not touch stay measured.  Every fence
// in the tree is listed in NOTES.md at the repository root, with what
// lifting it takes.
std::string onnxProviderFenceReason(const onnx_ep_info_t &ep, int dtype,
                                    bool qdq, int64_t blockSize);

// What one session over a graph of resident constants takes of the host's
// memory at its peak, for a test's memory gate: three copies of the
// constants -- the model's bytes, ONNX Runtime's parsed copy and its
// initializers, and the provider's own (MLAS's prepacked weights; an NPU's,
// which on a phone is the same memory) -- and every intermediate tensor, which
// the runtimes keep rather than reusing two (src/litert/litert_bench.h).  A
// provider with memory of its own (onnxProviderHasOwnMemory) keeps the
// tensors there.  The writer builds the model in place, so its own copies
// stop at the caller's operands and the model (onnx_model.cpp, build()).
uint64_t onnxHeldBytes(const onnx_ep_info_t &ep, uint64_t constants, uint64_t activations);

// The device-side half of a test's memory gate: empty when a session
// holding `constants` and `activations` fits `ep`'s own memory, or the
// reason it does not.  onnxHeldBytes bounds what the host holds; a provider
// with memory of its own (onnxProviderHasOwnMemory) also holds one copy of
// the constants and every intermediate tensor on the device, which can be
// far smaller than the host.  The bound is half the device's memory as the
// runtime reports it (onnx_ep_info_t::deviceMemoryBytes), the rest left to
// the provider's own workspace -- cuBLAS's, a TensorRT build's -- and to
// whatever else holds the GPU.  Empty, too, where the device's memory is
// not known: the host gate is then the only one, as before 1.32.
std::string onnxDeviceMemoryShortfall(const onnx_ep_info_t &ep, uint64_t constants,
                                      uint64_t activations);

// Whether `ep` computes in memory of its own -- a discrete GPU's -- rather
// than the host's: the providers that only run on one.  DirectML and WebGPU
// also drive integrated GPUs, so they are counted as the host's.
bool onnxProviderHasOwnMemory(const onnx_ep_info_t &ep);

// Whether `ep` takes only the graph as authored: its sessions run at
// ORT_DISABLE_ALL instead of ONNX Runtime's default ORT_ENABLE_ALL.  The
// Windows ML Compute Graph provider (WinMLCGEp.dll, Windows ML 2.9
// experimental) is configured so in Microsoft's own sample
// (microsoft/WindowsML Samples/Runtime/interop/onnx-runtime-winmlcgep), for
// sessions and compilation alike.  Its devices say so in their properties
// ("Graph optimization").
bool onnxProviderNeedsUnoptimizedGraph(const onnx_ep_info_t &ep);

// Whether `ep` compiles only a model loaded from a file, so its sessions are
// built from the model's bytes written to a temporary file instead of from
// memory.  The Compute Graph provider is one: "WinMLCGEP currently requires
// file-backed ONNX for JIT compilation" (the same sample's README).  Given a
// model from memory it declines every node in GetCapability without a word
// -- a single fp16 Mul included, unoptimized -- and the fallback guard
// refuses the session (Adreno X1-45, Arc A380, RTX 4060, RTX 4070; issue
// 238).  The file goes when the session is built.
bool onnxProviderNeedsModelFile(const onnx_ep_info_t &ep);

// While held (nesting-safe) and --verbose is on, every non-CPU session is
// built with its logger at VERBOSE, so ONNX Runtime lists which provider took
// each node -- before the fallback guard refuses a session, so a refusal's
// list names the nodes that were left to the CPU.  The viability probe holds
// it: its graphs are a handful of nodes, where a ladder's would bury the run
// log.
void onnxLogPlacements(bool on);
struct OnnxPlacementLogGuard
{
  OnnxPlacementLogGuard() { onnxLogPlacements(true); }
  ~OnnxPlacementLogGuard() { onnxLogPlacements(false); }
  OnnxPlacementLogGuard(const OnnxPlacementLogGuard &) = delete;
  OnnxPlacementLogGuard &operator=(const OnnxPlacementLogGuard &) = delete;
};

// Attach `ep` to throwaway session options: the provider-registration half
// of session creation, with no model and no session.  Empty when the
// provider accepts XpuPeak's options for this target (an OpenVINO target
// with no hardware behind it fails here, fast, with nothing compiled);
// otherwise the one-line refusal.  The viability probe tries this before
// building any graph.
std::string onnxProviderAttach(const OrtRuntime &rt, const onnx_ep_info_t &ep);

// Demote the ORT logger's relay to debug while held.  The viability probe
// expects refusals -- a missing NPU target reports them at ERROR severity,
// which with no LogSink installed (--list-devices, the GUI catalog) would
// otherwise reach the terminal past ScopedConsoleMute.  The probe keeps the
// reason from the returned status, so the relayed lines add nothing.
// Nesting-safe; the device-loss latch still runs first.
void onnxSuppressOrtRelay(bool on);
struct OnnxOrtRelayGuard
{
  OnnxOrtRelayGuard() { onnxSuppressOrtRelay(true); }
  ~OnnxOrtRelayGuard() { onnxSuppressOrtRelay(false); }
  OnnxOrtRelayGuard(const OnnxOrtRelayGuard &) = delete;
  OnnxOrtRelayGuard &operator=(const OnnxOrtRelayGuard &) = delete;
};

// `n` runs of a session, one after another, over tensors the caller bound: the
// mean in microseconds, or negative, with `error` saying why, once one fails.
double onnxTimeRuns(const OrtRuntime &rt, OrtSession *session, const char *const *inNames,
                    const OrtValue *const *ins, size_t nIns, const char *outName, OrtValue *out,
                    unsigned int n, std::string &error);
// The same for a graph of one input.
inline double onnxTimeRuns(const OrtRuntime &rt, OrtSession *session, const char *inName, const OrtValue *in,
                           const char *outName, OrtValue *out, unsigned int n, std::string &error)
{
  return onnxTimeRuns(rt, session, &inName, &in, 1, outName, out, n, error);
}

// One-line human-readable form of an OrtStatus (releases the status).
std::string onnxStatusText(const OrtRuntime &rt, OrtStatus *st);

// Has the runtime reported its accelerator device lost since the flag was
// last cleared?
//
// A GPU that is reset out from under the provider -- a Mali driver timing out
// a hung shader and answering vkWaitForFences with VK_ERROR_DEVICE_LOST, which
// is what a Pixel 7a does to the WebGPU EP on the first non-trivial graph --
// does not come back.  Every later session still builds, every later inference
// still fails, and the run spends its whole budget proving it: 52 of 83 rows
// and 53 of 58 seconds in the report that prompted this.  So the loss is
// latched the moment the runtime mentions it, whether that is in a status
// message handed back to us or a line it only logged, and runAll() abandons
// the provider rather than asking it 52 more questions.
//
// Set from the ORT logger (above any verbosity filter -- the WebGPU EP reports
// the loss at INFO, so a non-verbose run would otherwise never see it) and
// from onnxStatusText().  A device the provider opened once and can no longer
// open -- QNN's "Failed to create device" after an earlier session built --
// counts as lost too.  Once latched, onnxCreateSession() refuses every new
// session on the device at once.  Cleared per provider in runAll(), with the
// record of whether it has opened its device.
bool onnxDeviceLost();
void onnxClearDeviceLost();

// True when `reason` is a runtime or device failure rather than the provider
// saying it has no kernel for this format.
bool onnxReasonIsDeviceLoss(const std::string &reason);

// True when `reason` says the provider ran out of memory building or running
// a graph -- a statement about the size, not about any operator in it, so
// rebuilding the same size another way cannot help.  QNN's HTP answered a
// 16384-cube fp16 matmul with QNN_COMMON_ERROR_MEM_ALLOC after a six-minute
// compile, and rebuilding it with a different reduction cost six more.
bool onnxReasonIsOutOfMemory(const std::string &reason);

// The status a refusal deserves.  ONNX's ordinary refusals *are* capability
// facts -- a provider declining nodes under the CPU-fallback guard, a missing
// bf16 kernel, the empty status ORT returns for a float4 graph -- so
// Unsupported stays the default and only a device failure is promoted to
// Error.  Reporting a dead GPU as "unsupported" would be a claim about the
// format, and a reader has no way to tell it from a real one: this run said
// "unsupported" against fp32 matmul on a GPU that does fp32 matmul perfectly
// well when it is alive.
// `current` is never downgraded: a caller that has already concluded the
// ladder failed for a reason of its own keeps its Error.
ResultStatus onnxFailureStatus(const std::string &reason,
                               ResultStatus current = ResultStatus::Unsupported);

// Why a ladder's timing is not a measurement of its graph, or empty when it
// may be: xpupeak::nonFiniteReason (include/common/ml/answer_check.h) over the
// `count` values of `dtype` (fp32, fp16 or bf16; any other is not read) at
// `data` -- the reduced row the timed runs returned, read once they are
// over -- naming the provider.  `where` names the size, with its preposition
// ("at 1024-wide layers").  The rule rests on these graphs staying in range:
// the GEMM chains keep each layer's magnitude (makeSetup, gemm_setup.cpp),
// and the block's weights are halved so that its largest value sits 33x
// under fp16's (blockWeights, onnx_model.cpp).
std::string onnxNonFiniteReason(const void *data, int64_t count, int dtype,
                                const std::string &where);

#endif // XPUPEAK_ONNX_SESSION_H
