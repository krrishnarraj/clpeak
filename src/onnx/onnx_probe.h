#ifndef XPUPEAK_ONNX_PROBE_H
#define XPUPEAK_ONNX_PROBE_H

#ifdef ENABLE_ONNX

#include "onnx_model.h"

#include <common/peak.h>

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

struct OrtRuntime;
struct onnx_ep_info_t;

// What one tiny (32^3) build of a gemm variant found out about a provider,
// and the graph shape the ladder must therefore reproduce.
struct OnnxProbeResult
{
  bool ok = false;
  std::string reason; // when !ok
  double createUs = 0.0;
  // for quantized / weight-only
  std::string ranAs;
  int actDtype = 0;
  int wgtDtype = 0;
  const char *schemeName = "";
  bool castedActs = false;
  bool reduceInFloat = false;
  // Non-empty when no graph shape could keep the multiply at the row's own
  // width, and this is the width the provider used instead ("float").  That
  // is a fact about the provider, not about the shape -- ONNX Runtime's x86
  // CPU EP has no fp16 MatMul at all on some versions and casts in every
  // shape.  The graph still runs, so `ok` stands and the accuracy row reads
  // it; its rate is not the format's, and gemm skips it (onnxWidenedReason).
  std::string ranWider;
  // What one run of the 32^3 probe cost.  At that size the multiply is 65
  // kFLOP -- nothing -- so this is very nearly the provider's per-submission
  // overhead, measured on the row's own graph.  The ladder subtracts it
  // before asking whether a rung's time grew with the work: on a provider
  // that charges 114 us to accept anything, raw times are mostly that charge
  // and every ratio drawn from them is a ratio of dispatch.
  double probeUs = 0.0;
  // Graph shapes the ladder may use, in preference order, each proven at
  // 32^3 to build, fuse where the row needs it, and run the multiply at the
  // row's own width (see OnnxLiveShape).  The first is the fastest safe
  // choice -- result-scaled where it is viable, since a live operand costs a
  // pass and, on the ANE, compiles to a ~20% slower program -- and the rest
  // are fallbacks the ladder drops to only when the one before it is caught
  // folding.  Result-scaled is the only foldable shape; the live ones cannot
  // be evaluated at build time, so a provider whose compiler folds ends up on
  // one of them, and a provider that does not keeps the fast result-scaled.
  std::vector<OnnxLiveShape> shapes;
};

using OnnxProbeCache = std::unordered_map<std::string, OnnxProbeResult>;

// The guard one variant's probe builds are taken under (Peak::riskyStep),
// given the variant's label: a provider can end the process compiling a
// 32^3 graph instead of declining it -- Windows ML's Compute Graph provider
// on fp8_e4m3 on an NVIDIA GPU and an Adreno X1-45, where on a UHD 630 it
// declines the same graph -- and a worker started after one did passes over
// that variant, its rows refused.
using OnnxProbeStep = std::function<Peak::RiskyStep(const char *label)>;

// Probe every gemm variant once at 32^3 (tiny) and cache result.
// The cache is keyed by variant label (e.g. "fp16", "int8_qdq").
// Returned reference is cached per runtime and provider -- its name, its
// target (OpenVINO's device_type, a plugin's device label) and, for a
// plugin, the library it was registered from, since a plugin can serve the
// device a built-in provider of the same name does -- for the lifetime of
// the process; subsequent calls for the same provider return the same map
// without rebuilding.  `step` guards each variant's builds; only the call
// that builds the cache -- runAll()'s, as each device opens -- passes one.
const OnnxProbeCache &onnxProbeGemmCache(const OrtRuntime &rt,
                                         const onnx_ep_info_t &ep,
                                         const OnnxProbeStep &step);
const OnnxProbeCache &onnxProbeGemmCache(const OrtRuntime &rt,
                                         const onnx_ep_info_t &ep);

// Build fresh cache (no memoization) - used by the global probe once
// per EP before all tests.  Exposed for testing.
OnnxProbeCache onnxProbeGemmVariants(const OrtRuntime &rt,
                                     const onnx_ep_info_t &ep,
                                     const OnnxProbeStep &step = {});

// Can this EP run anything at all?  Tries, cheapest first: provider attach
// with no model, one trivial-Mul session (the dispatch-latency graph), then
// one tiny session each for fp32, fp16 and int8 QDQ (both spellings),
// stopping at the first success.  GetAvailableProviders reports what the
// build contains, not what is in the box -- an OpenVINO NPU target with no
// NPU, or NNAPI on a phone whose accelerator declines every graph -- so
// listing and runAll() filter through this first instead of printing a
// device that only ever reports Unsupported.  Creation only, no runs;
// memoized per runtime and provider.  `reason` carries the refusal when it
// answers false.
bool onnxEpViable(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                  std::string &reason);

// The floating-point width this provider streams a resident tensor through
// fastest: ONNX_DT_FLOAT16 or ONNX_DT_FLOAT.  One [1, K] x [K, N] matrix-
// vector product over 64 MB of weights (eight on a device too small to hold
// that), timed in each, and the faster kept (fp16 on a tie).  The bandwidth-
// shaped tests take their element type from this rather than assuming fp16:
// a provider without a native fp16 kernel for the operation -- ONNX Runtime's
// CPU EP converts every fp16 tensor on the way in -- would otherwise report
// its conversion rate under a bandwidth heading (2 GB/s on a Threadripper
// whose fp32 rows stream 38).  fp32 is not a candidate on a provider that
// narrows it (onnxFp32Narrowed): there it wins every time by moving half the
// bytes it is credited with.  Memoized per runtime and provider.
int onnxStreamDtype(const OrtRuntime &rt, const onnx_ep_info_t &ep);

// The bandwidth that probe measured in the width it chose, in bytes/second,
// or 0 when neither width could be timed.  It is a read of 64 MB of resident
// weights through the operation every provider tunes hardest, *net
// of the cost of submitting it* -- the same floor subtraction onnx-tensor-bw
// makes, and for the same reason: DirectML charges 156 us per submission, so
// the raw figure came out at 48 GB/s where that provider streams 717.
//
// Nothing that also has to write a tensor can honestly exceed it, which makes
// it the ceiling a differential measurement is checked against.  The
// activation rows subtract a reference graph from a measurement, and where
// the operation costs little the remainder is mostly the noise of two large
// numbers.
double onnxStreamBps(const OrtRuntime &rt, const onnx_ep_info_t &ep);

// Does this provider hold fp32 tensors at half width?  The rule is the ML
// backends' (xpupeak::fp32HeldNarrow, answer_check.h); the streaming probe
// gives it its inputs: the fp32 matrix-vector product's error against a
// host reference, fp32's bytes per second over fp16's, and the two timed at
// the fp32 product's shape.  False when either width could not be timed.
bool onnxFp32Narrowed(const OrtRuntime &rt, const onnx_ep_info_t &ep);

// Did this provider refuse a row reduction at some size and take the rank-4
// view of it (OnnxReduceView)?  Learned by whichever test meets the refusal
// first and kept for the provider, so the others build the view that works
// instead of paying a refused compile to learn it again.  Memoized like the
// probes: per runtime and provider, for the life of the process.
void onnxNoteRank4Reduce(const OrtRuntime &rt, const onnx_ep_info_t &ep);
bool onnxPrefersRank4Reduce(const OrtRuntime &rt, const onnx_ep_info_t &ep);

// The view onnx-gemm reduces a product of `dtype` in on this provider: Rank4
// where it refused the 2-D form (above), TwoStep where a race timed that
// faster than the column maxima, Rows otherwise.  The race is the activation
// test's reference graph -- one [2048, 2048] constant scaled by a runtime
// scalar and reduced, nothing else -- built once in each view, so it costs
// two small sessions per provider and product dtype whatever the ladder then
// builds, and the difference between the two is the reduction's.  Memoized
// like the probes; a race graph that cannot be built or run leaves Rows.
OnnxReduceView onnxGemmReduceView(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                  int dtype);

// onnx-gemm and onnx-numeric-error are a rate/accuracy pair over their
// overlapping labels (the plain-float dtypes plus int8_qdq; the weight-only
// and nvfp4 rows have no accuracy counterpart by design).  When gemm's ladder
// proves the provider folded the resident operands at compile time, its rate
// is suppressed as an error -- and the accuracy row for the same label is
// suppressed with it, even though its non-resident graph did run.  That graph
// cannot fold (its activations are a runtime input), so without this its
// number would stand alone beside a rate that was refused as meaningless.
// runGemm records each folded label here; runNumericError consults it.
// Keyed by provider like the probe cache above, though not by runtime: it
// only lives for a run.  Cleared per EP in runAll (and again at runGemm entry
// for direct callers) so a stale run cannot suppress a later one.
void onnxNoteGemmFolded(const onnx_ep_info_t &ep, const std::string &label);
bool onnxGemmFolded(const onnx_ep_info_t &ep, const std::string &label);
void onnxClearGemmFolded(const onnx_ep_info_t &ep);

#endif // ENABLE_ONNX
#endif // XPUPEAK_ONNX_PROBE_H
