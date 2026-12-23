#ifdef ENABLE_ONNX

#include "onnx_probe.h"
#include "gemm_setup.h"
#include "onnx_model.h"
#include "onnx_plugin.h"
#include "onnx_session.h"

#include "onnx_peak.h"
#include <common/ml/answer_check.h>
#include <common/common.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace onnxgemm;

namespace
{

// Which provider a memo here answers for.  Its name is not enough, twice
// over.  OpenVINO serves its NPU, GPU and CPU targets under one name, and
// they compile and fuse independently.  And a plugin (--onnx-ep) serves its
// devices under the name of the provider it is a build of, which can be one
// the runtime has built in, on the same device: on an Arc A380 the built-in
// OpenVINO GPU reused every probe the OpenVINO plugin's GPU, listed first,
// had made.  So the target is part of it, and for a plugin so is the library
// -- its registration name and the file registered under it, which is what
// onnx_plugin.cpp counts as one library.  A built-in provider is its name and
// target alone.
std::string epIdentity(const onnx_ep_info_t &ep)
{
  std::string id = ep.providerKey + '\x1f' + ep.epDevice;
  if (!ep.library.empty())
    id += '\x1f' + ep.library + '\x1f' + onnxEpLibraryPath(ep.library);
  return id;
}

// The probe memos' key: the provider and the runtime, since what a provider
// fuses or which widths it casts is that runtime's answer, not the provider
// name's.  Handles are never unmapped, so the base pointer is a stable
// identity.
std::string probeKey(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  return std::to_string((uintptr_t)(const void *)rt.base) + '\x1f' +
         epIdentity(ep);
}

double elapsedUs(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

// One profiled 32^3 build: session, one run, the kernels that executed.
struct Build
{
  bool built = false;
  std::string error;
  double createUs = 0.0;
  std::vector<std::string> ops; // empty on a built session whose profile
                                // could not be read, or an opaque one
  std::string matmulInType;     // element type the MatMul kernel consumed
  size_t casts = 0;
  double runUs = 0.0;           // one run at 32^3: essentially dispatch
};

Build probeBuild(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                 const Variant &v, int actDtype, bool reduceInFloat,
                 int wgtDtype, OnnxLiveShape shape, const std::string &what)
{
  Build b;
  // Unverified placement (onnx_session.h): a 32-cube runs on Core ML's CPU
  // whatever unit was asked for, and this probe asks what builds and fuses,
  // not where the ladder's sizes will run.  Each is a first build, held to
  // the tiny cap below once it is made.
  GemmSetup s;
  xpupeak::MlBuild guard({"onnx-probe", v.label, what}, xpupeak::MlBuildPlan::first(kOnnxTinyMaxCreateUs));
  guard.run([&] {
    s = makeSetup(rt, ep, v, kProbeDim, /*profile=*/true, actDtype, reduceInFloat, wgtDtype, shape,
                  /*verifyPlacement=*/false);
    return s.session != nullptr;
  });
  b.createUs = guard.us();
  if (!s.session)
  {
    b.error = s.error;
    return b;
  }
  b.built = true;
  // What the provider charges to accept a submission of this graph: at 32^3
  // the arithmetic is 65 kFLOP, so the time is all overhead.  The ladder
  // subtracts this, so over-measuring it is not harmless -- a first rung
  // then looks like it computed nothing and the row is called folded.
  //
  // Two warmups and the best of two batches, because a single run after a
  // single warmup catches whatever the provider defers to first use.  On
  // CUDA that read 199 us against a 17 us dispatch, which condemned four
  // rows that were working perfectly.
  timeRuns(rt, s, 2);
  const double a = timeRuns(rt, s, 5);
  const double b2 = timeRuns(rt, s, 5);
  const double runUs = (a > 0.0 && b2 > 0.0) ? std::min(a, b2)
                                             : std::max(a, b2);
  b.runUs = (runUs > 0.0) ? runUs : 0.0;
  if (runUs < 0.0)
  {
    // Built but will not run: as good as refused, and the run's own message
    // is the one worth keeping.
    b.built = false;
    b.error = s.error;
    destroySetup(rt, s);
    return b;
  }
  b.ops = onnxCollectExecutedOps(rt, s.session, &b.matmulInType);
  b.casts = onnxCountOp(b.ops, "Cast");
  destroySetup(rt, s);
  return b;
}

// One variant's probe.  Per scheme, it tries each candidate shape in preference
// order (result-scaled first) and keeps every one that builds, fuses where
// the row needs it, and runs the multiply at the row's own width.  The
// ladder walks the kept list, using the first and dropping to the next only
// when it catches that one folding -- so a non-folding provider measures the
// fast result-scaled shape and a folder falls through to a live one.
//
// The width check is a *preference*, not a veto.  It exists to stop a live
// operand being chosen after ORT quietly widened the multiply behind it --
// Apple's CPU EP keeps fp16 in the result-scaled shape and promotes it in
// the operand-scaled one, and picking the wrong one there reports the fp32
// rate under the fp16 label.  But where *no* shape keeps the width the
// cause is the provider rather than the shape: ONNX Runtime 1.17's x86 CPU
// EP has no fp16 MatMul at all and casts in every shape.  gemm has no fp16
// rate there (onnxWidenedReason), but refusing here would say the graph does
// not run, which the accuracy row, the convolutions and the transformer
// block ask this cache too.  So widening shapes are kept as a second choice,
// and the width they ran at with them.
//
// The plain-float rows have a bare MatMul to read the type from; the
// quantized ones dequantize to float by design and the weight-only ones
// fuse to MatMulNBits, so neither is checked.
struct VariantProbe
{
  const OrtRuntime &rt;
  const onnx_ep_info_t &ep;
  const Variant &v;
  const bool needsFusion = v.qdq || v.blockSize > 0 || v.nvfp4;
  const char *const want = onnxProfileTypeName(v.dtype);   // what its multiply should consume

  OnnxProbeResult r;
  std::string firstErr;   // the first refusal
  std::string tried;      // executed ops of the last unfused build, for the skip
  // Shapes that built and ran, but at a wider datatype than the row names.
  struct Widened
  {
    OnnxLiveShape shape;
    bool reduceInFloat;
    double createUs;
    double runUs;
    std::string ranAs;
  };
  std::vector<Widened> wide;

  OnnxProbeResult run(const OnnxProbeStep &step);

  // Its steps.
  std::string notBuilt() const;
  void tryScheme(const QuantScheme &qs);
  Build buildShape(const QuantScheme &qs, OnnxLiveShape shape, bool &reduceInFloat) const;
  void keep(const QuantScheme &qs, OnnxLiveShape shape, bool reduceInFloat, const Build &b);
  void settle();
};

OnnxProbeResult VariantProbe::run(const OnnxProbeStep &step)
{
  r.actDtype = ONNX_DT_UINT8;
  r.wgtDtype = ONNX_DT_INT8;
  r.reason = notBuilt();
  if (!r.reason.empty())
    return r;

  // Every build below is one step that may end the process; where a worker
  // before this one ended there, none is made, and the variant reads as
  // a fenced one reads (notBuilt).  The guard lives until the variant is
  // decided.
  std::optional<Peak::RiskyStep> guard;
  if (step)
  {
    guard.emplace(step(v.label));
    if (!*guard)
    {
      r.reason = "not run: the provider ended the process while compiling this data "
                 "type's " + std::to_string(kProbeDim) + "^3 probe (" + guard->ended() +
                 ") instead of declining it, so XpuPeak sends it no graph of this type "
                 "for the rest of the run";
      XPUPEAK_VLOG("onnx-probe[%s/%s]: not built: %s\n", ep.providerKey.c_str(),
                   v.label, r.reason.c_str());
      return r;
    }
  }

  QuantScheme schemes[2];
  const size_t nSchemes = schemesFor(v, schemes);
  for (size_t si = 0; si < nSchemes && !r.ok && !xpupeak::cancelRequested(); si++)
    tryScheme(schemes[si]);
  settle();
  return r;
}

// Why no graph of the variant is built on this provider, or empty.
std::string VariantProbe::notBuilt() const
{
  if (std::string why = onnxDtypeUnsupportedReason(rt, v.dtype); !why.empty())
    return why;
  // A blocked weight is spelled with DequantizeLinear's block_size, opset
  // 21, whatever its own type needs: int8 is opset 17 on its own and the
  // check above would pass it on a runtime that cannot load the graph.
  if (v.blockSize > 0)
  {
    const uint32_t needApi = onnxMinOrtApiForOpset(21);
    if (needApi && rt.apiVersion < needApi)
      return "needs opset 21 for the blocked weight scales, which arrived in "
             "ONNX Runtime 1." + std::to_string(needApi) + "; this runtime is " +
             rt.versionString;
  }
  // A graph this provider crashes on rather than declines is not built,
  // here or anywhere downstream of the probes' cache.
  const std::string why = onnxProviderFenceReason(ep, v.dtype, v.qdq, v.blockSize);
  if (!why.empty())
    XPUPEAK_VLOG("onnx-probe[%s/%s]: not built: %s\n", ep.providerKey.c_str(),
                 v.label, why.c_str());
  return why;
}

// Builds every candidate shape in one scheme and sorts them: refused, unfused,
// widened or kept.
void VariantProbe::tryScheme(const QuantScheme &qs)
{
  bool reduceInFloat = false;
  for (OnnxLiveShape shape : liveShapesFor(v))
  {
    if (xpupeak::cancelRequested())
      break;
    const Build b = buildShape(qs, shape, reduceInFloat);
    if (!b.built)
    {
      if (firstErr.empty())
        firstErr = b.error;
      continue;
    }
    if (needsFusion && !onnxOpsRanQuantizedMatMul(b.ops))
    {
      if (!b.ops.empty())
        tried = onnxJoinOps(b.ops);
      continue;
    }
    const bool widened = !needsFusion && want[0] &&
                         !b.matmulInType.empty() && b.matmulInType != want;
    if (widened)
    {
      XPUPEAK_VLOG("onnx-probe[%s/%s]: %s ran the multiply in %s, not %s\n",
                   ep.providerKey.c_str(), v.label, onnxLiveShapeName(shape),
                   b.matmulInType.c_str(), want);
      wide.push_back({shape, reduceInFloat, b.createUs, b.runUs,
                      b.matmulInType});
      continue;
    }
    keep(qs, shape, reduceInFloat, b);
  }
}

// Plain rows retry with the product cast to fp32 when the native
// reduction is refused (the ladder's own retry order); the quantized
// rows already reduce a dequantized fp32 result.  A cast decided for
// one shape carries to the rest (`reduceInFloat`).
Build VariantProbe::buildShape(const QuantScheme &qs, OnnxLiveShape shape, bool &reduceInFloat) const
{
  Build b;
  for (int rif = 0; rif < 2 && !b.built; rif++)
  {
    if (rif == 1 && needsFusion)
      break;
    const std::string what = std::string(qs.name) + " " + onnxLiveShapeName(shape) +
                             ((reduceInFloat || rif == 1) ? " fp32-reduce " : " ") +
                             std::to_string(kProbeDim) + "^3";
    b = probeBuild(rt, ep, v, qs.actDtype, reduceInFloat || rif == 1,
                   qs.wDtype, shape, what);
    if (b.built && rif == 1)
      reduceInFloat = true;
    XPUPEAK_VLOG("onnx-probe[%s/%s]: %s (%s)\n", ep.providerKey.c_str(), v.label,
                 what.c_str(), b.built ? onnxJoinOps(b.ops).c_str() : b.error.c_str());
  }
  return b;
}

// A shape viable at the right width.  The first such shape settles the scheme
// and the reported provenance; later ones only extend the fallback list.
void VariantProbe::keep(const QuantScheme &qs, OnnxLiveShape shape, bool reduceInFloat, const Build &b)
{
  if (!r.ok)
  {
    r.ok = true;
    r.reduceInFloat = reduceInFloat;
    r.createUs = b.createUs;
    r.probeUs = b.runUs;
    r.actDtype = qs.actDtype;
    r.wgtDtype = qs.wDtype;
    if (needsFusion)
    {
      r.schemeName = qs.name;
      r.castedActs = b.casts > 0;
      r.ranAs = onnxQuantizedKernelName(b.ops);
      if (r.ranAs.empty())
        r.ranAs = "a kernel it compiled itself";
    }
  }
  r.shapes.push_back(shape);
}

// The verdict once every build is in: the widened shapes where no other was
// kept, the tiny build's own cap, and the reason where nothing is usable.
void VariantProbe::settle()
{
  // Nothing kept the width, but something ran: this provider has no kernel
  // for the row's datatype and computed it wider.  Keep the graph and say so.
  if (!r.ok && !wide.empty())
  {
    const Widened &w = wide.front();
    r.ok = true;
    r.reduceInFloat = w.reduceInFloat;
    r.createUs = w.createUs;
    r.probeUs = w.runUs;
    r.ranWider = w.ranAs;
    for (const Widened &x : wide)
      r.shapes.push_back(x.shape);
    XPUPEAK_VLOG("onnx-probe[%s/%s]: no shape keeps %s; the provider computes "
                 "it in %s\n",
                 ep.providerKey.c_str(), v.label, want, w.ranAs.c_str());
  }

  if (r.ok)
    XPUPEAK_VLOG("onnx-probe[%s/%s]: shapes %zu (first %s)%s\n",
                 ep.providerKey.c_str(), v.label, r.shapes.size(),
                 onnxLiveShapeName(r.shapes.front()),
                 r.reduceInFloat ? ", product cast to fp32" : "");

  if (r.ok && r.createUs > kOnnxTinyMaxCreateUs)
  {
    XPUPEAK_VLOG("onnx-probe[%s/%s]: tiny %.1f s > %.1f s, skipping\n",
                 ep.providerKey.c_str(), v.label, r.createUs / 1.0e6,
                 kOnnxTinyMaxCreateUs / 1.0e6);
    r.ok = false;
    r.reason = "session creation at " + std::to_string(kProbeDim) +
               "^3 took " + std::to_string((long long)(r.createUs / 1.0e6)) +
               " s, exceeds tiny budget";
  }
  if (r.ok || !r.reason.empty())
    return;
  if (!tried.empty())
    r.reason = "provider did not fuse a quantized matmul (ran: " + tried + ")";
  else if (!firstErr.empty())
    r.reason = firstErr;
  else
    // Say what was actually being looked for.  "No fused quantized
    // matmul" on a plain fp16 row named the wrong question entirely.
    r.reason = needsFusion ? "no fused quantized matmul"
                           : "this provider built no usable graph for " +
                                 std::string(v.label);
}

} // namespace

OnnxProbeCache onnxProbeGemmVariants(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                     const OnnxProbeStep &step)
{
  OnnxProbeCache out;
  for (size_t i = 0; i < kFpVariantCount; i++)
    out[kFpVariants[i].label] = VariantProbe{rt, ep, kFpVariants[i]}.run(step);
  for (size_t i = 0; i < kIntVariantCount; i++)
    out[kIntVariants[i].label] = VariantProbe{rt, ep, kIntVariants[i]}.run(step);
  return out;
}

const OnnxProbeCache &onnxProbeGemmCache(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                         const OnnxProbeStep &step)
{
  static std::unordered_map<std::string, OnnxProbeCache> memo;
  static std::mutex mtx;
  const std::string memoKey = probeKey(rt, ep);
  std::lock_guard<std::mutex> lk(mtx);
  auto it = memo.find(memoKey);
  if (it != memo.end())
    return it->second;
  auto cache = onnxProbeGemmVariants(rt, ep, step);
  auto res = memo.emplace(memoKey, std::move(cache));
  return res.first->second;
}

const OnnxProbeCache &onnxProbeGemmCache(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  static const OnnxProbeStep unguarded;
  return onnxProbeGemmCache(rt, ep, unguarded);
}

// ---------------------------------------------------------------------------
// Streaming width
// ---------------------------------------------------------------------------

namespace
{

// All three answers come from one sweep, so they are memoized together.
struct StreamProbe
{
  int dtype = ONNX_DT_FLOAT16;
  double bps = 0.0;
  bool fp32Narrowed = false;
};

const char *streamTypeName(int dtype) { return dtype == ONNX_DT_FLOAT ? "fp32" : "fp16"; }

// One [1,k]x[k,n] product of `dtype`, built, its input and output bound.
struct Gemv
{
  const OrtRuntime &rt;
  const onnx_ep_info_t &ep;
  OrtSession *session = nullptr;
  OrtValue *xv = nullptr, *yv = nullptr;
  std::vector<uint8_t> x, y;
  // Every input element is 0.5, so an fp32 product's exact answer is half of
  // each column's sum -- of the fp32 values the model actually holds -- and
  // this keeps it when the product is to be scored.
  std::vector<double> ref;

  Gemv(const OrtRuntime &onRt, const onnx_ep_info_t &onEp) : rt(onRt), ep(onEp) {}
  Gemv(const Gemv &) = delete;
  Gemv &operator=(const Gemv &) = delete;
  ~Gemv() { release(); }

  bool build(int dtype, int64_t k, int64_t n, bool score = false);
  double run(unsigned int reps);
  double time();
  double relErr() const;
  void release();
};

void Gemv::release()
{
  if (xv)
    rt.api->ReleaseValue(xv);
  if (yv)
    rt.api->ReleaseValue(yv);
  if (session)
    rt.api->ReleaseSession(session);
  xv = yv = nullptr;
  session = nullptr;
  x = {};
  y = {};
  ref = {};
}

// False when it could not be built.
bool Gemv::build(int dtype, int64_t k, int64_t n, bool score)
{
  const size_t es = dtypeSize(dtype);
  std::string w;
  fillTensor(w, dtype, k * n, 0x243f6a88u);
  if (score && dtype == ONNX_DT_FLOAT)
  {
    ref.assign((size_t)n, 0.0);
    const float *wf = reinterpret_cast<const float *>(w.data());
    for (int64_t i = 0; i < k; i++)
      for (int64_t j = 0; j < n; j++)
        ref[(size_t)j] += 0.5 * (double)wf[(size_t)(i * n + j)];
  }
  std::string model = onnxMatMulModel(1, k, n, dtype, w);
  std::string().swap(w);
  OnnxSessionResult ses;
  xpupeak::MlBuild guard({"onnx-stream", streamTypeName(dtype),
                          std::to_string(k) + " x " + std::to_string(n)},
                         xpupeak::MlBuildPlan::first(0.0));
  guard.run([&] {
    ses = onnxCreateSession(rt, ep, model);
    return ses.session != nullptr;
  });
  std::string().swap(model);
  if (!ses.session)
  {
    XPUPEAK_VLOG("onnx-stream[%s]: %s refused (%s)\n", ep.providerKey.c_str(),
                 streamTypeName(dtype), ses.error.c_str());
    release();
    return false;
  }
  session = ses.session;

  x.assign((size_t)k * es, 0);
  y.assign((size_t)n * es, 0);
  {
    std::string one = onnxFloatScalar(0.5f, dtype);
    for (int64_t i = 0; i < k; i++)
      std::memcpy(&x[(size_t)i * es], one.data(), es);
  }
  OrtMemoryInfo *mi = nullptr;
  OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                              OrtMemTypeDefault, &mi);
  const int64_t xs[2] = {1, k}, ys[2] = {1, n};
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, x.data(), x.size(), xs, 2, (ONNXTensorElementDataType)dtype, &xv);
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, y.data(), y.size(), ys, 2, (ONNXTensorElementDataType)dtype, &yv);
  if (mi)
    rt.api->ReleaseMemoryInfo(mi);
  if (st)
  {
    rt.api->ReleaseStatus(st);
    release();
    return false;
  }
  return true;
}

// `reps` runs: the mean per run in microseconds, or -1 when a run failed.
double Gemv::run(unsigned int reps)
{
  static const char *ins[] = {"A"};
  static const char *outs[] = {"C"};
  auto t0 = std::chrono::steady_clock::now();
  for (unsigned int i = 0; i < reps; i++)
  {
    OrtStatus *rs = rt.api->Run(session, nullptr, ins,
                                (const OrtValue *const *)&xv, 1, outs, 1, &yv);
    if (rs)
    {
      rt.api->ReleaseStatus(rs);
      return -1.0;
    }
  }
  return elapsedUs(t0) / reps;
}

// Warm, then a short batch: this decides a width, not a rate.
double Gemv::time()
{
  if (run(3) <= 0.0)
    return -1.0;
  const double probe = run(1);
  if (probe <= 0.0)
    return -1.0;
  const unsigned int reps = pickIters(probe, 200000u, 0, 50u);
  return (reps > 1) ? run(reps) : probe;
}

// The relative RMS error of the row a scored product last returned, or -1.
double Gemv::relErr() const
{
  if (ref.empty())
    return -1.0;
  const float *yf = reinterpret_cast<const float *>(y.data());
  double num = 0.0, den = 0.0;
  for (size_t j = 0; j < ref.size(); j++)
  {
    const double d = (double)yf[j] - ref[j];
    num += d * d;
    den += ref[j] * ref[j];
  }
  return (den > 0.0) ? std::sqrt(num / den) : -1.0;
}

// Both the choice and the rate are taken net of a dispatch floor, measured
// with a 256-square matrix whose 128 KB cannot matter.  Without it the
// figure is mostly the cost of asking: DirectML charges 156 us a submission
// and read 48 GB/s raw where it actually streams 717.
constexpr int64_t kStreamDepth = 2048;
constexpr int64_t kFloorDim = 256; // 128 KB either way: cannot matter
// Below this share the reading is dispatch, not bandwidth.  Reporting it
// would put a meaningless ceiling over the block's decode rows -- too low
// calls every one of them stored narrower, too high says nothing -- so the
// probe says it has no answer instead, and the rows go unread against it.
constexpr double kMinNetShare = 0.25;
// The same-shape pair runs in alternating batches and each keeps its best, so
// a clock that drifts while they run lands on both rather than on one.
constexpr int kSameShapeRounds = 3;

// The sweep: what each width streams, and whether fp32 is held at half width.
//
// Whether it is, is the rule the ML backends share (xpupeak::fp32HeldNarrow,
// answer_check.h); this probe measures its inputs.
// The rate ratio sets fp16's product beside an fp32 one of half its columns,
// so where fp32 is held at 16 bits it compares two shapes doing different
// amounts of work -- and on an OpenVINO GPU (Arc A380) the two did not scale
// together: fp32 read 1.28x fp16's rate while moving half its credited bytes,
// because per byte it actually moved the narrower product streamed 56 GB/s
// against fp16's 87, where products timed for a second each read 102 to 127
// on the same card.  So fp16 is also timed at the fp32 product's own shape,
// the same-shape time ratio, which does not rest on time scaling with work.
struct StreamSweep
{
  const OrtRuntime &rt;
  const onnx_ep_info_t &ep;

  // The working set has to be large enough that the transfer outweighs the
  // dispatch, and eight megabytes is not.  A fast card moves them in about
  // five microseconds against thirty of dispatch, so the remainder is the
  // difference of two nearly equal numbers: CUDA read 2511 GB/s from a 3 us
  // net, and TensorRT's two widths came out 561 and 965 on noise alone.
  // Sixty-four megabytes is four times the dispatch on the fastest provider
  // here and still one session per width, plus fp16 at fp32's shape where
  // fp32 comes back rounded (the same-shape time ratio) -- but the fp32 product is
  // held while that one builds, 96 MB of weights counted as every gate counts
  // them (onnxHeldBytes), so a small device falls back to eight and reports
  // whatever it can.
  const uint64_t bytes = (xpupeak::memoryBudget(1ull << 30) > onnxHeldBytes(ep, 96ull << 20, 0))
                             ? (64ull << 20)
                             : (8ull << 20);

  struct Reading
  {
    double bps = 0.0;       // 0 where it has none
    double floorUs = 0.0;   // what the reading is net of
  };
  Reading fp16, fp32;
  double fp32RelErr = -1.0;
  double sameShapeRatio = 0.0; // fp32's net time over fp16's at that shape
  // The fp32 product outlives its own reading: where it comes back rounded,
  // it is timed again against fp16 at its shape.
  Gemv g32{rt, ep};

  StreamProbe run();

  // Its steps.
  void read(int dtype, Reading &r);
  void raceSameShape();
  bool racePair(Gemv &p32, int64_t n, double &us32, double &us16);
  static bool alternate(Gemv &p32, Gemv &p16, double &us32, double &us16);
  StreamProbe verdict(xpupeak::Fp32Width width) const;
};

StreamProbe StreamSweep::run()
{
  if (!xpupeak::cancelRequested())
    read(ONNX_DT_FLOAT16, fp16);
  if (!xpupeak::cancelRequested())
    read(ONNX_DT_FLOAT, fp32);
  if (fp32RelErr >= 0.0)
    XPUPEAK_VLOG("onnx-stream[%s]: fp32 result within %.1f ppm of a double-"
                 "precision reference\n",
                 ep.providerKey.c_str(), fp32RelErr * 1.0e6);

  // fp32 came back rounded like a 16-bit type, which is storage held at half
  // width or arithmetic rounded the way TF32 rounds it.  fp16 at the fp32
  // product's shape tells the two apart (the same-shape time ratio), raced against
  // it after a fresh warm-up: the fp32 one sat idle while fp16 was built.
  xpupeak::Fp32Width width;
  width.fp32Ppm = (fp32RelErr >= 0.0) ? fp32RelErr * 1.0e6 : -1.0;
  if (xpupeak::fp32Rounded(width) && fp16.bps > 0.0 && fp32.bps > 0.0 &&
      !xpupeak::cancelRequested())
    raceSameShape();
  g32.release();
  return verdict(width);
}

// What one width streams, net of its floor.
void StreamSweep::read(int dtype, Reading &r)
{
  // The floor has to be small in *both* dimensions.  Shrinking only the
  // columns leaves a [1,2048]x[2048,256] matrix -- 2 MB of the 8 being
  // measured -- and subtracting a quarter of the transfer reported Core ML
  // at 150 GB/s where a real floor leaves 83.
  double floorUs = -1.0, us = -1.0;
  if (Gemv g(rt, ep); g.build(dtype, kFloorDim, kFloorDim))
    floorUs = g.time();
  const int64_t n = (int64_t)(bytes / (kStreamDepth * dtypeSize(dtype)));
  if (dtype != ONNX_DT_FLOAT)
  {
    if (Gemv g(rt, ep); g.build(dtype, kStreamDepth, n))
      us = g.time();
  }
  else if (g32.build(dtype, kStreamDepth, n, /*score=*/true))
  {
    us = g32.time();
    if (us > 0.0)
      fp32RelErr = g32.relErr();
  }
  if (us <= 0.0)
    return;
  r.floorUs = (floorUs > 0.0) ? floorUs : 0.0;
  const double netUs = us - r.floorUs;
  if (netUs < kMinNetShare * us)
  {
    XPUPEAK_VLOG("onnx-stream[%s]: %s %.0f us against a %.0f us floor -- "
                 "dispatch, not bandwidth; no reading\n",
                 ep.providerKey.c_str(), streamTypeName(dtype), us, floorUs);
    return;
  }
  r.bps = (double)bytes / (netUs * 1.0e-6);
  XPUPEAK_VLOG("onnx-stream[%s]: %s %.1f GB/s (%.0f us less a %.0f us floor)\n",
               ep.providerKey.c_str(), streamTypeName(dtype), r.bps / 1.0e9,
               us, floorUs);
}

// The same-shape time ratio, at the fp32 product's own shape or a wider one.
void StreamSweep::raceSameShape()
{
  const int64_t n = (int64_t)(bytes / (kStreamDepth * dtypeSize(ONNX_DT_FLOAT)));
  double us32 = -1.0, us16 = -1.0;
  const bool read = racePair(g32, n, us32, us16);
  g32.release();
  // Held at half width, the fp32 product moves half the bytes it streamed
  // for its own reading, and the pair can sink back into the floor its
  // readings cleared: on an Arc A380 OpenVINO's GPU charged 650-830 us a
  // submission, and fp16 at the 64 MB fp32 product's shape moved its 32 MB
  // in about 210 us beyond that -- a fifth of its time, no reading, on both
  // targets.  So a pair the floors swallow is raced once more at four
  // times the columns, where 128 MB of 16-bit traffic outweighs the floor,
  // if both products fit -- 256 and 128 MB of weights, counted as every
  // gate counts them.
  const int64_t n4 = 4 * n;
  const uint64_t pairBytes = (uint64_t)kStreamDepth * (uint64_t)n4 * 6ull;
  if (!read && us32 > 0.0 && us16 > 0.0 && !xpupeak::cancelRequested() &&
      xpupeak::memoryBudget(2ull << 30) > onnxHeldBytes(ep, pairBytes, 0))
    if (Gemv big(rt, ep); big.build(ONNX_DT_FLOAT, kStreamDepth, n4))
      racePair(big, n4, us32, us16);
}

// Times fp16 at `p32`'s n columns against `p32`.  True when both gave a
// reading the floors leave standing, and then `sameShapeRatio` holds it;
// `us32`/`us16` are the raw bests either way, -1 where a run failed.
bool StreamSweep::racePair(Gemv &p32, int64_t n, double &us32, double &us16)
{
  us32 = us16 = -1.0;
  if (Gemv g16(rt, ep); !g16.build(ONNX_DT_FLOAT16, kStreamDepth, n) || !alternate(p32, g16, us32, us16))
    return false;
  const double net32 = us32 - fp32.floorUs, net16 = us16 - fp16.floorUs;
  const unsigned long long mb =
      (unsigned long long)((uint64_t)kStreamDepth * (uint64_t)n * 4ull >> 20);
  if (net32 < kMinNetShare * us32 || net16 < kMinNetShare * us16)
  {
    XPUPEAK_VLOG("onnx-stream[%s]: at fp32's %llu MB shape, fp32 %.0f us and "
                 "fp16 %.0f us against %.0f / %.0f us floors -- dispatch, not "
                 "bandwidth; no reading\n",
                 ep.providerKey.c_str(), mb, us32, us16, fp32.floorUs,
                 fp16.floorUs);
    return false;
  }
  sameShapeRatio = net32 / net16;
  XPUPEAK_VLOG("onnx-stream[%s]: at fp32's %llu MB shape, fp32 %.0f us and "
               "fp16 %.0f us less %.0f / %.0f us floors: %.2fx the time for "
               "twice the bytes\n",
               ep.providerKey.c_str(), mb, us32, us16, fp32.floorUs,
               fp16.floorUs, sameShapeRatio);
  return true;
}

// The best of each of two products over alternating batches (kSameShapeRounds);
// false, and both -1, where a run failed.
bool StreamSweep::alternate(Gemv &p32, Gemv &p16, double &us32, double &us16)
{
  if (p16.run(3) <= 0.0 || p32.run(3) <= 0.0)
    return false;
  const double p32us = p32.run(1), p16us = p16.run(1);
  if (p32us <= 0.0 || p16us <= 0.0)
    return false;
  const unsigned int r32 = pickIters(p32us, 100000u, 0, 25u);
  const unsigned int r16 = pickIters(p16us, 100000u, 0, 25u);
  for (int i = 0; i < kSameShapeRounds; i++)
  {
    const double a = p32.run(r32), b = p16.run(r16);
    if (a <= 0.0 || b <= 0.0)
    {
      us32 = us16 = -1.0;
      return false;
    }
    us32 = (us32 > 0.0) ? std::min(us32, a) : a;
    us16 = (us16 > 0.0) ? std::min(us16, b) : b;
  }
  return true;
}

// The width that streams fastest and its rate.  `width` holds how far off
// fp32's answer was.
StreamProbe StreamSweep::verdict(xpupeak::Fp32Width width) const
{
  StreamProbe best;
  // fp32 came back rounded *and* moved half its credited bytes -- streaming
  // faster per credited byte, or taking fp16's own time at its shape: the
  // provider holds it at half width, and its reading counts bytes that never
  // moved (see onnxFp32Narrowed).
  if (fp16.bps > 0.0)
    width.rateRatio = fp32.bps / fp16.bps;
  width.sameShapeTimeRatio = sameShapeRatio;
  best.fp32Narrowed = fp16.bps > 0.0 && xpupeak::fp32HeldNarrow(width);
  if (best.fp32Narrowed)
  {
    char same[64] = "";
    if (sameShapeRatio > 0.0)
      std::snprintf(same, sizeof(same), ", %.2fx its time at the same shape",
                    sameShapeRatio);
    XPUPEAK_VLOG("onnx-stream[%s]: fp32 is held at half width here (%.0f ppm, "
                 "%.2fx fp16's rate per credited byte%s); streaming fp16\n",
                 ep.providerKey.c_str(), fp32RelErr * 1.0e6, fp32.bps / fp16.bps,
                 same);
  }
  else if (sameShapeRatio > xpupeak::kSameShapeTimeRatio)
    XPUPEAK_VLOG("onnx-stream[%s]: fp32 is rounded in the arithmetic, not the "
                 "storage: it moves its full width\n",
                 ep.providerKey.c_str());
  else if (sameShapeRatio > 0.0)
    XPUPEAK_VLOG("onnx-stream[%s]: fp16 is the slower of the two at fp32's "
                 "shape, which says nothing about how fp32 is held\n",
                 ep.providerKey.c_str());

  // fp16 on a tie, and fp32 only where it is what it says it is.
  if (fp16.bps > 0.0)
  {
    best.dtype = ONNX_DT_FLOAT16;
    best.bps = fp16.bps;
  }
  if (fp32.bps > best.bps && !best.fp32Narrowed)
  {
    best.dtype = ONNX_DT_FLOAT;
    best.bps = fp32.bps;
  }
  return best;
}

StreamProbe onnxStreamProbe(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  static std::unordered_map<std::string, StreamProbe> memo;
  static std::mutex mtx;
  const std::string memoKey = probeKey(rt, ep);
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto it = memo.find(memoKey);
    if (it != memo.end())
      return it->second;
  }
  const StreamProbe best = StreamSweep{rt, ep}.run();
  std::lock_guard<std::mutex> lk(mtx);
  memo.emplace(memoKey, best);
  return best;
}

} // namespace

int onnxStreamDtype(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  return onnxStreamProbe(rt, ep).dtype;
}

double onnxStreamBps(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  return onnxStreamProbe(rt, ep).bps;
}

bool onnxFp32Narrowed(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  return onnxStreamProbe(rt, ep).fp32Narrowed;
}

// ---------------------------------------------------------------------------
// Row-reduction view
// ---------------------------------------------------------------------------

namespace
{
struct Rank4Store
{
  std::mutex mtx;
  std::unordered_set<std::string> keys;
};
Rank4Store &rank4Store()
{
  static Rank4Store s;
  return s;
}
} // namespace

void onnxNoteRank4Reduce(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  const std::string key = probeKey(rt, ep);
  Rank4Store &s = rank4Store();
  std::lock_guard<std::mutex> lk(s.mtx);
  s.keys.insert(key);
}

bool onnxPrefersRank4Reduce(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  const std::string key = probeKey(rt, ep);
  Rank4Store &s = rank4Store();
  std::lock_guard<std::mutex> lk(s.mtx);
  return s.keys.count(key) > 0;
}

namespace
{
// The race graph's side: big enough that a slow reduction stands clear of the
// submission it rides on -- OpenVINO's GPU on an Arc A380 spent 0.68 ms of
// reduction on a [2048, 2048] fp16 product against a ~0.5 ms submission, and
// 0.10 ms in the TwoStep order -- and 16 MB at fp32, nothing to hold.
constexpr int64_t kReduceRaceDim = 2048;

// TwoStep has to take at most this share of the column maxima's time before
// gemm leaves the view every other row is measured in.  Where the
// reduction costs a provider nothing the two graphs time alike, and a margin
// keeps noise from moving a row between views run to run.
constexpr double kTwoStepWinShare = 0.9;
} // namespace

OnnxReduceView onnxGemmReduceView(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                  int dtype)
{
  if (onnxPrefersRank4Reduce(rt, ep))
    return OnnxReduceView::Rank4;

  static std::unordered_map<std::string, OnnxReduceView> memo;
  static std::mutex mtx;
  const std::string memoKey = probeKey(rt, ep) + '\x1f' + std::to_string(dtype);
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto it = memo.find(memoKey);
    if (it != memo.end())
      return it->second;
  }

  const int64_t n = kReduceRaceDim;
  std::string xRaw;
  fillTensor(xRaw, dtype, n * n, 0x9e3779b9u);
  const std::string sVal = onnxFloatScalar(1.0f, dtype);

  // Mean microseconds a run of the race graph in `view` takes: the best of two
  // batches after a warm-up, as the shape probe times its graphs; -1 when it
  // could not be built or run.
  auto timeView = [&](OnnxReduceView view) -> double {
    std::string model = onnxResidentReduceModel(n, n, dtype, xRaw, view);
    OnnxSessionResult ses;
    xpupeak::MlBuild guard({"onnx-reduce", view == OnnxReduceView::TwoStep ? "two-step" : "rows",
                            std::to_string(n) + "^2"},
                           xpupeak::MlBuildPlan::first(0.0));
    guard.run([&] {
      ses = onnxCreateSession(rt, ep, model, /*keepConstantsUnfolded=*/true);
      return ses.session != nullptr;
    });
    std::string().swap(model);
    if (!ses.session)
    {
      XPUPEAK_VLOG("onnx-reduce[%s]: %s refused (%s)\n", ep.providerKey.c_str(),
                   view == OnnxReduceView::TwoStep ? "two-step" : "rows",
                   ses.error.c_str());
      return -1.0;
    }
    const int64_t outCount = onnxReducedDims(view, n)[0];
    std::vector<uint8_t> outBuf((size_t)outCount * dtypeSize(dtype), 0);
    OrtMemoryInfo *mi = nullptr;
    OrtValue *inVal = nullptr, *outVal = nullptr;
    OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                                OrtMemTypeDefault, &mi);
    const int64_t outShape[1] = {outCount};
    if (!st)
      st = rt.api->CreateTensorWithDataAsOrtValue(
          mi, const_cast<char *>(sVal.data()), sVal.size(), nullptr, 0,
          (ONNXTensorElementDataType)dtype, &inVal);
    if (!st)
      st = rt.api->CreateTensorWithDataAsOrtValue(
          mi, outBuf.data(), outBuf.size(), outShape, 1,
          (ONNXTensorElementDataType)dtype, &outVal);
    if (mi)
      rt.api->ReleaseMemoryInfo(mi);
    auto run = [&](unsigned int reps) -> double {
      static const char *ins[] = {"S"};
      static const char *outs[] = {"Y"};
      auto t0 = std::chrono::steady_clock::now();
      for (unsigned int i = 0; i < reps; i++)
      {
        OrtStatus *rs = rt.api->Run(ses.session, nullptr, ins,
                                    (const OrtValue *const *)&inVal, 1, outs, 1,
                                    &outVal);
        if (rs)
        {
          rt.api->ReleaseStatus(rs);
          return -1.0;
        }
      }
      return elapsedUs(t0) / reps;
    };
    double us = -1.0;
    if (st)
      rt.api->ReleaseStatus(st);
    else if (run(3) > 0.0)
    {
      const double a = run(10), b = run(10);
      us = (a > 0.0 && b > 0.0) ? std::min(a, b) : -1.0;
    }
    if (inVal)
      rt.api->ReleaseValue(inVal);
    if (outVal)
      rt.api->ReleaseValue(outVal);
    rt.api->ReleaseSession(ses.session);
    return us;
  };

  OnnxReduceView pick = OnnxReduceView::Rows;
  if (!xpupeak::cancelRequested())
  {
    const double rowsUs = timeView(OnnxReduceView::Rows);
    const double twoUs = (rowsUs > 0.0 && !xpupeak::cancelRequested())
                             ? timeView(OnnxReduceView::TwoStep)
                             : -1.0;
    if (twoUs > 0.0 && twoUs < rowsUs * kTwoStepWinShare)
      pick = OnnxReduceView::TwoStep;
    XPUPEAK_VLOG("onnx-reduce[%s/%s]: %lld^2 down the columns %.0f us, along the "
                 "rows then down %.0f us -> %s\n",
                 ep.providerKey.c_str(), onnxProfileTypeName(dtype), (long long)n,
                 rowsUs, twoUs,
                 pick == OnnxReduceView::TwoStep ? "two-step" : "columns");
  }

  std::lock_guard<std::mutex> lk(mtx);
  memo.emplace(memoKey, pick);
  return pick;
}

// ---------------------------------------------------------------------------
// Folding record
// ---------------------------------------------------------------------------

namespace
{
struct FoldStore
{
  std::mutex mtx;
  std::unordered_map<std::string, std::unordered_set<std::string>> map;
};
FoldStore &foldStore()
{
  static FoldStore s;
  return s;
}
} // namespace

void onnxNoteGemmFolded(const onnx_ep_info_t &ep, const std::string &label)
{
  const std::string key = epIdentity(ep);
  FoldStore &s = foldStore();
  std::lock_guard<std::mutex> lk(s.mtx);
  s.map[key].insert(label);
}

bool onnxGemmFolded(const onnx_ep_info_t &ep, const std::string &label)
{
  const std::string key = epIdentity(ep);
  FoldStore &s = foldStore();
  std::lock_guard<std::mutex> lk(s.mtx);
  auto it = s.map.find(key);
  if (it == s.map.end())
    return false;
  return it->second.count(label) > 0;
}

void onnxClearGemmFolded(const onnx_ep_info_t &ep)
{
  const std::string key = epIdentity(ep);
  FoldStore &s = foldStore();
  std::lock_guard<std::mutex> lk(s.mtx);
  s.map.erase(key);
}

// ---------------------------------------------------------------------------
// Viability
// ---------------------------------------------------------------------------

bool onnxEpViable(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                  std::string &reason)
{
  // Memoized: listing (CLI, FFI catalog) and runAll() each ask, and the
  // answer cannot change while the runtime stays mapped (handles are
  // leaked on purpose, so the base pointer is a stable identity).
  static std::unordered_map<std::string, std::pair<bool, std::string>> memo;
  static std::mutex mtx;
  const std::string memoKey = probeKey(rt, ep);
  {
    std::lock_guard<std::mutex> lk(mtx);
    auto it = memo.find(memoKey);
    if (it != memo.end())
    {
      reason = it->second.second;
      return it->second.first;
    }
  }

  // Tier 0 -- attach, no model and no session.  A target the provider
  // cannot serve fails here, fast, with nothing compiled (OpenVINO NPU
  // with no NPU, a QNN backend_path with no library behind it).  Session
  // creation runs the same append first, so an attach failure means every
  // later attempt would fail identically: record it and stop.
  //
  // Tier 1 -- the trivial graph: one Mul over 64 fp16 values, the cheapest
  // session every ahead-of-time compiler here can build (the
  // dispatch-latency test's graph, shared via onnxTrivialMulModel).  A
  // live EP answers here and never pays for a matmul it was only ever
  // going to pass.  The output depends on a runtime input, so there is
  // nothing to fold and default session options match the latency test's
  // own session exactly.
  //
  // Tier 2 -- matmul legs: fp32 and fp16 plain plus int8 QDQ in both
  // spellings.  No known EP needs these to prove viable, but an
  // integer-only NPU with no float path would decline the trivial Mul
  // while fusing int8 QDQ, and only these legs catch that.  All three
  // spell at opset 17, so no runtime gate applies.
  //
  // Creation only, no runs: the failures this filters all happen at
  // creation -- an absent device or a graph no EP backend takes under the
  // fallback guard -- fast, with nothing compiled on the failure paths.
  //
  // The refusals are expected, but ORT reports some at ERROR severity
  // (OpenVINO's missing NPU target), which with no LogSink installed
  // (--list-devices, the GUI catalog) would reach the terminal past the
  // console mute.  Demote the relay while probing; the reason is kept
  // from the returned statuses and the verbose lines below.
  const OnnxOrtRelayGuard relayGuard;
  const OnnxPlacementLogGuard placementLog;
  const std::string tag =
      ep.providerKey + (ep.epDevice.empty() ? "" : "/" + ep.epDevice);
  std::string firstErr;

  {
    auto t0 = std::chrono::steady_clock::now();
    std::string attachErr = onnxProviderAttach(rt, ep);
    XPUPEAK_VLOG("onnx-viable[%s]: attach %.1f ms (%s)\n", tag.c_str(),
                 elapsedUs(t0) / 1000.0,
                 attachErr.empty() ? "ok" : attachErr.c_str());
    if (!attachErr.empty())
    {
      reason = attachErr;
      std::lock_guard<std::mutex> lk(mtx);
      memo.emplace(memoKey, std::make_pair(false, reason));
      return false;
    }
  }

  {
    // Placement is not the question here (onnx_session.h): Core ML runs a
    // 64-value multiply on the CPU under every configuration, and a
    // provider that builds it is alive.
    OnnxSessionResult ses;
    xpupeak::MlBuild guard({"onnx-viable", tag, "trivial"}, xpupeak::MlBuildPlan::first(0.0));
    guard.run([&] {
      ses = onnxCreateSession(rt, ep, onnxTrivialMulModel(), /*keepConstantsUnfolded=*/false,
                              /*profile=*/false, /*keepQdqUnfused=*/false, /*verifyPlacement=*/false);
      return ses.session != nullptr;
    });
    const double us = guard.us();
    if (ses.session)
    {
      XPUPEAK_VLOG("onnx-viable[%s]: trivial %.1f ms (ok)\n", tag.c_str(),
                   us / 1000.0);
      rt.api->ReleaseSession(ses.session);
      reason.clear();
      std::lock_guard<std::mutex> lk(mtx);
      memo.emplace(memoKey, std::make_pair(true, reason));
      return true;
    }
    XPUPEAK_VLOG("onnx-viable[%s]: trivial %.1f ms (%s)\n", tag.c_str(),
                 us / 1000.0, ses.error.c_str());
    firstErr = ses.error;
  }

  auto tryBuild = [&](const Variant &v, int actDtype, int wgtDtype) {
    if (xpupeak::cancelRequested())
      return false;
    GemmSetup s;
    xpupeak::MlBuild guard({"onnx-viable", tag, v.label}, xpupeak::MlBuildPlan::first(0.0));
    guard.run([&] {
      s = makeSetup(rt, ep, v, kProbeDim, /*profile=*/false, actDtype, /*reduceInFloat=*/false, wgtDtype,
                    OnnxLiveShape::ResultScaled, /*verifyPlacement=*/false);
      return s.session != nullptr;
    });
    const double us = guard.us();
    const bool ok = (s.session != nullptr);
    if (!ok && firstErr.empty())
      firstErr = s.error;
    XPUPEAK_VLOG("onnx-viable[%s]: %s%d%s %.1f ms (%s)\n", tag.c_str(),
                 v.qdq ? "qdq-" : "", v.dtype,
                 v.qdq ? (actDtype == ONNX_DT_UINT8 ? "-u8" : "-s8") : "",
                 us / 1000.0, ok ? "ok" : s.error.c_str());
    destroySetup(rt, s);
    return ok;
  };

  static const Variant kFp32{ONNX_DT_FLOAT, false, "", {}, "", 0, false};
  static const Variant kFp16{ONNX_DT_FLOAT16, false, "", {}, "", 0, false};
  static const Variant kInt8{ONNX_DT_INT8, true, "", {}, "", 0, false};
  const bool ok = tryBuild(kFp32, 0, 0) || tryBuild(kFp16, 0, 0) ||
                  tryBuild(kInt8, ONNX_DT_INT8, ONNX_DT_INT8) ||
                  tryBuild(kInt8, ONNX_DT_UINT8, ONNX_DT_INT8);

  reason = ok ? "" : (firstErr.empty() ? "the provider refused every probe graph"
                                       : firstErr);
  {
    std::lock_guard<std::mutex> lk(mtx);
    memo.emplace(memoKey, std::make_pair(ok, reason));
  }
  return ok;
}

#endif // ENABLE_ONNX
