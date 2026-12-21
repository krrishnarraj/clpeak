#ifdef ENABLE_COREML

// What a compute unit's answer shows of the arithmetic it ran: the probes of
// include/common/arith_proof.h on the rate rows' own operators, each built
// and run once and memoised beside the answer checks (numeric_error.cpp).
//
// Core ML names no kernel.  Its W8A8 graph is quantize / dequantize around a
// 16-bit `matmul`, and the compute plan says which unit ran it, never whether
// the unit took the pattern as one int8 multiply or did as written.  On an
// M1 Pro the Neural Engine's product is exact in all 1048576 outputs, and on
// the GPU and the CPU 99.9% and 99.6% of them are wrong, as they are for the
// same values sent as fp16.  So gemm's int8 row is published only where the
// answer proves it, in the weight layout it was timed in.
//
// fp16 and bf16 rates are not published on a CPU with no arithmetic in them,
// which an Intel Mac's is without fp16: it multiplies them in a wider type,
// and no answer can show that.
//
// An fp16 row claims its operands and the type its products are added up in,
// which is all an answer can show.  A weight-only row of the transformer block
// is asked both: whether its kernel multiplied integers, and where it did not,
// what its own graph's products are added up in.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <algorithm>
#include <string>
#include <vector>

namespace
{

// The products each output of a matmul probe sums, and the channels of a 1x1
// convolution's: the shared probes' own depth.  Never above 8192: a 1x1
// convolution over 16384 channels hung inside the OS on an M1 Pro's Neural
// Engine, and the process had to be killed.
// Integer claims are asked at this one alone, with no shallower one to fall
// back on (proveByDepth): over fewer products an fp32 kernel passes at scales
// held in fp16, as this backend's graphs hold them.
constexpr int64_t kDepth = xpupeak::kCancelDepth;
static_assert(kDepth <= 8192, "a deeper probe can hang inside the OS");
// A 3x3's channels, the convolution rows' own: the Neural Engine cannot run
// one over 4096, and 256 of them already sum 2304 products.
constexpr int64_t kDepth3x3 = 256;

// A matmul probe's rows and columns, and the side of a convolution probe's
// output.  Core ML's planner keeps small work on the CPU -- on an M1 Pro it
// sends the Neural Engine no product narrower than 256 a side at this depth,
// and the GPU none narrower than 512 -- so where it calls a size too small
// the next is tried, as the ladders climb past that refusal.
constexpr int64_t kMinSide = 1024, kMaxSide = 4096;
constexpr int64_t kMinMap = 32, kMaxMap = 128;

// What an fp16 probe's total climbs to.  A unit may hold intermediates in a
// limited range -- the Neural Engine misbehaves past about 32768 -- so it is
// a sixteenth of a library's.
constexpr double kTotal = 2048.0;

const char *const kWho = "this compute unit's";

// A probe's graph built and run once: the product's fp16 elements, or why
// there are none.
struct ProofRun
{
  std::vector<uint8_t> y;
  std::string why;
  bool tooSmall = false;   // the planner's size decision, not the unit's
  double buildS = 0.0, runMs = 0.0;
};

// `prog` takes x[xDims] in fp16, which `fill` writes, and gives `outputs`
// elements.  Only a run the compute plan puts on `dev` comes back.
template <class Fill>
ProofRun runProof(const coreml_device_info_t &dev, CoremlWeight w, const std::string &key,
                  const CoremlProgram &prog, const CoremlDims &xDims, int64_t outputs, Fill fill)
{
  ProofRun r;
  // A first build, never capped, as the accuracy graphs are.
  xpupeak::MlBuild build({"arithmetic", coremlWeightLabel(w), key}, xpupeak::MlBuildPlan::first(0.0));
  std::unique_ptr<CoremlSession> s;
  build.run([&] { return (s = CoremlSession::create(dev, prog, r.why)) != nullptr; });
  r.buildS = build.us() / 1.0e6;
  if (!s)
    return r;
  if (!s->onDevice())
  {
    r.tooSmall = s->offDeviceCapable();
    r.why = coremlOffDeviceReason(dev, *s);
    return r;
  }
  if (!s->planKnown && dev.kind != CoremlDeviceKind::Cpu)
  {
    r.why = "Core ML's compute plan does not say where it ran";
    return r;
  }
  uint64_t count = 1;
  for (int64_t d : xDims)
    count *= (uint64_t)d;
  void *x = s->bindInput("x", CML_FP16, xDims, (size_t)coremlElemBytes(CML_FP16, (int64_t)count), r.why);
  if (!x)
    return r;
  fill(x);
  const double us = s->timeRuns(1, r.why);
  if (us <= 0.0 || !s->outputBytes("y", r.y, r.why))
    r.y.clear();
  else if (r.y.size() != coremlElemBytes(CML_FP16, outputs))
  {
    r.y.clear();
    r.why = "unexpected output size";
  }
  else
    r.runMs = us / 1.0e3;
  return r;
}

void logProof(const coreml_device_info_t &dev, CoremlWeight w, const std::string &key, const ProofRun &r,
              const std::string &verdict)
{
  XPUPEAK_VLOG("arithmetic[%s/%s]: %s: %s (built in %.2f s, ran in %.1f ms)\n", dev.displayName.c_str(),
               coremlWeightLabel(w), key.c_str(), verdict.c_str(), r.buildS, r.runMs);
}

std::string matMulKey(int64_t side, int64_t depth, bool transposed)
{
  return std::to_string(side) + "x" + std::to_string(depth) + "x" + std::to_string(side) + " " +
         coremlLayoutName(transposed);
}

// The codes a format multiplies if it multiplies integers; false for a float
// format.
bool cancelSpecFor(CoremlWeight w, xpupeak::CancelSpec &s)
{
  s.depth = kDepth;
  s.scaleType = xpupeak::DType::Fp16;   // what the graphs hold their scales in
  s.quantizedOut = w == CoremlWeight::Int8Qdq;
  switch (w)
  {
  case CoremlWeight::Int8Qdq:
  case CoremlWeight::Int8Channel:
    return true;
  case CoremlWeight::Int4Block:
    s.block = kCoremlWeightBlock;
    s.weight = xpupeak::DType::Int4;
    return true;
  case CoremlWeight::Int4Lut:
    s.weight = xpupeak::DType::Int4;
    return true;
  default:
    return false;
  }
}

xpupeak::ArithProof measureProof(const coreml_device_info_t &dev, CoremlWeight w, bool transposed)
{
  xpupeak::CancelSpec spec;
  if (!cancelSpecFor(w, spec))
    return xpupeak::unproven(xpupeak::Probe::Cancel, "a float format claims no integer arithmetic");
  xpupeak::ArithProof v;
  for (int64_t side = kMinSide; side <= kMaxSide; side *= 2)
  {
    spec.rows = spec.cols = side;
    const xpupeak::CancelProbe p(spec);
    if (!p.invalid().empty())
      return xpupeak::unproven(xpupeak::Probe::Cancel, p.invalid());
    // The values the codes stand for: the emitter encodes them as it does
    // every row's weights, and finds the probe's one scale in each column,
    // block or table.
    std::vector<float> weights((size_t)(kDepth * side));
    p.writeB(weights.data(), xpupeak::DType::Fp32, 1, (size_t)side);
    const std::string key = matMulKey(side, kDepth, transposed);
    const ProofRun r = runProof(
        dev, w, key,
        coremlProofMatMulModel(side, kDepth, side, w, weights, p.actScale(), p.outScale(), transposed),
        {side, kDepth}, side * side, [&](void *x) { p.writeA(x, xpupeak::DType::Fp16, kDepth, 1); });
    v = r.y.empty() ? xpupeak::unproven(xpupeak::Probe::Cancel, r.why)
                    : p.judge(xpupeak::ProductView::rowMajor(r.y.data(), xpupeak::DType::Fp16, side, side));
    logProof(dev, w, key, r, xpupeak::proofSummary(v));
    if (!r.tooSmall)
      break;
  }
  return v;
}

// The type a format's graph over fp16 activations holds its weights in; false
// for one with other activations.
bool absorbWeightFor(CoremlWeight w, xpupeak::DType &t)
{
  switch (w)
  {
  case CoremlWeight::Fp16: t = xpupeak::DType::Fp16; return true;
  case CoremlWeight::Int8Channel: t = xpupeak::DType::Int8; return true;
  case CoremlWeight::Int4Block:
  case CoremlWeight::Int4Lut: t = xpupeak::DType::Int4; return true;
  default: return false;
  }
}

xpupeak::TotalProof measureTotal(const coreml_device_info_t &dev, CoremlWeight w, bool transposed, int64_t depth)
{
  xpupeak::AbsorbSpec spec;
  if (!absorbWeightFor(w, spec.weight))
    return xpupeak::unknownTotal("only a format with fp16 activations is asked for its running total");
  xpupeak::TotalProof v;
  for (int64_t side = kMinSide; side <= kMaxSide; side *= 2)
  {
    spec.rows = spec.cols = side;
    spec.depth = depth;
    spec.total = kTotal;
    const xpupeak::AbsorbProbe p(spec);
    if (!p.invalid().empty())
      return xpupeak::unknownTotal(p.invalid());
    std::vector<float> weights((size_t)(depth * side));
    p.writeB(weights.data(), xpupeak::DType::Fp32, 1, (size_t)side);
    const std::string key = matMulKey(side, depth, transposed);
    const ProofRun r = runProof(
        dev, w, key,
        coremlProofMatMulModel(side, depth, side, w, weights, 0.0f, 0.0f, transposed),
        {side, depth}, side * side, [&](void *x) { p.writeA(x, xpupeak::DType::Fp16, depth, 1); });
    v = r.y.empty() ? xpupeak::unknownTotal(r.why)
                    : p.judge(xpupeak::ProductView::rowMajor(r.y.data(), xpupeak::DType::Fp16, side, side));
    logProof(dev, w, key, r, xpupeak::proofSummary(v));
    if (!r.tooSmall)
      break;
  }
  return v;
}

// The same total in the convolution rows' operator.  A 3x3 carries the
// operand in its centre weight, with zeros around it; every position of the
// input holds the same values, so neither the stride nor the padding changes
// what an output sums.
xpupeak::TotalProof measureConvTotal(const coreml_device_info_t &dev, int64_t kernel, int64_t stride,
                                     int64_t depth)
{
  const int64_t taps = kernel * kernel;
  const int64_t cols = std::min(depth, kMinSide);
  xpupeak::TotalProof v;
  for (int64_t outSide = kMinMap; outSide <= kMaxMap; outSide *= 2)
  {
    const int64_t side = outSide * stride;
    xpupeak::AbsorbSpec spec;
    spec.rows = side * side;
    spec.depth = depth;
    spec.cols = cols;
    spec.total = kTotal;
    const xpupeak::AbsorbProbe p(spec);
    std::string weights((size_t)coremlElemBytes(CML_FP16, cols * depth * taps), '\0');
    p.writeB(&weights[(size_t)coremlElemBytes(CML_FP16, taps / 2)], xpupeak::DType::Fp16, (size_t)(depth * taps),
             (size_t)taps);
    const std::string key = "conv" + std::to_string(kernel) + "x" + std::to_string(kernel) + "s" +
                            std::to_string(stride) + " " + std::to_string(depth) + " to " + std::to_string(cols) +
                            " channels over " + std::to_string(side) + "x" + std::to_string(side);
    const ProofRun r = runProof(dev, CoremlWeight::Fp16, key,
                                coremlProofConvModel(side, depth, cols, kernel, stride, weights),
                                {1, depth, side, side}, outSide * outSide * cols,
                                [&](void *x) { p.writeA(x, xpupeak::DType::Fp16, 1, (size_t)(side * side)); });
    v = r.y.empty() ? xpupeak::unknownTotal(r.why)
                    : p.judge(xpupeak::ProductView::colMajor(r.y.data(), xpupeak::DType::Fp16, outSide * outSide,
                                                             cols));
    logProof(dev, CoremlWeight::Fp16, key, r, xpupeak::proofSummary(v));
    if (!r.tooSmall)
      break;
  }
  return v;
}

} // namespace

const xpupeak::ArithProof &CoreMLPeak::proof(const coreml_device_info_t &dev, CoremlWeight w, bool transposed)
{
  const auto at = proofs_.try_emplace(std::make_tuple((int)dev.kind, dev.gpuIndex, (int)w, transposed));
  if (at.second)
    at.first->second = measureProof(dev, w, transposed);
  return at.first->second;
}

std::string CoreMLPeak::unprovenAnswer(const coreml_device_info_t &dev, CoremlWeight w, bool transposed,
                                       bool conv1x1)
{
  if (w == CoremlWeight::Int8Qdq)
    return xpupeak::unprovenReason(proof(dev, w, transposed), kWho, "int8");
  if (dev.kind != CoremlDeviceKind::Cpu || (w != CoremlWeight::Fp16 && w != CoremlWeight::Bf16))
    return std::string();
  const xpupeak::DType t = w == CoremlWeight::Fp16 ? xpupeak::DType::Fp16 : xpupeak::DType::Bf16;
  // A format Core ML refused was multiplied in nothing, and the row's own
  // build gives its refusal: bf16's, on every unit.
  if (!xpupeak::cpuLacksArithmetic(t) || answerCheck(dev, w, conv1x1).read < 0)
    return std::string();
  return xpupeak::cpuLacksReason(t);
}

const xpupeak::TotalProof &CoreMLPeak::runningTotal(const coreml_device_info_t &dev, bool transposed)
{
  return runningTotal(dev, CoremlWeight::Fp16, transposed);
}

const xpupeak::TotalProof &CoreMLPeak::runningTotal(const coreml_device_info_t &dev, CoremlWeight w,
                                                    bool transposed)
{
  const auto at = totals_.try_emplace(
      std::make_tuple((int)dev.kind, dev.gpuIndex, (int)w, (int64_t)0, (int64_t)transposed));
  if (at.second)
    at.first->second = xpupeak::totalByDepth([&](int64_t depth) { return measureTotal(dev, w, transposed, depth); });
  return at.first->second;
}

xpupeak::MultiplyShown CoreMLPeak::weightOnlyKernel(const coreml_device_info_t &dev, CoremlWeight w,
                                                    bool transposed)
{
  const xpupeak::ArithProof &p = proof(dev, w, transposed);
  if (p.proven() || p.refuted())
    return xpupeak::multiplyByProof(p);
  const int t = transposed ? 1 : 0;
  return xpupeak::multiplyByError(answerCheck(dev, w).layout[t], answerCheck(dev, CoremlWeight::Fp16).layout[t]);
}

const xpupeak::TotalProof &CoreMLPeak::convRunningTotal(const coreml_device_info_t &dev, int64_t kernel,
                                                        int64_t stride)
{
  const auto at =
      totals_.try_emplace(std::make_tuple((int)dev.kind, dev.gpuIndex, (int)CoremlWeight::Fp16, kernel, stride));
  if (at.second)
    at.first->second =
        kernel == 1 ? xpupeak::totalByDepth([&](int64_t depth) { return measureConvTotal(dev, kernel, stride, depth); })
                    : measureConvTotal(dev, kernel, stride, kDepth3x3);
  return at.first->second;
}

#endif // ENABLE_COREML
