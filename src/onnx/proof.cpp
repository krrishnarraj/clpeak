// What a provider's answer shows of the arithmetic it ran: the probes of
// include/common/arith_proof.h in the rate rows' own graphs, each built and run
// once and memoised beside the answer checks (numeric_error.cpp).
//
// A kernel's name proves nothing.  A provider that takes a graph whole names
// one opaque kernel, and QLinearMatMul says the pattern was matched, never what
// was multiplied.  So a gemm row quantized on both sides is published only
// where the answer proves its arithmetic, in the live shape it is timed in, and
// a transformer block's prompt only where its projections' does.
//
// The probe matmul sums products that cancel exactly, so it proves the kernel
// adds exact products and not what one does past the ends of its range: the CPU
// provider's kernels on an x86 CPU without VNNI add pairs of products in 16
// bits and saturate on full-range weights, which the format's accuracy row
// reports.
//
// An fp16 or bf16 row claims its operands and the type its products are added
// up in, which is all an answer can show.  That the multiply itself ran wider
// is the profile's to say, or the CPU's (onnxWidenedReason).
//
// A weight-only format claims neither: its row says what the kernel did.  The
// check product cannot ask it -- MatMulNBits quantizes the activations block by
// block, in scales of its own -- so the size of its answer's error says whether
// it multiplied integers (weightOnlyKernel), and where it did not, the same
// probe as fp16's says what its products are added up in.

#include "onnx_peak.h"
#include "gemm_setup.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <string>
#include <utility>
#include <vector>

using namespace onnxgemm;

namespace
{

// A convolution's channels, in and out: the rows' own (conv.cpp).
constexpr int64_t kChannels = 256;

// A matmul probe's rows and columns, and the side of a convolution probe's
// output.  The provider's runtime may place a size this small on another unit
// (Core ML's planner does); the next is tried then, as many times as the
// ladders climb past that refusal.
constexpr int64_t kMinSide = 256;
constexpr int64_t kMinMap = 32;

// What an fp16 probe's total climbs to: a unit may hold intermediates in a
// limited range, and the Neural Engine, which the CoreML provider reaches,
// misbehaves past about 32768.
constexpr double kTotal = 2048.0;

const char *const kWho = "this provider's";

xpupeak::DType probeType(int dtype)
{
  switch (dtype)
  {
  case ONNX_DT_FLOAT16: return xpupeak::DType::Fp16;
  case ONNX_DT_BFLOAT16: return xpupeak::DType::Bf16;
  case ONNX_DT_INT8: return xpupeak::DType::Int8;
  case ONNX_DT_UINT8: return xpupeak::DType::Uint8;
  case ONNX_DT_INT4: return xpupeak::DType::Int4;
  case ONNX_DT_FLOAT8E4M3FN: return xpupeak::DType::Fp8E4m3;
  case ONNX_DT_FLOAT8E5M2: return xpupeak::DType::Fp8E5m2;
  case ONNX_DT_FLOAT4E2M1: return xpupeak::DType::Fp4E2m1;
  default: return xpupeak::DType::Fp32;
  }
}

// The format a variant quantized on both sides multiplies in.
xpupeak::DType formatOf(const Variant &v)
{
  return v.nvfp4 ? xpupeak::DType::Nvfp4 : probeType(v.dtype);
}

bool claimsProof(const Variant &v)
{
  return v.qdq || v.nvfp4;
}

bool deviceGone(const onnx_ep_info_t &ep)
{
  return ep.deviceType != DeviceType::Cpu && onnxDeviceLost();
}

// A probe's operands in the layout its graph holds them in.
template <class Probe>
ProductOperands operandsOf(const Probe &p, xpupeak::DType a, xpupeak::DType b, bool conv1x1)
{
  ProductOperands ops;
  ops.M = p.spec().rows;
  ops.K = p.spec().depth;
  ops.N = p.spec().cols;
  ops.a.assign(xpupeak::proofBytes(a, (uint64_t)(ops.M * ops.K)), '\0');
  ops.b.assign(xpupeak::proofBytes(b, (uint64_t)(ops.K * ops.N)), '\0');
  if (conv1x1)
  {
    p.writeA(&ops.a[0], a, 1, (size_t)ops.M);
    p.writeB(&ops.b[0], b, (size_t)ops.K, 1);
  }
  else
  {
    p.writeA(&ops.a[0], a, (size_t)ops.K, 1);
    p.writeB(&ops.b[0], b, 1, (size_t)ops.N);
  }
  return ops;
}

// A probe's graph built and run once: the whole product, or why there is none.
struct ProofRun
{
  std::vector<uint8_t> y;
  int dtype = ONNX_DT_FLOAT;
  std::string why;
  bool tooSmall = false;   // the runtime's size decision, not the provider's
  double buildS = 0.0, runMs = 0.0;
  std::string ops;         // the kernels that ran, for the log
};

template <class Make>
ProofRun runProof(const OrtRuntime &rt, const onnx_ep_info_t &ep, const std::string &form,
                  const std::string &key, Make make)
{
  ProofRun r;
  GemmSetup g;
  // A first build, never capped, as the accuracy graphs are.
  xpupeak::MlBuild build({"arithmetic", form, key}, xpupeak::MlBuildPlan::first(0.0));
  build.run([&] {
    g = make();
    return g.session != nullptr;
  });
  r.buildS = build.us() / 1.0e6;
  r.tooSmall = g.offDevice;
  double us = 0.0;
  if (g.session)
  {
    us = timeRuns(rt, g, 1);
    r.ops = onnxJoinOps(onnxCollectExecutedOps(rt, g.session));
  }
  if (us > 0.0 && deviceGone(ep))
    g.error = "the device was lost while it ran";
  else if (us > 0.0)
  {
    r.runMs = us / 1.0e3;
    r.dtype = g.outDtype;
    r.y = std::move(g.outBuf);
  }
  destroySetup(rt, g);
  if (r.y.empty())
    r.why = g.error.empty() ? "the provider gave no reason" : g.error;
  return r;
}

void logProof(const onnx_ep_info_t &ep, const std::string &form, const std::string &key, const ProofRun &r,
              const std::string &verdict)
{
  XPUPEAK_VLOG("arithmetic[%s/%s]: %s: %s (built in %.2f s, ran in %.1f ms%s%s)\n", ep.providerKey.c_str(),
               form.c_str(), key.c_str(), verdict.c_str(), r.buildS, r.runMs, r.ops.empty() ? "" : ": ",
               r.ops.c_str());
}

std::string matMulKey(OnnxLiveShape shape, int64_t side, int64_t depth)
{
  return std::string(onnxLiveShapeName(shape)) + " " + xpupeak::mlProductKey(side, depth, side);
}

// Names the activations' scheme where it is not the gemm probe's.
std::string schemeWords(const OnnxProbeResult &pr, int actDtype)
{
  return actDtype == pr.actDtype ? std::string()
                                 : std::string(" on ") + xpupeak::toString(probeType(actDtype)) + " activations";
}

xpupeak::ProductView viewOf(const ProofRun &r, int64_t rows, int64_t cols, bool conv)
{
  return conv ? xpupeak::ProductView::colMajor(r.y.data(), probeType(r.dtype), rows, cols)
              : xpupeak::ProductView::rowMajor(r.y.data(), probeType(r.dtype), rows, cols);
}

xpupeak::ArithProof measureProof(const OrtRuntime &rt, const onnx_ep_info_t &ep, const Variant &v,
                                 const OnnxProbeResult &pr, OnnxLiveShape shape, int actDtype,
                                 int64_t depth)
{
  xpupeak::ArithProof verdict;
  int64_t side = kMinSide;
  for (int size = 0; size < kOnnxOffDevicePatience; size++, side *= 2)
  {
    xpupeak::CancelSpec spec;
    spec.act = spec.weight = formatOf(v);
    spec.rows = spec.cols = side;
    spec.depth = depth;
    const xpupeak::CancelProbe p(spec);
    if (!p.invalid().empty())
      return xpupeak::unproven(xpupeak::Probe::Cancel, p.invalid());
    ProductOperands ops = v.nvfp4 ? operandsOf(p, spec.act, spec.weight, false)
                                  : operandsOf(p, probeType(actDtype), probeType(pr.wgtDtype), v.conv1x1);
    ops.aScale = p.actScale();
    ops.bScale = p.weightScale();
    ops.cScale = p.outScale();
    if (v.nvfp4)
    {
      // One E4M3 scale per block of 16, against the global one in aScale.
      ops.aScales.assign((size_t)(side * depth / v.blockSize), (char)xpupeak::floatToFp8E4M3(1.0f));
      ops.bScales.assign((size_t)(side * depth / v.blockSize),
                         (char)xpupeak::floatToFp8E4M3(xpupeak::kNvfp4BlockScaleB));
    }
    const std::string key = matMulKey(shape, side, depth) + schemeWords(pr, actDtype);
    const ProofRun r = runProof(rt, ep, v.label, key, [&] {
      return makeProductSetup(rt, ep, v, ops, actDtype, pr.reduceInFloat, pr.wgtDtype, shape);
    });
    verdict = r.y.empty() ? xpupeak::unproven(xpupeak::Probe::Cancel, r.why)
                          : p.judge(viewOf(r, side, side, v.conv1x1));
    logProof(ep, v.label, key, r, xpupeak::proofSummary(verdict));
    if (!r.tooSmall)
      break;
  }
  return verdict;
}

xpupeak::TotalProof measureTotal(const OrtRuntime &rt, const onnx_ep_info_t &ep, const Variant &v,
                                 const OnnxProbeResult &pr, int64_t depth)
{
  const OnnxLiveShape shape = ladderShapes(v, pr.shapes).front();
  xpupeak::TotalProof verdict;
  int64_t side = kMinSide;
  for (int size = 0; size < kOnnxOffDevicePatience; size++, side *= 2)
  {
    xpupeak::AbsorbSpec spec;
    spec.weight = probeType(v.dtype);
    spec.act = isWeightOnly(v) ? xpupeak::DType::Fp16 : spec.weight;
    spec.rows = spec.cols = side;
    spec.depth = depth;
    spec.total = kTotal;
    const xpupeak::AbsorbProbe p(spec);
    ProductOperands ops = operandsOf(p, spec.act, spec.weight, false);
    if (isWeightOnly(v))
    {
      // The probe's codes are its weights: every block at a scale of 1.
      const uint16_t one = xpupeak::floatToHalf(1.0f);
      for (int64_t i = 0; i < side * depth / v.blockSize; i++)
        ops.bScales.append(reinterpret_cast<const char *>(&one), sizeof one);
    }
    const std::string key = matMulKey(shape, side, depth);
    const ProofRun r = runProof(rt, ep, v.label, key, [&] {
      return makeProductSetup(rt, ep, v, ops, pr.actDtype, pr.reduceInFloat, pr.wgtDtype, shape);
    });
    verdict = r.y.empty() ? xpupeak::unknownTotal(r.why) : p.judge(viewOf(r, side, side, false));
    logProof(ep, v.label, key, r, xpupeak::proofSummary(verdict));
    if (!r.tooSmall)
      break;
  }
  return verdict;
}

// The same total in the convolution rows' operator.  A 3x3 carries the
// operand in its centre weight, with zeros around it; every position of the
// input holds the same values, so neither the stride nor the padding changes
// what an output sums.
xpupeak::TotalProof measureConvTotal(const OrtRuntime &rt, const onnx_ep_info_t &ep, int64_t kernel,
                                     int64_t stride)
{
  const int64_t taps = kernel * kernel;
  const std::string form = "fp16 conv" + std::to_string(kernel) + "x" + std::to_string(kernel) +
                           (stride > 1 ? "s" + std::to_string(stride) : "");
  xpupeak::TotalProof verdict;
  int64_t outSide = kMinMap;
  for (int size = 0; size < kOnnxOffDevicePatience; size++, outSide *= 2)
  {
    const int64_t side = outSide * stride;
    xpupeak::AbsorbSpec spec;
    spec.rows = side * side;
    spec.depth = spec.cols = kChannels;
    spec.total = kTotal;
    const xpupeak::AbsorbProbe p(spec);
    std::string x(xpupeak::proofBytes(spec.act, (uint64_t)(kChannels * spec.rows)), '\0');
    std::string w(xpupeak::proofBytes(spec.weight, (uint64_t)(kChannels * kChannels * taps)), '\0');
    p.writeA(&x[0], spec.act, 1, (size_t)spec.rows);
    p.writeB(&w[xpupeak::proofBytes(spec.weight, (uint64_t)(taps / 2))], spec.weight,
             (size_t)(kChannels * taps), (size_t)taps);
    const std::string key = std::to_string(kChannels) + " channels over " + std::to_string(side) + "x" +
                            std::to_string(side);
    const ProofRun r = runProof(rt, ep, form, key, [&] {
      return makeConvProductSetup(rt, ep, ONNX_DT_FLOAT16, kChannels, side, kernel, stride, x, w);
    });
    verdict = r.y.empty() ? xpupeak::unknownTotal(r.why)
                          : p.judge(viewOf(r, outSide * outSide, kChannels, true));
    logProof(ep, form, key, r, xpupeak::proofSummary(verdict));
    if (!r.tooSmall)
      break;
  }
  return verdict;
}

// Why a probe of `label` is not built at all, or empty: the 32^3 probe found
// no graph of the format the provider runs, or a fence withholds them, and
// its reason answers here too.  A lost device answers nothing.
std::string notAsked(const OrtRuntime &rt, const onnx_ep_info_t &ep, const std::string &label)
{
  if (deviceGone(ep))
    return "the device was lost";
  const OnnxProbeCache &cache = onnxProbeGemmCache(rt, ep);
  const auto at = cache.find(label);
  if (at == cache.end())
    return "no probe result for " + label;
  return at->second.ok ? std::string() : at->second.reason;
}

// A step whose worker ended there before: what the memo holds in its place.
std::string endedThere(const Peak::RiskyStep &step)
{
  return "the provider ended the process on it: " + step.ended();
}

// What passing over such a step costs, for the supervisor's message.
const char *const kSkipped = "what that answer shows left unestablished";

} // namespace

const xpupeak::ArithProof &OnnxPeak::proof(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                           const std::string &label, OnnxLiveShape shape, int actDtype)
{
  std::string form = label + " " + onnxLiveShapeName(shape);
  const OnnxProbeCache &cache = onnxProbeGemmCache(rt, ep);
  const auto probed = cache.find(label);
  if (probed != cache.end() && probed->second.ok && actDtype)
    form += schemeWords(probed->second, actDtype);
  const auto at = proofs_.try_emplace(onnxDeviceKey(ep) + '\x1f' + form);
  xpupeak::ArithProof &verdict = at.first->second;
  if (!at.second)
    return verdict;
  const Variant *v = findVariant(label);
  if (!v || !claimsProof(*v))
    return verdict = xpupeak::unproven(xpupeak::Probe::Cancel, label + " claims no quantized multiply");
  if (const std::string why = notAsked(rt, ep, label); !why.empty())
    return verdict = xpupeak::unproven(xpupeak::Probe::Cancel, why);
  if (auto step = riskyStep("checking the arithmetic of " + form, kSkipped))
    verdict = xpupeak::proveByDepth([&](int64_t depth) {
      return measureProof(rt, ep, *v, probed->second, shape, actDtype ? actDtype : probed->second.actDtype, depth);
    });
  else
    verdict = xpupeak::unproven(xpupeak::Probe::Cancel, endedThere(step));
  return verdict;
}

const OnnxProbeResult &OnnxPeak::gemmProbe(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                           const std::string &label)
{
  const OnnxProbeResult &settled = onnxProbeGemmCache(rt, ep).at(label);
  const Variant *v = findVariant(label);
  if (!v || !claimsProof(*v) || !settled.ok)
    return settled;
  auto stop = [&] { return xpupeak::cancelRequested() || deviceGone(ep); };
  // In the ladder's order, up to the shape it will time.
  for (OnnxLiveShape shape : ladderShapes(*v, settled.shapes))
    if (stop() || proof(rt, ep, label, shape).proven())
      return settled;

  const auto at = nextSchemes_.try_emplace(onnxDeviceKey(ep) + '\x1f' + label);
  OnnxProbeResult &next = at.first->second;
  if (at.second)
  {
    if (auto step = riskyStep("probing the next scheme of " + label, kSkipped))
      next = onnxProbeNextScheme(rt, ep, label, settled);
    else
      next.reason = endedThere(step);
  }
  // Probed in one shape.
  return next.ok && !stop() && proof(rt, ep, label, next.shapes.front(), next.actDtype).proven() ? next : settled;
}

std::string OnnxPeak::unprovenAnswer(const OrtRuntime &rt, const onnx_ep_info_t &ep, const std::string &label,
                                     OnnxLiveShape shape, int actDtype, int64_t depth)
{
  const Variant *v = findVariant(label);
  if (!v || !claimsProof(*v))
    return std::string();
  return xpupeak::unprovenReason(proof(rt, ep, label, shape, actDtype), kWho, xpupeak::toString(formatOf(*v)),
                                 depth);
}

xpupeak::MultiplyShown OnnxPeak::weightOnlyKernel(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                                  const std::string &label)
{
  const Variant *v = findVariant(label);
  if (!v || !isWeightOnly(*v))
    return {};
  return xpupeak::multiplyByError(answerCheck(rt, ep, label), answerCheck(rt, ep, "fp16"));
}

const xpupeak::TotalProof &OnnxPeak::runningTotal(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                                  const std::string &label)
{
  const auto at = totals_.try_emplace(onnxDeviceKey(ep) + '\x1f' + label);
  xpupeak::TotalProof &verdict = at.first->second;
  if (!at.second)
    return verdict;
  const Variant *v = findVariant(label);
  if (!v || (v->dtype != ONNX_DT_FLOAT16 && v->dtype != ONNX_DT_BFLOAT16 && !isWeightOnly(*v)))
    return verdict = xpupeak::unknownTotal(label + " takes no 16-bit float activations");
  if (const std::string why = notAsked(rt, ep, label); !why.empty())
    return verdict = xpupeak::unknownTotal(why);
  if (auto step = riskyStep("checking the running total of " + label, kSkipped))
    verdict = xpupeak::totalByDepth(
        [&](int64_t depth) { return measureTotal(rt, ep, *v, onnxProbeGemmCache(rt, ep).at(label), depth); });
  else
    verdict = xpupeak::unknownTotal(endedThere(step));
  return verdict;
}

const xpupeak::TotalProof &OnnxPeak::convRunningTotal(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                                      int64_t kernel, int64_t stride)
{
  const std::string form = "fp16 convolution " + std::to_string(kernel) + "x" + std::to_string(kernel) +
                           " stride " + std::to_string(stride);
  const auto at = totals_.try_emplace(onnxDeviceKey(ep) + '\x1f' + form);
  xpupeak::TotalProof &verdict = at.first->second;
  if (!at.second)
    return verdict;
  if (const std::string why = notAsked(rt, ep, "fp16"); !why.empty())
    return verdict = xpupeak::unknownTotal(why);
  if (auto step = riskyStep("checking the running total of the " + form, kSkipped))
    verdict = measureConvTotal(rt, ep, kernel, stride);
  else
    verdict = xpupeak::unknownTotal(endedThere(step));
  return verdict;
}

void OnnxPeak::proveArithmetic(const OrtRuntime &rt, const onnx_ep_info_t &ep)
{
  const bool rates = isAllowed(Benchmark::Gemm), errors = isAllowed(Benchmark::NumericError),
             block = isAllowed(Benchmark::TransformerBlock);
  auto stop = [&] { return xpupeak::cancelRequested() || deviceGone(ep); };
  const OnnxProbeCache &cache = onnxProbeGemmCache(rt, ep);
  auto ask = [&](const Variant &v) {
    const auto at = cache.find(v.label);
    if (at == cache.end() || !at->second.ok)
      return;
    const OnnxProbeResult &pr = at->second;
    if (isWeightOnly(v))
    {
      // The block's and its accuracy row's: gemm has none.
      if ((errors || block) && !stop())
        (void)runningTotal(rt, ep, v.label);
    }
    else if (claimsProof(v))
    {
      // The transformer block's formats, in its projections' one shape.
      if (block && !stop() && (v.label == std::string("int8_qdq") || v.label == std::string("fp8_e4m3")))
        (void)proof(rt, ep, v.label, OnnxLiveShape::OperandScaled);
      if (rates)
        (void)gemmProbe(rt, ep, v.label);
    }
    // An accuracy row names its total whether or not the rate row stands.
    else if (v.dtype != ONNX_DT_FLOAT && !stop() &&
             (errors || ((rates || block) && onnxWidenedReason(ep, v.dtype, pr.ranWider).empty())))
      (void)runningTotal(rt, ep, v.label);
  };
  if (rates || errors || block)
  {
    for (size_t i = 0; i < kFpVariantCount; i++)
      ask(kFpVariants[i]);
    for (size_t i = 0; i < kIntVariantCount; i++)
      ask(kIntVariants[i]);
  }
  // The convolution rows' two shapes (conv.cpp, kShapes).
  if (isAllowed(Benchmark::Conv) && onnxWidenedReason(ep, ONNX_DT_FLOAT16, "").empty())
    for (const auto &shape : {std::make_pair(3, 2), std::make_pair(1, 1)})
      if (!stop())
        (void)convRunningTotal(rt, ep, shape.first, shape.second);
}

std::string onnxWidenedReason(const onnx_ep_info_t &ep, int dtype, const std::string &ranIn)
{
  if (dtype != ONNX_DT_FLOAT16 && dtype != ONNX_DT_BFLOAT16)
    return std::string();
  const xpupeak::DType t = probeType(dtype);
  if (ep.deviceType == DeviceType::Cpu && xpupeak::cpuLacksArithmetic(t))
    return xpupeak::cpuLacksReason(t);
  if (ranIn.empty() || ranIn == onnxProfileTypeName(dtype))
    return std::string();
  return xpupeak::ranWiderReason("this provider", xpupeak::toString(t),
                                 ranIn == onnxProfileTypeName(ONNX_DT_FLOAT) ? "fp32"
                                 : ranIn == "double"                         ? "fp64"
                                                                             : ranIn);
}
