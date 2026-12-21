#ifdef ENABLE_LITERT

// What an accelerator's answer shows of the arithmetic it ran: the probes of
// include/common/arith_proof.h on the rate rows' own operators, each built
// and run once and memoised beside the answer checks (numeric_error.cpp).
//
// LiteRT says where a graph ran, and through the profiler what its kernels
// are called, and neither is the arithmetic.  On an M1 Pro XNNPACK's int8
// product is exact in all 1048576 outputs, while the Metal accelerator's is
// wrong in 99.9% of them, as it is for the same values sent as fp16 -- and
// the kernel an accelerator calls `fully_connected_int8` multiplies in fp16
// there and on an RTX 5060.  The verdict moves with the form, too: with its
// 8-bit kernels allowed the WebGPU accelerator is exact as FULLY_CONNECTED
// and as a 1x1 convolution, and a float kernel as a 3x3 or without them.  So
// an int8 or int16x8 rate is published only where the answer proves it, asked
// of the form it was timed in.
//
// An fp16 row claims its operands and the type its products are added up in,
// which is all an answer can show.  A weight-only row of the transformer block
// is asked both: whether its kernel multiplied integers, and where it did not,
// what its own graph's products are added up in.

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <memory>
#include <string>
#include <vector>

using xpupeak::DType;

namespace
{

// A matmul probe's rows and columns, gemm's first rung.  A GPU's 8-bit
// kernels are for "large sized" layers (litert_gpu_options.h), and at eight
// rows or fewer both GPUs tried take another kernel than the rows do.
constexpr int64_t kSide = 1024;
// A 3x3 probe's channels, the convolution rows' own, which already sum 2304
// products, and the side of its feature map.
constexpr int64_t kChannels3x3 = 256, kMap = 64;

// What an fp16 probe's total climbs to, a sixteenth of a library's: a unit
// behind an ML runtime may hold intermediates in a limited range.
constexpr double kTotal = 2048.0;

// What every byte of the output is set to before the run, a value no probe
// expects in any element type: an answer never written then proves nothing.
constexpr uint8_t kUnwritten = 0x55;

const char *const kWho = "this accelerator's";

DType elementType(xpupeak_tflite::TfType t)
{
  using xpupeak_tflite::TfType;
  switch (t)
  {
  case TfType::I8: return DType::Int8;
  case TfType::I4: return DType::Int4;
  case TfType::I16: return DType::Int16;
  case TfType::F16: return DType::Fp16;
  case TfType::BF16: return DType::Bf16;
  default: return DType::Fp32;
  }
}

// The operator and the sizes one probe asks: the matmul of the form, or the
// convolution rows' 3x3.
struct ProbeShape
{
  bool conv3x3 = false;
  int64_t stride = 1;
  // A matmul's depth, or a 1x1 convolution's channels, is one of the shared
  // kProofDepths.  The convolution rows' 256 channels would sum too few in a
  // 1x1 for an fp32 kernel's rounding to show.
  int64_t rows = kSide, depth = 0, cols = kSide;
  int taps = 1;
  int64_t outRows = kSide;

  ProbeShape(int64_t kernel, int64_t strideOf, int64_t depthOf)
  {
    depth = depthOf;
    if (kernel == 1)
      return;
    conv3x3 = true;
    stride = strideOf;
    rows = kMap * kMap;
    depth = cols = kChannels3x3;
    taps = (int)(kernel * kernel);
    outRows = (kMap / stride) * (kMap / stride);
  }
};

// One format's probe graph in one form.  `y` is the whole product of the
// operands last asked of it, or `why` says why there is none.
struct ProofRun
{
  std::unique_ptr<LitertSession> session;
  std::vector<uint8_t> y;
  DType type = DType::Fp32;
  std::string why;
  double buildS = 0.0, runMs = 0.0;
};

ProofRun buildProof(const LitertRuntime &rt, const litert_device_info_t &dev, const LitertPlan &plan,
                    const LitertForm &form, const std::string &label, const std::string &key, const ProbeShape &sh,
                    const LitertProofWeights &w)
{
  ProofRun r;
  r.type = elementType(litertIoType(plan));
  // A first build, never capped, as the accuracy graphs are.
  xpupeak::MlBuild build({"arithmetic", label, key}, xpupeak::MlBuildPlan::first(0.0));
  auto bytes = sh.conv3x3 ? litertProofConvModel(plan, kMap, sh.depth, sh.cols, 3, sh.stride, w)
                          : litertProofMatMulModel(plan, sh.rows, sh.depth, sh.cols, w, form.conv1x1);
  build.run([&] {
    r.session = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(plan, form), r.why);
    return r.session != nullptr;
  });
  r.buildS = build.us() / 1.0e6;
  if (r.session && !r.session->onDevice())
  {
    r.why = r.session->offDevice();
    r.session.reset();
  }
  return r;
}

// Run it once over the input `writeA` fills, whose element type it is given;
// false, with no product, where that failed.
template <class WriteA>
bool askProof(ProofRun &r, const ProbeShape &sh, WriteA writeA)
{
  r.y.clear();
  if (!r.session)
    return false;
  LitertSession &s = *r.session;
  std::vector<uint8_t> x(xpupeak::proofBytes(r.type, (uint64_t)(sh.rows * sh.depth)), 0);
  writeA(x.data(), r.type);
  std::string unmarked;
  (void)s.fillOutput(0, kUnwritten, unmarked);
  if (!s.writeInput(0, x.data(), x.size(), r.why) || !s.run(r.why) || !s.outputBytes(0, r.y, r.why))
  {
    r.y.clear();
    return false;
  }
  if (r.y.size() != xpupeak::proofBytes(r.type, (uint64_t)(sh.outRows * sh.cols)))
  {
    r.y.clear();
    r.why = "unexpected output size";
    return false;
  }
  r.runMs = s.firstRunUs / 1.0e3;
  return true;
}

xpupeak::ProductView productOf(const ProofRun &r, const ProbeShape &sh)
{
  return xpupeak::ProductView::rowMajor(r.y.data(), r.type, sh.outRows, sh.cols);
}

std::string probeKey(const LitertPlan &plan, const LitertForm &form, const ProbeShape &sh)
{
  std::string s = sh.conv3x3 ? "conv3x3s" + std::to_string(sh.stride) + " " + std::to_string(sh.depth) + " to " +
                                   std::to_string(sh.cols) + " channels over " + std::to_string(kMap) + "x" +
                                   std::to_string(kMap)
                             : std::to_string(sh.rows) + "x" + std::to_string(sh.depth) + "x" +
                                   std::to_string(sh.cols) + (form.conv1x1 ? " conv1x1" : " FULLY_CONNECTED");
  return s + litertGpuFormWords(plan, form) + (form.floatIo ? " with float inputs and outputs" : "");
}

void logProof(const litert_device_info_t &dev, const std::string &label, const std::string &key, const ProofRun &r,
              const std::string &verdict)
{
  XPUPEAK_VLOG("arithmetic[%s/%s]: %s: %s (built in %.2f s, ran in %.1f ms)\n", dev.displayName.c_str(),
               label.c_str(), key.c_str(), verdict.c_str(), r.buildS, r.runMs);
}

// The codes a format multiplies if it multiplies integers; false for a float
// format.
bool cancelSpecFor(LitertFormat f, const LitertPlan &plan, xpupeak::CancelSpec &s)
{
  s.quantizedOut = plan.integerOps;
  switch (f)
  {
  case LitertFormat::Int8Qdq:
  case LitertFormat::Int8Weight:
    return true;
  case LitertFormat::Int16x8:
    s.act = DType::Int16;
    return true;
  case LitertFormat::Int4Weight:
    s.weight = DType::Int4;
    s.block = plan.weightBlock;
    s.scaleType = DType::Fp16;   // the block scales' type
    return true;
  default:
    return false;
  }
}

xpupeak::ArithProof measureProof(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                 const LitertPlan &plan, const LitertForm &form, const ProbeShape &sh)
{
  using xpupeak::Probe;
  xpupeak::CancelSpec spec;
  if (!cancelSpecFor(f, plan, spec))
    return xpupeak::unproven(Probe::Cancel, "a float format claims no integer arithmetic");
  if (!plan.applies)
    return xpupeak::unproven(Probe::Cancel, plan.whyNot);
  spec.rows = sh.rows;
  spec.depth = sh.depth;
  spec.cols = sh.cols;
  spec.taps = sh.taps;
  const xpupeak::CancelProbe p(spec);
  if (!p.invalid().empty())
    return xpupeak::unproven(Probe::Cancel, p.invalid());

  LitertProofWeights w;
  w.actScale = p.actScale();
  w.weightScale = p.weightScale();
  w.outScale = p.outScale();
  w.bytes.assign(xpupeak::proofBytes(spec.weight, (uint64_t)(sh.cols * sh.taps * sh.depth)), '\0');
  p.writeB(&w.bytes[0], spec.weight, (size_t)(sh.taps * sh.depth), 1, (size_t)sh.depth);
  const std::string label = litertFormatLabel(f), key = probeKey(plan, form, sh);
  ProofRun r = buildProof(rt, dev, plan, form, label, key, sh, w);
  const xpupeak::ArithProof v = askProof(r, sh, [&](void *x, DType t) { p.writeA(x, t, (size_t)sh.depth, 1); })
                                    ? p.judge(productOf(r, sh))
                                    : xpupeak::unproven(Probe::Cancel, r.why);
  logProof(dev, label, key, r, xpupeak::proofSummary(v));
  return v;
}

// A 3x3 carries the operand in its centre weight, with zeros around it: every
// position of the map holds the same values, so neither the stride nor the
// padding changes what an output sums.
xpupeak::TotalProof measureTotal(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                 const LitertPlan &plan, const LitertForm &form, const ProbeShape &sh)
{
  xpupeak::AbsorbSpec spec;
  if (litertWeightOnly(plan))
  {
    spec.act = litertActivationType(plan);
    spec.weight = elementType(plan.weight);
  }
  else if (litertHalfType(f, spec.act))
    spec.weight = spec.act;
  else
    return xpupeak::unknownTotal("only a 16-bit float or weight-only format is asked for its running total");
  if (!plan.applies)
    return xpupeak::unknownTotal(plan.whyNot);
  spec.rows = sh.rows;
  spec.depth = sh.depth;
  spec.cols = sh.cols;
  spec.total = kTotal;
  const xpupeak::AbsorbProbe p(spec);
  if (!p.invalid().empty())
    return xpupeak::unknownTotal(p.invalid());

  LitertProofWeights w;
  w.bytes.assign(xpupeak::proofBytes(spec.weight, (uint64_t)(sh.cols * sh.taps * sh.depth)), '\0');
  p.writeB(&w.bytes[xpupeak::proofBytes(spec.weight, (uint64_t)(sh.taps / 2 * sh.depth))], spec.weight,
           (size_t)(sh.taps * sh.depth), 1);
  const std::string label = litertFormatLabel(f), key = probeKey(plan, form, sh);
  ProofRun r = buildProof(rt, dev, plan, form, label, key, sh, w);
  const xpupeak::TotalProof v = askProof(r, sh, [&](void *x, DType t) { p.writeA(x, t, (size_t)sh.depth, 1); })
                                    ? p.judge(productOf(r, sh))
                                    : xpupeak::unknownTotal(r.why);
  logProof(dev, label, key, r, xpupeak::proofSummary(v));
  return v;
}

} // namespace

const xpupeak::ArithProof &LitertPeak::proof(const LitertRuntime &rt, const litert_device_info_t &dev,
                                             LitertFormat f, const LitertForm &form, int64_t kernel, int64_t stride)
{
  const LitertPlan base = litertPlanFor(f, dev.accel);
  LitertForm k = litertDistinctForm(base, form);
  k.conv1x1 = k.conv1x1 && kernel == 1;
  const auto at = proofs_.try_emplace(std::make_tuple(formKey(dev, f, k), kernel, stride));
  if (at.second)
  {
    auto ask = [&](int64_t depth) {
      return measureProof(rt, dev, f, litertFormPlan(base, k), k, ProbeShape(kernel, stride, depth));
    };
    // A 3x3's depth is its channels', the rows' own.
    at.first->second = kernel == 1 ? xpupeak::proveByDepth(ask) : ask(0);
  }
  return at.first->second;
}

const xpupeak::TotalProof &LitertPeak::runningTotal(const LitertRuntime &rt, const litert_device_info_t &dev,
                                                    LitertFormat f, const LitertForm &form, int64_t kernel,
                                                    int64_t stride)
{
  const LitertPlan base = litertPlanFor(f, dev.accel);
  LitertForm k = litertDistinctForm(base, form);
  k.conv1x1 = k.conv1x1 && kernel == 1;
  const auto at = totals_.try_emplace(std::make_tuple(formKey(dev, f, k), kernel, stride));
  if (at.second)
  {
    auto ask = [&](int64_t depth) {
      return measureTotal(rt, dev, f, litertFormPlan(base, k), k, ProbeShape(kernel, stride, depth));
    };
    at.first->second = kernel == 1 ? xpupeak::totalByDepth(ask) : ask(0);
  }
  return at.first->second;
}

xpupeak::MultiplyShown LitertPeak::weightOnlyKernel(const LitertRuntime &rt, const litert_device_info_t &dev,
                                                    LitertFormat f, const LitertForm &form)
{
  const xpupeak::ArithProof &p = proof(rt, dev, f, form);
  if (p.proven() || p.refuted())
    return xpupeak::multiplyByProof(p);
  return xpupeak::multiplyByError(answerCheck(rt, dev, f, form), answerCheck(rt, dev, LitertFormat::Fp16, form));
}

std::string LitertPeak::unprovenAnswer(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                       const LitertForm &form, int64_t kernel, int64_t stride, int64_t depth)
{
  if (litertPlanFor(f, dev.accel).integerOps)
    return xpupeak::unprovenReason(proof(rt, dev, f, form, kernel, stride), kWho,
                                   f == LitertFormat::Int16x8 ? "int16x8" : "int8", depth);
  DType t;
  if (dev.accel != LitertAccel::Cpu || !litertHalfType(f, t) || !xpupeak::cpuLacksArithmetic(t))
    return std::string();
  // A runtime that refused the format multiplied it in nothing: its refusal
  // is the reason then.
  LitertForm asked = form;
  asked.conv1x1 = form.conv1x1 || kernel != 1;   // a convolution's answer is checked as the 1x1
  const AnswerCheck &c = answerCheck(rt, dev, f, asked);
  return c.ppm < 0.0 && !c.wrong() ? c.error : xpupeak::cpuLacksReason(t);
}

bool LitertPeak::acc32IsFp16(const LitertRuntime &rt, const litert_device_info_t &dev,
                             const std::vector<LitertForm> &forms)
{
  if (dev.accel != LitertAccel::Gpu)
    return true;
  for (const LitertForm &form : forms)
  {
    const xpupeak::TotalProof &a = runningTotal(rt, dev, LitertFormat::Fp16, form);
    const xpupeak::TotalProof &b = runningTotal(rt, dev, LitertFormat::Fp16Acc32, form);
    if (a.total == xpupeak::Total::Unknown || b.total == xpupeak::Total::Unknown || a.narrow() != b.narrow())
      return false;
  }
  XPUPEAK_VLOG("arithmetic[%s/fp16_acc32]: both fp16 policies add products up in the same type here, so fp16's row "
               "is this one's too\n",
               dev.displayName.c_str());
  return true;
}

#endif // ENABLE_LITERT
