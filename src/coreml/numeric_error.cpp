#ifdef ENABLE_COREML

// coreml-numeric-error: what each weight format's speed row costs in
// accuracy, on this compute unit.
//
// A rate without its accuracy is half a number: int8 is fast because it
// discarded precision, and the speed row cannot say how much.  Each format
// is therefore also measured as relative RMS error against a reference
// built from *the same values the device saw* -- the stored codes widened,
// not the fp32 originals they were rounded from -- multiplied in double
// precision on the host.  The operand rounding is then identical on both
// sides and cancels, and what each row reports is the arithmetic plus the
// width the answer was kept in: the part that belongs to the compute unit.
//
// The fp16 row reads what its running total costs, and is named for the type
// that total is kept in, as the rate rows are (`acc`, proof.cpp): on an M1
// Pro the CPU's 16-bit one reads some sixteen times the error of the GPU's
// and the Neural Engine's.  So are the weight-only rows, each for its own
// graph's total, as the block's prompts are (nameWeightOnly,
// include/common/ml_block.h).  The int8_qdq row stays on a unit that has no
// int8 gemm row, because its answer was not int8 arithmetic: it says what
// the format costs there.
//
// Every measurement here is also the answer check the rate rows ask before
// they publish (CoreMLPeak::answerCheck, include/common/answer_check.h), in
// each weight layout, and for the convolution rows the fp16 and fp32
// products written as a 1x1 convolution.  A wrong answer keeps its layout
// out of the rate rows' races, withholds them where no layout answers
// right, and files this row as an Error carrying its figure.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/reading_id.h>

// The reference GEMM runs on Accelerate; the macro selects its current CBLAS
// interface rather than the deprecated one.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace
{

// Fixed size on every device: the error depends on the accumulation depth
// K, so it has to be the same K everywhere or the rows are not comparable.
constexpr int64_t kDim = 1024;

// What each weight layout gets to show its speed in: a few hundred
// multiplies, enough to tell a slow kernel from a fast one.
constexpr unsigned int kRaceBudgetUs = 200000;

// How this backend's answer checks name things (include/common/answer_check.h).
const xpupeak::AnswerWords kWords = {"this compute unit's", "numeric-error", "the host's reference",
                                     "the host's double-precision reference"};

struct Variant
{
  CoremlWeight w;
  const char *note;
  // A second form of the same format, which the row races against the
  // first, or `w` itself; its sentence, and what each form is called.
  CoremlWeight other = w;
  const char *otherNote = nullptr;
  const char *name = nullptr, *otherName = nullptr;
};

// One row per format a rate row reports: gemm's data types, then the
// transformer block's stored widths.  The weight formats read against fp16:
// the reference shares their codes, so what separates a row from fp16 is
// the decompression (dequantizedTo, in coreml_model.cpp), and the exact
// table lookup should match it.  Sixteen levels are four bits a weight
// whether a block scale or a table finds them, so int4_weight's two forms
// are one row (include/common/reading_id.h).
const Variant kVariants[] = {
    {CoremlWeight::Fp16, "fp16 operands."},
    {CoremlWeight::Fp32, "Full 32-bit precision; far above zero means the unit substituted a narrower type."},
    {CoremlWeight::Bf16, "bf16 operands."},
    {CoremlWeight::Int8Qdq, "int8 activations and weights; keeping the answer in int8 costs about 9000 ppm."},
    {CoremlWeight::Int8Channel, "8-bit weights, one scale per output column, against 16-bit activations."},
    {CoremlWeight::Int4Block, "4-bit weights in blocks of 32 against 16-bit activations.",
     CoremlWeight::Int4Lut, "4-bit indices into a 16-entry table against 16-bit activations.", "blocked", "table"},
};

// What a check's read layout took to multiply once and to build
// (measureMatMul), per run, unit and format: what a row with two forms races
// them on, by the layouts' rule (CoremlLayoutRace).
struct ReadTiming
{
  double rate = 0.0, buildUs = 0.0;
};
std::map<std::tuple<const void *, int, int, int>, ReadTiming> g_readTiming;

// The reference: A[M, K] * B[K, N] in double, on the host.
void referenceGemm(const std::vector<double> &a, const std::vector<double> &b, int64_t M, int64_t K,
                   int64_t N, std::vector<double> &ref)
{
  ref.assign((size_t)(M * N), 0.0);
  // The current CBLAS entry point is iOS 16.4 / macOS 13.3; the backend
  // itself needs 17.4 / 14.4, so the fallback is never taken and exists to
  // keep the availability check honest.
  if (__builtin_available(macOS 13.3, iOS 16.4, *))
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)M, (int)N, (int)K, 1.0, a.data(), (int)K,
                b.data(), (int)N, 0.0, ref.data(), (int)N);
  else
    for (int64_t i = 0; i < M; i++)
      for (int64_t k = 0; k < K; k++)
      {
        const double aik = a[(size_t)(i * K + k)];
        for (int64_t j = 0; j < N; j++)
          ref[(size_t)(i * N + j)] += aik * b[(size_t)(k * N + j)];
      }
}

// A session's answer, read back as floats: `dtype` is the output's (fp16 or
// fp32).  Empty with `error` set when it cannot be read.
std::vector<float> readAnswer(CoremlSession &s, int dtype, std::string &error)
{
  std::vector<uint8_t> raw;
  std::vector<float> got;
  if (!s.outputBytes("y", raw, error))
    return got;
  const size_t es = dtype == CML_FP32 ? 4 : 2;
  if (raw.size() != (size_t)kDim * kDim * es)
  {
    error = "unexpected output size";
    return got;
  }
  got.resize((size_t)kDim * kDim);
  for (size_t i = 0; i < got.size(); i++)
  {
    if (es == 4)
      std::memcpy(&got[i], raw.data() + i * 4, 4);
    else
    {
      uint16_t h;
      std::memcpy(&h, raw.data() + i * 2, 2);
      got[i] = xpupeak::halfToFloat(h);
    }
  }
  return got;
}

// The activations the device sees, widened: the input's own width, and for
// the quantized-activation format the codes it quantizes them to.
std::vector<double> widenInput(const std::string &xRaw, int ioDtype, CoremlWeight w)
{
  std::vector<double> a((size_t)kDim * kDim);
  for (int64_t i = 0; i < kDim * kDim; i++)
  {
    float f;
    if (ioDtype == CML_FP32)
      std::memcpy(&f, xRaw.data() + i * 4, 4);
    else
    {
      uint16_t h;
      std::memcpy(&h, xRaw.data() + i * 2, 2);
      f = xpupeak::halfToFloat(h);
    }
    if (w == CoremlWeight::Int8Qdq)
    {
      // The device quantizes the activations before multiplying; the
      // reference multiplies what comes back from that, so the operand
      // rounding cancels here as it does for the weights.
      const float scale = xpupeak::halfToFloat(xpupeak::floatToHalf(coremlQdqActScale(1.0f)));
      int q = (int)std::lround(f / scale);
      q = std::max(-128, std::min(127, q));
      f = scale * (float)q;
    }
    a[(size_t)i] = f;
  }
  return a;
}

// The format's matmul in both weight layouts, each timed (the accuracy row
// reads the faster) and each answer measured.
void measureMatMul(const coreml_device_info_t &dev, CoremlWeight w, unsigned warmup,
                   CoreMLPeak::AnswerCheck &c, ReadTiming &timing)
{
  const int spec = coremlSpecVersion();
  const char *label = coremlWeightLabel(w);
  const int act = coremlActDtype(w);
  const int ioDtype = (act == CML_BF16) ? CML_FP16 : act;

  if (coremlSpecForWeight(w) > spec)
  {
    for (xpupeak::AnswerCheck &l : c.layout)
    {
      l.status = ResultStatus::Unsupported;
      l.error = "needs " + coremlOsForSpec(coremlSpecForWeight(w)) + " (model specification " +
                std::to_string(coremlSpecForWeight(w)) + "); this OS accepts " + std::to_string(spec);
    }
    return;
  }

  // The activations: the same generator as the speed rows, rounded to the
  // width the model takes them in, which is the width the device sees.
  const std::string xRaw = coremlFillFloats(ioDtype, kDim * kDim, 0x243f6a88u);

  // The weights stored both ways, each timed: the speed rows race the two
  // layouts (CoremlLayoutRace), and a layout can change the kernel and with
  // it the arithmetic -- the M1 Pro's CPU multiplies blockwise int4 stored
  // [in, out] in a slow kernel accumulating in fp32 (272 ppm), and stored
  // [out, in], seven times faster, in the fp16 one its other rows read
  // (3218).
  std::vector<float> weights;   // exactly what the device multiplies, either way
  std::unique_ptr<CoremlSession> sess[2];
  double rate[2] = {0.0, 0.0}, createUs[2] = {0.0, 0.0};
  for (int t = 0; t < 2; t++)
  {
    xpupeak::AnswerCheck &l = c.layout[t];
    l.status = ResultStatus::Unsupported;
    std::string err;
    // An accuracy graph: a first build, never capped.
    xpupeak::MlBuild build({"numeric-error", label, std::string("matmul ") + coremlLayoutName(t)},
                           xpupeak::MlBuildPlan::first(0.0));
    const CoremlProgram prog = coremlPlainMatMulModel(spec, kDim, kDim, kDim, w, &weights, t);
    std::unique_ptr<CoremlSession> s;
    build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
    if (!s)
    {
      l.error = err;
      continue;
    }
    if (!s->onDevice())
    {
      l.error = coremlOffDeviceReason(dev, *s);
      continue;
    }
    void *xp = s->bindInput("x", ioDtype, {kDim, kDim}, xRaw.size(), err);
    if (!xp)
    {
      l.error = err;
      l.status = ResultStatus::Error;
      continue;
    }
    std::memcpy(xp, xRaw.data(), xRaw.size());
    const auto m = coremlMeasure(*s, warmup, kRaceBudgetUs, false, 0);
    if (m.meanUs <= 0.0)
    {
      l.error = m.error;
      l.status = m.status;
      continue;
    }
    l.status = ResultStatus::Ok;
    rate[t] = 1.0 / m.meanUs;
    createUs[t] = coremlCreateUs(*s);
    XPUPEAK_VLOG("numeric-error[%s/%s]: %s %.1f us per multiply, create %.2f s\n",
                 dev.displayName.c_str(), label, coremlLayoutName(t), m.meanUs, createUs[t] / 1.0e6);
    sess[t] = std::move(s);
  }
  if (!sess[0] && !sess[1])
    return;
  const bool both = sess[0] && sess[1];
  const bool faster = both ? CoremlLayoutRace::pick(rate, createUs) : (bool)sess[1];

  // Each answer against one reference: A[M,K] * W[K,N] in double, on the
  // host, from the values both layouts multiply.
  const std::vector<double> a = widenInput(xRaw, ioDtype, w);
  const std::vector<double> b(weights.begin(), weights.end());
  std::vector<double> ref;
  referenceGemm(a, b, kDim, kDim, kDim, ref);
  for (int t = 0; t < 2; t++)
  {
    if (!sess[t])
      continue;
    xpupeak::AnswerCheck &l = c.layout[t];
    std::string err;
    std::vector<float> got;
    if (sess[t]->run(err))
      got = readAnswer(*sess[t], act, err);
    sess[t].reset();
    if (got.empty())
    {
      l.status = ResultStatus::Error;
      l.error = err;
      continue;
    }
    xpupeak::judgeAnswer(l, got.data(), ref.data(), got.size(), kWords);
    if (l.ppm >= 0.0)
      XPUPEAK_VLOG("numeric-error[%s/%s]: %s %.2f ppm%s\n", dev.displayName.c_str(), label,
                   coremlLayoutName(t), l.ppm, l.wrong() ? ", a wrong answer" : "");
  }

  // The row reads the faster layout of those that answer right; with none
  // right, the faster of those measured, whose wrong answer it reports.
  auto measured = [&](int t) { return c.layout[t].ppm >= 0.0 || c.layout[t].nonFinite; };
  auto right = [&](int t) { return measured(t) && !c.layout[t].wrong(); };
  const int fast = faster ? 1 : 0, slow = 1 - fast;
  c.read = right(fast) ? fast : right(slow) ? slow : measured(fast) ? fast : measured(slow) ? slow : fast;
  timing = {rate[c.read], createUs[c.read]};
  const int other = 1 - c.read;
  const std::string otherName = coremlLayoutName(other);
  const std::string leftOut = " answered wrong, so the rate rows leave it out.";
  c.note = std::string("  Weights stored ") + coremlLayoutName(c.read);
  if (!both)
    c.note += "; this compute unit did not take " + otherName + ".";
  else if (c.read == fast)
    c.note += right(c.read) && c.layout[other].wrong() ? ", the faster order; " + otherName + leftOut
                                                       : ", the faster order.";
  else
    c.note += "; " + otherName + ", the faster order," +
              (c.layout[other].wrong() ? leftOut : std::string(" could not be read."));
}

// The format's product written as a 1x1 convolution, which the convolution
// rows ask: one layout, untimed.
void measureConv1x1(const coreml_device_info_t &dev, CoremlWeight w, unsigned warmup,
                    CoreMLPeak::AnswerCheck &c)
{
  const int spec = coremlSpecVersion();
  const int dtype = coremlActDtype(w);
  xpupeak::AnswerCheck &l = c.layout[0];
  l.status = ResultStatus::Unsupported;
  std::vector<float> weights;
  std::string err;
  // An accuracy graph: a first build, never capped.
  xpupeak::MlBuild build({"numeric-error", coremlWeightLabel(w), "conv1x1"}, xpupeak::MlBuildPlan::first(0.0));
  const CoremlProgram prog = coremlPlainConv1x1Model(spec, kDim, kDim, kDim, dtype, &weights);
  std::unique_ptr<CoremlSession> s;
  build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!s)
  {
    l.error = err;
    return;
  }
  if (!s->onDevice())
  {
    l.error = coremlOffDeviceReason(dev, *s);
    return;
  }
  c.read = 0;
  const std::string xRaw = coremlFillFloats(dtype, kDim * kDim, 0x243f6a88u);
  void *xp = s->bindInput("x", dtype, {1, kDim, 32, 32}, xRaw.size(), err);
  std::vector<float> got;
  if (xp)
  {
    std::memcpy(xp, xRaw.data(), xRaw.size());
    if (s->timeRuns(1 + warmup, err) > 0.0)
      got = readAnswer(*s, dtype, err);
  }
  s.reset();
  if (got.empty())
  {
    l.status = ResultStatus::Error;
    l.error = err;
    return;
  }
  // y[n][p] = sum_k W[n][k] x[k][p]: the weights [N, K] times the
  // activations as [K, H * W].
  const std::vector<double> a = widenInput(xRaw, dtype, w);
  const std::vector<double> b(weights.begin(), weights.end());
  std::vector<double> ref;
  referenceGemm(b, a, kDim, kDim, kDim, ref);
  xpupeak::judgeAnswer(l, got.data(), ref.data(), got.size(), kWords);
  if (l.ppm >= 0.0)
    XPUPEAK_VLOG("numeric-error[%s/%s as a 1x1 convolution]: %.2f ppm%s\n", dev.displayName.c_str(),
                 coremlWeightLabel(w), l.ppm, l.wrong() ? ", a wrong answer" : "");
}

} // namespace

const CoreMLPeak::AnswerCheck &CoreMLPeak::answerCheck(const coreml_device_info_t &dev, CoremlWeight w,
                                                       bool conv1x1)
{
  const auto key = std::make_tuple((int)dev.kind, dev.gpuIndex, (int)w, conv1x1);
  auto found = answerChecks_.find(key);
  if (found != answerChecks_.end())
    return found->second;
  AnswerCheck &c = answerChecks_[key];
  if (conv1x1)
    measureConv1x1(dev, w, warmupCount, c);
  else
    measureMatMul(dev, w, warmupCount, c, g_readTiming[std::make_tuple((const void *)this, (int)dev.kind,
                                                                      dev.gpuIndex, (int)w)]);
  return c;
}

std::string CoreMLPeak::wrongAnswer(const coreml_device_info_t &dev, CoremlWeight w, bool transposed,
                                    bool conv1x1)
{
  const AnswerCheck &c = answerCheck(dev, w, conv1x1);
  const std::string what = std::string(coremlWeightLabel(w)) +
                           (conv1x1 ? " written as a 1x1 convolution"
                                    : std::string(" stored ") + coremlLayoutName(transposed));
  return xpupeak::wrongAnswerReason(c.layout[conv1x1 ? 0 : (int)transposed], kWords, what);
}

int CoreMLPeak::runNumericError(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  (void)cfg;

  logger::TestSpec testSpec{"ppm",
      "How far each weight format's answer on a 1024-cubed matmul drifts from a "
      "double-precision reference, in parts per million.  The reference "
      "multiplies the exact values this compute unit was given, so only the "
      "arithmetic and the width the answer was kept in remain.",
      TestShape::Heterogeneous, "weight format"};
  // Revision 2 (3.0.1): the answer read is the faster weight layout's
  // (CoremlLayoutRace), where 3.0.0 read one layout per unit -- the M1 Pro
  // CPU's int4_weight went from 272 ppm to 3218, its fast kernel
  // accumulating in fp16.
  // Revision 3 (4.0.0): fp16 operands under 2^-14 are subnormals rather than
  // zero, and fp8 rounds to nearest even (include/common/float_formats.h):
  // the M1 Pro's figures moved by 0.01 ppm.
  testSpec.revision = 3;
  auto test = currentDeviceScope->beginTest(testSpec);

  for (const Variant &v : kVariants)
  {
    if (xpupeak::cancelRequested())
      break;
    // The form the row reads, where it has two: of those that answer right,
    // the faster by the layouts' rule (CoremlLayoutRace); with neither
    // right, the first that answered; with neither answering, the first.
    const CoremlWeight forms[2] = {v.w, v.other};
    const bool raced = v.other != v.w;
    auto readOf = [&](int i) -> const xpupeak::AnswerCheck * {
      const AnswerCheck &c = answerCheck(dev, forms[i]);
      return c.read < 0 ? nullptr : &c.layout[c.read];
    };
    auto right = [&](int i) {
      const xpupeak::AnswerCheck *l = readOf(i);
      return l && l->ppm >= 0.0 && !l->wrong();
    };
    auto answered = [&](int i) {
      const xpupeak::AnswerCheck *l = readOf(i);
      return l && (l->ppm >= 0.0 || l->nonFinite);
    };
    int f = 0;
    if (raced && right(0) && right(1))
    {
      double rate[2], buildUs[2];
      for (int i = 0; i < 2; i++)
      {
        const ReadTiming &t = g_readTiming[std::make_tuple((const void *)this, (int)dev.kind, dev.gpuIndex,
                                                           (int)forms[i])];
        rate[i] = t.rate;
        buildUs[i] = t.buildUs;
      }
      f = CoremlLayoutRace::pick(rate, buildUs) ? 1 : 0;
    }
    else if (raced)
      f = right(0) ? 0 : right(1) ? 1 : answered(0) ? 0 : answered(1) ? 1 : 0;

    // The gemm row's coordinates and id: the format this accuracy is the
    // price of, in the form read, and for fp16 and the weight-only formats
    // the type the layout read adds its products up in.
    const AnswerCheck &c = answerCheck(dev, forms[f]);
    Dims dims = coremlWeightDims(forms[f]);
    std::string formNote = f == 0 ? v.note : v.otherNote;
    if (forms[f] == CoremlWeight::Fp16 && c.read >= 0)
    {
      const xpupeak::TotalProof &sum = runningTotal(dev, c.read == 1);
      dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(sum, xpupeak::DType::Fp16)});
      formNote = xpupeak::totalClause(sum, "fp16") + ".";
    }
    else if (coremlWeightOnly(forms[f]) && right(f))
      formNote += "  " + xpupeak::nameWeightOnly(weightOnlyKernel(dev, forms[f], c.read == 1), dims,
                                                 xpupeak::DType::Fp16, "The", [&]() -> const xpupeak::TotalProof & {
                                                   return runningTotal(dev, forms[f], c.read == 1);
                                                 });
    const std::string id = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
    if (c.read < 0)
    {
      test.skip(id, c.layout[0].status, c.layout[0].error, formNote.c_str(), dims);
      continue;
    }
    std::string note = formNote + c.note;
    // And what the other form gave, where there is one.
    if (raced)
    {
      const std::string other = std::string(f == 0 ? v.otherName : v.name) + " form";
      const xpupeak::AnswerCheck *ol = readOf(1 - f);
      if (!ol || (ol->ppm < 0.0 && !ol->nonFinite))
        note += "  The " + other + " did not run here.";
      else if (ol->wrong())
        note += "  The " + other + " answered wrong.";
      else
      {
        char fig[32];
        std::snprintf(fig, sizeof fig, "%.0f ppm", ol->ppm);
        note += "  The faster form here; the " + other + " read " + fig + ".";
      }
    }
    const xpupeak::AnswerCheck &r = c.layout[c.read];
    // A wrong answer in every layout measured is no precision figure: the
    // row is an Error carrying it, beside the rate rows it withheld.
    if (r.wrong())
    {
      const xpupeak::AnswerCheck &o = c.layout[1 - c.read];
      const bool otherWrong = o.ppm >= 0.0 || o.nonFinite;
      test.skip(id, ResultStatus::Error,
                xpupeak::wrongAnswerRowReason(
                    r, kWords,
                    otherWrong ? std::string("and stored ") + coremlLayoutName(1 - c.read) +
                                     " it is wrong too, so its rate rows are withheld"
                               : std::string("so its rate rows are withheld")),
                note, dims);
      continue;
    }
    if (r.ppm < 0.0)
    {
      test.skip(id, r.status, r.error, note, dims);
      continue;
    }
    // fp32 the unit multiplied in something narrower takes the dim its rate
    // rows do, so the pair still meets.
    Dims marked = dims;
    if (xpupeak::markFp32Reduced(marked, note, formNote, r, "this compute unit's"))
      test.emit(xpupeak::readingId(marked, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
                (float)r.ppm, note.c_str(), marked);
    else
      test.emit(id, (float)r.ppm, note.c_str(), dims);
  }

  test.end();
  return 0;
}

#endif // ENABLE_COREML
