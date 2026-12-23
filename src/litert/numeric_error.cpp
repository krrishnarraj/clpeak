#ifdef ENABLE_LITERT

// numeric-error: what each format's speed row costs in accuracy, on
// this accelerator.
//
// A rate without its accuracy is half a number: int8 is fast because it
// discarded precision, and the speed row cannot say how much.  Each format
// is therefore also measured as relative RMS error against a reference
// built from *the values the accelerator was handed* -- the activations as
// they went in, the stored weight codes at their exact scaled values --
// multiplied in double precision on the host.  The rounding of the stored
// operands is then identical on both sides and cancels; what a row reports
// is the arithmetic and the width the answer was kept in.
//
// One exception is deliberate.  On the CPU, XNNPACK runs the weight-only
// formats (int8_weight, int4_weight) by quantizing the float activations to
// int8 on the fly, inside the kernel, where no reference can see the codes.
// That rounding is therefore counted for those rows, and it is the right
// thing to count: it is what the format costs on that accelerator.  The
// GPU's row for the same format, whose kernel unpacks the weights to half and
// multiplies in float, reads what its running total costs instead.  Each row
// says which its kernel did (LitertPeak::weightOnlyKernel), and one that
// multiplied in float is named for its total, as the block's prompt is.
//
// The fp32 row doubles as a precision detector: the GPU accelerator computes
// an fp32 graph in fp16 unless told otherwise, and its fp32 row is the check
// that asking worked.  The fp16 rows read what their running total costs, and
// are named for the type it is kept in, as the rate rows are (`acc`,
// proof.cpp).  The int8_qdq row stays on an accelerator that has no int8 rate
// row, because its answer was not int8 arithmetic: it says what the format
// costs there.

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/reading_id.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace
{

// Fixed size on every device: the error depends on the accumulation depth
// K, so it has to be the same K everywhere or the rows are not comparable.
constexpr int64_t kDim = 1024;

struct Variant
{
  LitertFormat f;
  // A sentence; a weight-only format's is finished with the activations' type
  // (litertActivationWords).
  const char *note;
};

// One row per format a rate row reports: gemm's data types, then the
// transformer block's stored widths.
const Variant kVariants[] = {
    {LitertFormat::Fp32, "Full 32-bit precision: hundreds of ppm would mean a narrower type was used."},
    {LitertFormat::Fp16, "fp16 operands."},
    {LitertFormat::Fp16Acc32, "The GPU's fp16 policy with fp32 accumulation."},
    {LitertFormat::Bf16, "bf16 operands."},
    {LitertFormat::Int8Qdq, "int8 activations and weights; keeping the answer in int8 costs about 9000 ppm."},
    {LitertFormat::Int16x8, "int16 activations over int8 weights, the answer kept in int16."},
    {LitertFormat::Int8Weight, "8-bit weights, one scale per output column,"},
    {LitertFormat::Int4Weight, "4-bit weights in blocks of 32"},
};

// (run, accelerator, format) -> the form the format's gemm race won
// (litertNoteRaceWinner): what its accuracy row reads.
std::map<std::tuple<const void *, int, int>, LitertForm> g_raceWinners;

// How this backend's answer checks name things (include/common/ml/answer_check.h).
const xpupeak::AnswerWords kWords = {"this accelerator's", "numeric-error", "the host's reference",
                                     "the host's double-precision reference"};

// y[m][n] = sum_k x[m][k] * w[n][k], in double, across the host's threads.
void referenceGemm(const std::vector<double> &x, const std::vector<float> &w, int64_t M, int64_t K,
                   int64_t N, std::vector<double> &y)
{
  y.assign((size_t)(M * N), 0.0);
  unsigned threads = std::thread::hardware_concurrency();
  if (threads == 0)
    threads = 1;
  threads = std::min<unsigned>(threads, (unsigned)M);
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; t++)
  {
    pool.emplace_back([&, t]() {
      for (int64_t m = t; m < M; m += threads)
      {
        const double *xr = &x[(size_t)(m * K)];
        for (int64_t n = 0; n < N; n++)
        {
          const float *wr = &w[(size_t)(n * K)];
          double acc = 0.0;
          for (int64_t k = 0; k < K; k++)
            acc += xr[k] * (double)wr[k];
          y[(size_t)(m * N + n)] = acc;
        }
      }
    });
  }
  for (auto &th : pool)
    th.join();
}

// The marker every byte of an answer's output is set to before the run.  An
// element still holding it was never written: as int8 it is -128, past the
// 4-sigma code the scales put at 127, and as int16, fp16 and fp32 a value no
// product here can take.  The figure alone cannot say it: any full-range
// int8 output uncorrelated with the product reads near 2.5 million ppm
// against these operands, written or not.
constexpr uint8_t kUnwrittenByte = 0x80;
// A share of the output past this still holding the marker is an answer not
// written, not a coincidence.
constexpr double kUnwrittenShare = 0.5;

// How much of an output still holds the marker, element by element.
double unwrittenShare(const std::vector<uint8_t> &out, size_t elemBytes)
{
  if (out.empty() || elemBytes == 0)
    return -1.0;
  const size_t n = out.size() / elemBytes;
  size_t marked = 0;
  for (size_t e = 0; e < n; e++)
  {
    bool all = true;
    for (size_t b = 0; b < elemBytes && all; b++)
      all = out[e * elemBytes + b] == kUnwrittenByte;
    marked += all;
  }
  return n ? (double)marked / (double)n : -1.0;
}

// An output's elements as the values they stand for: `io` is the type the
// graph returns, `act` the plan's activation type -- an integer answer comes
// back as codes at the output scale, or under floatIo already dequantized.
bool decodeOutput(const std::vector<uint8_t> &out, xpupeak_tflite::TfType io, xpupeak_tflite::TfType act,
                  std::vector<float> &got)
{
  using xpupeak_tflite::TfType;
  switch (io)
  {
  case TfType::F32:
    if (out.size() != got.size() * 4)
      return false;
    std::memcpy(got.data(), out.data(), out.size());
    return true;
  case TfType::F16:
  case TfType::BF16:
    if (out.size() != got.size() * 2)
      return false;
    for (size_t i = 0; i < got.size(); i++)
    {
      uint16_t h;
      std::memcpy(&h, &out[i * 2], 2);
      got[i] = io == TfType::F16 ? xpupeak::halfToFloat(h) : xpupeak::bf16ToFloat(h);
    }
    return true;
  case TfType::I8:
  {
    if (out.size() != got.size())
      return false;
    const float scale = litertOutScale(kDim, 8);
    for (size_t i = 0; i < got.size(); i++)
      got[i] = scale * (float)(int8_t)out[i];
    return true;
  }
  case TfType::I16:
  {
    if (out.size() != got.size() * 2)
      return false;
    const float scale = litertOutScale(kDim, 16);
    for (size_t i = 0; i < got.size(); i++)
    {
      int16_t code;
      std::memcpy(&code, &out[i * 2], 2);
      got[i] = scale * (float)code;
    }
    return true;
  }
  default:
    (void)act;
    return false;
  }
}

// What the marker says of a wrong answer: never written (it survived two
// runs), written only after the run returned (a second run's read was
// right), or neither -- an answer written, and wrong.
enum class Miss { Wrong, Never, Late };
Miss missOf(const LitertPeak::AnswerCheck &c)
{
  if (c.unwritten >= kUnwrittenShare && c.unwrittenRerun >= kUnwrittenShare)
    return Miss::Never;
  if (c.unwritten >= kUnwrittenShare && c.rerunPpm >= 0.0 && c.rerunPpm < xpupeak::kWrongAnswerPpm)
    return Miss::Late;
  return Miss::Wrong;
}

// What the rate rows do without a form whose answer is wrong (gemm.cpp,
// conv.cpp, block.cpp), as the accuracy row says it.
constexpr const char *kRowConsequence =
    "so the rate rows leave this form of the format out, and are withheld where no form of it answers right";

// The reason the accuracy row of a wrong answer is filed under, its figure
// included: what the marker said of it, or what it read.
std::string wrongRowReason(const LitertPeak::AnswerCheck &c)
{
  char pct[32];
  const std::string figure =
      c.ppm >= 0.0 ? " (" + std::to_string((long long)c.ppm) + " ppm against " + kWords.refFull + ")" : "";
  if (missOf(c) == Miss::Never)
  {
    std::snprintf(pct, sizeof pct, "%.0f%%", 100.0 * std::min(c.unwritten, c.unwrittenRerun));
    return "this accelerator never wrote its answer" + figure + ": after two runs, " + pct +
           " of the output still held what XpuPeak wrote there before the first -- a runtime that does not "
           "return the result, not one that loses precision -- " + kRowConsequence;
  }
  if (missOf(c) == Miss::Late)
    return "this accelerator's answer landed only after the run that computed it had returned" + figure +
           ": the output still held what XpuPeak wrote there before the run, and a second run's read was "
           "right -- its timings would not cover the work, " + kRowConsequence;
  return xpupeak::wrongAnswerRowReason(c, kWords, kRowConsequence);
}

// What sets form `a` apart from form `from`, in a note's words: "as a 1x1
// convolution with 8-bit kernels".
std::string formDiff(const LitertForm &a, const LitertForm &from)
{
  std::string s;
  auto add = [&](const char *w) { s += std::string(s.empty() ? "" : " ") + w; };
  if (a.conv1x1 != from.conv1x1)
    add(a.conv1x1 ? "as a 1x1 convolution" : "as FULLY_CONNECTED");
  if (a.gpuInt8Kernels != from.gpuInt8Kernels)
    add(a.gpuInt8Kernels ? "with 8-bit kernels" : "without 8-bit kernels");
  if (a.gpuIrModel != from.gpuIrModel)
    add(a.gpuIrModel ? "through the IrModel pipeline" : "through the GraphFloat32 pipeline");
  return s;
}

// A form, in the words a reason or a note gives it after the format's label.
std::string formWords(const LitertForm &form)
{
  std::string s;
  if (form.conv1x1)
    s += " written as a 1x1 convolution";
  if (form.gpuInt8Kernels)
    s += std::string(s.empty() ? "" : ",") + " with the GPU's 8-bit kernels allowed";
  if (form.floatIo)
    s += std::string(s.empty() ? "" : ",") + " with float inputs and outputs";
  if (form.gpuIrModel)
    s += std::string(s.empty() ? "" : ",") + " through the IrModel pipeline";
  return s;
}

// The activations: the same generator as the speed rows, rounded to the
// width the model takes them in, which is the width the device sees -- an
// integer plan's codes, handed over as codes or, under floatIo, as the
// float values they stand for, which its QUANTIZE maps back exactly.
// `raw` is what the model's input takes, and `a` the values it stands for.
bool makeActivations(const LitertPlan &plan, std::string &raw, std::vector<double> &a)
{
  using xpupeak_tflite::TfType;
  const TfType io = litertIoType(plan);
  const int64_t count = kDim * kDim;
  a.assign((size_t)count, 0.0);
  const int abits = (int)xpupeak_tflite::tfliteElementBits(plan.act);
  switch (plan.act)
  {
  case TfType::F32:
    raw.resize((size_t)count * 4);
    for (int64_t i = 0; i < kDim; i++)
      for (int64_t j = 0; j < kDim; j++)
      {
        float v = litertValueAt(i, j, 0x243f6a88u);
        // The GPU's fp16 policies round every operand to half; done here
        // first, the conversion is exact and the rounding cancels.
        if (plan.halfRounded)
          v = xpupeak::halfToFloat(xpupeak::floatToHalf(v));
        std::memcpy(&raw[(size_t)(i * kDim + j) * 4], &v, 4);
        a[(size_t)(i * kDim + j)] = v;
      }
    break;
  case TfType::F16:
  case TfType::BF16:
    raw.resize((size_t)count * 2);
    for (int64_t i = 0; i < kDim; i++)
      for (int64_t j = 0; j < kDim; j++)
      {
        const float v = litertValueAt(i, j, 0x243f6a88u);
        const uint16_t h = plan.act == TfType::F16 ? xpupeak::floatToHalf(v) : xpupeak::floatToBf16(v);
        std::memcpy(&raw[(size_t)(i * kDim + j) * 2], &h, 2);
        a[(size_t)(i * kDim + j)] = plan.act == TfType::F16 ? xpupeak::halfToFloat(h) : xpupeak::bf16ToFloat(h);
      }
    break;
  case TfType::I8:
  case TfType::I16:
  {
    const float scale = litertActScale(abits);
    const long qmax = (1L << (abits - 1)) - 1;
    const size_t eb = io == TfType::F32 ? 4 : (size_t)(abits / 8);
    raw.resize((size_t)count * eb);
    for (int64_t i = 0; i < kDim; i++)
      for (int64_t j = 0; j < kDim; j++)
      {
        const float v = litertValueAt(i, j, 0x243f6a88u);
        long q = std::lround(v / scale);
        q = std::max(-qmax, std::min(qmax, q));
        char *dst = &raw[(size_t)(i * kDim + j) * eb];
        if (io == TfType::F32)
        {
          const float fv = scale * (float)q;
          std::memcpy(dst, &fv, 4);
        }
        else if (abits == 8)
        {
          const int8_t code = (int8_t)q;
          std::memcpy(dst, &code, 1);
        }
        else
        {
          const int16_t code = (int16_t)q;
          std::memcpy(dst, &code, 2);
        }
        a[(size_t)(i * kDim + j)] = scale * (double)q;
      }
    break;
  }
  default:
    return false;
  }
  return true;
}

// A kernel that declines the type at its first inference ("failed to
// prepare") is a capability, as in every rate row.  The sentence that
// says so is TFLite's, on stderr, and the console capture gets none of
// LiteRT's on Windows: all that is left there is "inference failed:
// LiteRT status 3".  So where the text does not say, this graph in fp32
// does.  The CPU prepares its kernels in the first inference, and the
// two graphs differ in the type alone: if fp32's runs, with elements as
// wide or wider, what failed is the type.  Only on the CPU: a GPU or an
// NPU refuses at compile time, and one that fails a run may be lost.
void judgeRunFailure(LitertPeak &peak, const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                     const std::string &err, LitertPeak::AnswerCheck &c)
{
  c.status = litertFailureStatus(err);
  c.error = err;
  if (c.status != ResultStatus::Error || dev.accel != LitertAccel::Cpu || f == LitertFormat::Fp32)
    return;
  const LitertPeak::AnswerCheck &fp32 = peak.answerCheck(rt, dev, LitertFormat::Fp32);
  if (fp32.status != ResultStatus::Ok || fp32.ppm < 0.0)
    return;
  c.status = ResultStatus::Unsupported;
  c.error = std::string("this LiteRT's CPU kernels take no ") + litertFormatLabel(f) +
            ": the same graph runs in fp32 and not in " + litertFormatLabel(f) + " (" + err + ")";
}

// A wrong answer is run once more and read again, the marker left as the
// first run left it: an answer never written still reads as the marker,
// and one written only after the run returned reads right this time.
void runAgain(LitertSession &s, const LitertPlan &plan, const std::vector<double> &ref, bool marked,
              LitertPeak::AnswerCheck &c)
{
  const xpupeak_tflite::TfType io = litertIoType(plan);
  std::vector<uint8_t> out;
  std::vector<float> got(ref.size());
  std::string err;
  if (!s.run(err) || !s.outputBytes(0, out, err) || !decodeOutput(out, io, plan.act, got))
    return;
  if (marked)
    c.unwrittenRerun = unwrittenShare(out, litertElemBytes(io, 1));
  const double ppm = xpupeak::answerPpm(got.data(), ref.data(), got.size());
  c.rerunPpm = std::isfinite(ppm) ? ppm : -1.0;
}

} // namespace

// Declared where it is called, in gemm.cpp.
void litertNoteRaceWinner(const void *peak, const litert_device_info_t &dev, LitertFormat f,
                          const LitertForm &form);
void litertNoteRaceWinner(const void *peak, const litert_device_info_t &dev, LitertFormat f,
                          const LitertForm &form)
{
  g_raceWinners[std::make_tuple(peak, (int)dev.accel, (int)f)] = form;
}

LitertPeak::FormKey LitertPeak::formKey(const litert_device_info_t &dev, LitertFormat f, const LitertForm &k)
{
  return std::make_tuple((int)dev.accel, (int)f, k.conv1x1, k.gpuInt8Kernels, k.floatIo, k.gpuIrModel);
}

const LitertPeak::AnswerCheck &LitertPeak::answerCheck(const LitertRuntime &rt, const litert_device_info_t &dev,
                                                       LitertFormat f, const LitertForm &form)
{
  const LitertPlan base = litertPlanFor(f, dev.accel);
  const LitertForm k = litertDistinctForm(base, form);
  const FormKey key = formKey(dev, f, k);
  auto found = answerChecks_.find(key);
  if (found != answerChecks_.end())
    return found->second;
  AnswerCheck &c = answerChecks_[key];
  auto refuse = [&](ResultStatus status, const std::string &why) -> const AnswerCheck & {
    c.status = status;
    c.error = why;
    return c;
  };
  if (!base.applies)
    return refuse(ResultStatus::Unsupported, base.whyNot);
  const LitertPlan plan = litertFormPlan(base, k);
  const std::string label = std::string(litertFormatLabel(f)) + formWords(k);

  std::vector<float> weights;   // exactly what the accelerator multiplies
  std::string err;
  // An accuracy graph: a first build, never capped.
  xpupeak::MlBuild build({"numeric-error", label, "check graph"}, xpupeak::MlBuildPlan::first(0.0));
  auto bytes = litertPlainMatMulModel(plan, kDim, kDim, kDim, &weights, 0x85a308d3u, k.conv1x1);
  std::unique_ptr<LitertSession> s;
  build.run(
      [&] { return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(plan, k), err)) != nullptr; });
  if (!s)
    return refuse(ResultStatus::Unsupported, err);
  if (!s->onDevice())
    return refuse(ResultStatus::Unsupported, s->offDevice());

  std::string raw;
  std::vector<double> a;
  if (!makeActivations(plan, raw, a))
    return refuse(ResultStatus::Error, "unexpected activation type");
  // The marker goes in first, so an answer never written reads as one
  // (AnswerCheck::unwritten).  A buffer that cannot be marked leaves the
  // check as it was.
  std::string markErr;
  const bool marked = s->fillOutput(0, kUnwrittenByte, markErr);
  if (!s->writeInput(0, raw.data(), raw.size(), err))
    return refuse(ResultStatus::Error, err);
  if (!s->run(err))
  {
    s.reset();
    judgeRunFailure(*this, rt, dev, f, err, c);
    return c;
  }
  std::vector<uint8_t> out;
  if (!s->outputBytes(0, out, err))
    return refuse(ResultStatus::Error, err);
  const xpupeak_tflite::TfType io = litertIoType(plan);
  if (marked)
    c.unwritten = unwrittenShare(out, litertElemBytes(io, 1));
  std::vector<float> got(a.size());
  if (!decodeOutput(out, io, plan.act, got))
    return refuse(ResultStatus::Error, "unexpected output size");

  std::vector<double> ref;
  referenceGemm(a, weights, kDim, kDim, kDim, ref);
  // The reference multiplies values under 1 in magnitude, in double, so a NaN
  // or an infinity in the figure is the accelerator's; and no sum here can
  // pass 256, which overflows no width a kernel accumulates in.  It is a
  // wrong answer, not lost precision, and wrongAnswer() refuses the format's
  // rates for it as it does for one past the line.
  xpupeak::judgeAnswer(c, got.data(), ref.data(), got.size(), kWords);
  if (c.status != ResultStatus::Ok && !c.nonFinite)
    return c;

  if (c.wrong())
  {
    runAgain(*s, plan, ref, marked, c);
    XPUPEAK_VLOG("numeric-error[%s/%s]: wrong answer, %.0f ppm%s; %.1f%% of the output still held the "
                 "marker after the run, %.1f%% after a second run, which read %.0f ppm\n",
                 dev.displayName.c_str(), label.c_str(), c.ppm, c.nonFinite ? " (NaN or infinity)" : "",
                 100.0 * c.unwritten, 100.0 * c.unwrittenRerun, c.rerunPpm);
  }
  else
    XPUPEAK_VLOG("numeric-error[%s/%s]: %.2f ppm\n", dev.displayName.c_str(), label.c_str(), c.ppm);
  return c;
}

ResultStatus LitertPeak::runFailure(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                    const LitertForm &form, ResultStatus status, std::string &error)
{
  if (status != ResultStatus::Error || dev.accel != LitertAccel::Cpu)
    return status;
  const AnswerCheck &c = answerCheck(rt, dev, f, form);
  if (c.status != ResultStatus::Unsupported)
    return status;
  error = c.error;
  return ResultStatus::Unsupported;
}

// ML Drift builds a quantized model's GPU graph on float staging tensors
// (TFLite's quant_conversion_map_).  The Metal and WebGPU accelerators'
// Invoke dequantizes the int8 inputs into them and quantizes the outputs
// back (DequantizeInputs / QuantizeOutputs); the OpenCL one
// (ml_drift_delegate/delegate/delegate_opencl.cc, LiteRT 2.2.0 and 2.3.0)
// calls neither.  So with int8 inputs and outputs that GPU computes from a
// staging tensor nothing wrote, and the output keeps whatever its buffer
// held.  The one sign LiteRT gives, "Failed to get buffer requirements for
// tensor" for each int8 input and output (compiled_model.cc), Metal prints
// too and answers right, so only the answer decides.  The int8 form is
// checked first everywhere, so a release whose OpenCL Invoke converts gets
// int8 back with no change here.  Not raced: the boundary is a scalar and
// one reduced row, so it moves no rate.
LitertForm LitertPeak::resolveIo(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                 LitertForm form)
{
  const LitertPlan plan = litertPlanFor(f, dev.accel);
  form.floatIo = false;
  if (!plan.applies || litertIoType(litertFormPlan(plan, LitertForm{false, false, true})) == plan.act)
    return form;
  auto right = [](const AnswerCheck &c) { return c.status == ResultStatus::Ok && c.ppm >= 0.0 && !c.wrong(); };
  if (right(answerCheck(rt, dev, f, form)))
    return form;
  LitertForm floated = form;
  floated.floatIo = true;
  if (right(answerCheck(rt, dev, f, floated)))
    return floated;
  return form;
}

std::string LitertPeak::wrongAnswer(const LitertRuntime &rt, const litert_device_info_t &dev, LitertFormat f,
                                    const LitertForm &form)
{
  const AnswerCheck &c = answerCheck(rt, dev, f, form);
  if (!c.wrong())
    return std::string();
  const std::string what = std::string(litertFormatLabel(f)) + formWords(form);
  char pct[32];
  // The marker XpuPeak wrote before the run said where the answer went.
  if (missOf(c) == Miss::Never)
  {
    std::snprintf(pct, sizeof pct, "%.0f%%", 100.0 * std::min(c.unwritten, c.unwrittenRerun));
    return "this accelerator never wrote its answer for " + what + ": after two runs, " + pct +
           " of the output still held what XpuPeak wrote there before the first -- a runtime that does "
           "not return the result, not one that loses precision -- so its rate is not reported";
  }
  if (missOf(c) == Miss::Late)
    return "this accelerator's answer for " + what + " landed only after the run that computed it had "
           "returned: the output still held what XpuPeak wrote there before the run, and a second run's "
           "read was right -- its timings would not cover the work, so its rate is not reported";
  return xpupeak::wrongAnswerReason(c, kWords, what);
}

int LitertPeak::runNumericError(const LitertRuntime &rt, const litert_device_info_t &dev,
                                benchmark_config_t &cfg)
{
  (void)cfg;

  logger::TestSpec testSpec{"ppm",
      "How far each format's answer on a 1024-cubed matmul drifts from a "
      "double-precision reference, in parts per million.  The reference "
      "multiplies the exact values this accelerator was given, so only the "
      "arithmetic and the width the answer was kept in remain.",
      TestShape::Heterogeneous, "model format"};
  auto test = currentDeviceScope->beginTest(testSpec);

  // What another form of the same product read, for the clause that quotes
  // it: its figure, or why it has none.
  auto reading = [&](LitertFormat f, const LitertForm &form) -> std::string {
    const AnswerCheck &c = answerCheck(rt, dev, f, form);
    if (c.wrong() && missOf(c) == Miss::Never)
      return "no answer";
    if (c.wrong() && missOf(c) == Miss::Late)
      return "a late answer";
    if (c.wrong())
      return "a wrong answer";
    if (c.ppm < 0.0)
      return "nothing";
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.0f ppm", c.ppm);
    return buf;
  };

  for (const Variant &v : kVariants)
  {
    if (xpupeak::cancelRequested())
      break;
    const LitertPlan plan = litertPlanFor(v.f, dev.accel);
    // As in gemm.cpp: where fp32 accumulation is no choice, it has no row of
    // its own beside fp16's.
    if (v.f == LitertFormat::Fp16Acc32 && acc32IsFp16(rt, dev, litertWithPipelines({LitertForm()}, plan)))
      continue;
    // The row reads the form the format's rate row raced fastest in this
    // run (gemm.cpp), or with no race to go by, FULLY_CONNECTED with the
    // GPU's 8-bit kernels disallowed -- either in the inputs and outputs the
    // format answers right with (resolveIo).
    LitertForm asked;
    auto won = g_raceWinners.find(std::make_tuple((const void *)this, (int)dev.accel, (int)v.f));
    if (won != g_raceWinners.end())
      asked = won->second;
    asked.floatIo = false;
    const LitertForm form = resolveIo(rt, dev, v.f, asked);
    const AnswerCheck &c = answerCheck(rt, dev, v.f, form);
    // The gemm row's coordinates and id: the format this accuracy is the
    // price of, and for a 16-bit float the type the form read adds its
    // products up in.
    Dims dims = litertFormatDims(v.f, plan);
    std::string note = v.note;
    const bool weightOnly = litertWeightOnly(plan);
    if (weightOnly)
      note += std::string(" against ") + litertActivationWords(plan) + " activations.";
    if (c.ppm >= 0.0 && !c.wrong())   // a wrong answer shows nothing of its kernel either
    {
      if (weightOnly)
        note += "  " + xpupeak::nameWeightOnly(weightOnlyKernel(rt, dev, v.f, form), dims, litertActivationType(plan),
                                               "The", [&]() -> const xpupeak::TotalProof & {
                                                 return runningTotal(rt, dev, v.f, form);
                                               });
      else
        note = litertNameTotal(v.f, runningTotal(rt, dev, v.f, form), dims, note);
    }
    const std::string id = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
    if (c.ppm < 0.0 && !c.wrong())
    {
      test.skip(id, c.status, c.error, note, dims);
      continue;
    }
    // Where gemm races int8's layer spelling, the one read, in the words
    // gemm's row gives the winner.
    if (v.f == LitertFormat::Int8Qdq)
      dims.set({xpupeak::Dim::Form, form.conv1x1 ? "conv1x1" : "matmul"});
    // One sentence after the format's: the form read where gemm's race
    // picked another than the first; an integer format the accelerator
    // answered only with float inputs and outputs, and what its own int8 or
    // int16 ones gave; then the other forms the rate rows race -- int8's
    // layers as 1x1 convolutions (gemm.cpp), and on the GPU its 8-bit
    // kernels and its IrModel pipeline.
    auto same = [](const LitertForm &a, const LitertForm &b) {
      return a.conv1x1 == b.conv1x1 && a.gpuInt8Kernels == b.gpuInt8Kernels && a.gpuIrModel == b.gpuIrModel;
    };
    std::vector<std::string> parts;
    if (won != g_raceWinners.end() && !same(form, LitertForm()))
      parts.push_back(formDiff(form, LitertForm()) + ", the form gemm ran fastest");
    if (form.floatIo)
    {
      LitertForm own = form;
      own.floatIo = false;
      parts.push_back("float inputs and outputs, as " +
                      std::string(plan.act == xpupeak_tflite::TfType::I16 ? "int16" : "int8") + " ones gave " +
                      reading(v.f, own));
    }
    const bool conv = v.f == LitertFormat::Int8Qdq;
    std::vector<LitertForm> others = {LitertForm()};
    if (conv)
      others.push_back(LitertForm{true, false, false});
    if (plan.gpuInt8KernelChoice)
      others.push_back(LitertForm{false, true, false});
    if (conv && plan.gpuInt8KernelChoice)
      others.push_back(LitertForm{true, true, false});
    if (plan.gpuPipelineChoice)
      others.push_back(LitertForm{false, false, false, true});
    std::vector<std::pair<std::string, std::string>> alts;   // (reading, how)
    for (const LitertForm &o : others)
      if (!same(o, form))
        alts.push_back({reading(v.f, resolveIo(rt, dev, v.f, o)), formDiff(o, form)});
    if (!alts.empty())
    {
      std::string gave = "other forms gave ";
      for (size_t i = 0; i < alts.size(); i++)
        gave += std::string(i == 0 ? "" : (i + 1 == alts.size() ? " and " : ", ")) + alts[i].first + " " +
                alts[i].second;
      parts.push_back(gave);
    }
    if (!parts.empty())
    {
      std::string extra;
      for (size_t i = 0; i < parts.size(); i++)
        extra += (i == 0 ? "" : "; ") + parts[i];
      extra[0] = (char)std::toupper((unsigned char)extra[0]);
      note += "  " + extra + ".";
    }
    // A wrong answer is no precision figure: the row is an Error carrying
    // it, beside the rate rows it withheld.
    if (c.wrong())
    {
      test.skip(id, ResultStatus::Error, wrongRowReason(c), note, dims);
      continue;
    }
    // fp32 the accelerator multiplied in something narrower takes the dim its
    // rate rows do, so the pair still meets.
    if (xpupeak::markFp32Reduced(dims, note, v.note, c, "this accelerator's"))
      test.emit(xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
                (float)c.ppm, note.c_str(), dims);
    else
      test.emit(id, (float)c.ppm, note.c_str(), dims);
  }

  test.end();
  return 0;
}

#endif // ENABLE_LITERT
