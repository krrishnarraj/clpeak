#ifndef XPUPEAK_ANSWER_CHECK_H
#define XPUPEAK_ANSWER_CHECK_H

// Whether an ML runtime's answer is right: the line, the figure and the
// words the ONNX Runtime, Core ML and LiteRT backends share.
//
// A fast kernel can be a wrong one -- LiteRT's OpenCL accelerator ran an int8
// matmul at a TOPS on a Galaxy S24 and returned 2.5 million ppm -- and a
// timing says nothing about what was computed.  So each backend's accuracy
// matmul (its numeric_error.cpp) is also a check every rate row asks before
// it publishes: measured once per device, format and form -- a weight layout,
// a 1x1-convolution spelling -- on first use, since the rate tests run before
// the accuracy one.  An answer at or past kWrongAnswerPpm, or with NaN or
// infinity in it, withholds that format's gemm, conv and block rows as an
// Error naming the figure (wrongAnswerReason), and its accuracy row is an
// Error carrying the figure too (wrongAnswerRowReason), so the two halves of
// the pair stand together.  A check that could not be measured -- refused,
// sent to another unit, a quantized matmul left unfused -- gates nothing.
//
// A rate row's own answer is checked too, but only for NaN and infinity: a
// ladder reads back the row its timed runs reduced to (nonFiniteReason).

#include <common/run_document.h>
#include <common/vocabulary.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace xpupeak
{

// A relative RMS error at or past this is a wrong answer, not a loss of
// precision.  The line sits between two populations.  The costliest right
// answers are an fp4 answer, whose rounding alone costs about 12% at the
// accuracy matmul's output scale, and the int8 matmul of a pre-VNNI x86 CPU,
// whose 16-bit pair sums saturate and lose 18% on a Zen 2 -- a measured cost,
// published beside its rate (onnxQuantScaleFor, src/onnx/onnx_model.cpp).  A
// wrong answer reads far higher: exactly 100% for one that is zero
// everywhere, 141% or more for one unrelated to the product, 252% for the
// full-range int8 the S24 returned.
constexpr double kWrongAnswerPpm = 500000.0;

// One answer, measured: the relative RMS error of a matmul's answer against
// the reference its backend builds from the same operands, or why there is
// none.
struct AnswerCheck
{
  // In parts per million; -1 when it could not be measured, and then
  // `status` and `error` say why.
  double ppm = -1.0;
  // The answer held NaN or infinity where the reference is finite
  // everywhere: no figure, and the most wrong answer there is.
  bool nonFinite = false;
  // Every element of the answer was exactly zero; the figure is 1,000,000.
  bool zero = false;
  ResultStatus status = ResultStatus::Ok;
  std::string error;

  bool wrong() const { return nonFinite || ppm >= kWrongAnswerPpm; }
};

// How a backend's reasons name things.
struct AnswerWords
{
  const char *who;     // the answering unit, possessive: "this provider's"
  const char *test;    // the test that measures the answer: "numeric-error"
  const char *ref;     // its reference, in a rate row's reason: "the host's reference"
  const char *refFull; // and in the accuracy row's: "the host's double-precision reference"
};

// Relative RMS error of `got` against `ref`, `n` elements each, in ppm; -1
// when the reference is zero everywhere.  NaN or infinity in `got` makes it
// non-finite.
template <class G, class R>
double answerPpm(const G *got, const R *ref, size_t n)
{
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; i++)
  {
    const double d = (double)got[i] - (double)ref[i];
    num += d * d;
    den += (double)ref[i] * (double)ref[i];
  }
  if (den <= 0.0)
    return -1.0;
  return std::sqrt(num / den) * 1.0e6;
}

// Measure an answer into `c`: its figure and whether it is zero everywhere,
// or a non-finite answer (status Error, no figure), or a reference that is
// zero everywhere, which no operands here produce (status Error).
template <class G, class R>
void judgeAnswer(AnswerCheck &c, const G *got, const R *ref, size_t n, const AnswerWords &w)
{
  const double ppm = answerPpm(got, ref, n);
  if (ppm < 0.0)
  {
    c.status = ResultStatus::Error;
    c.error = "reference result was all zero";
    return;
  }
  // A NaN or an infinity anywhere in the answer makes the figure one too.
  // That is no error figure, and it cannot be recorded either: the document
  // would spell it `nan`, which no JSON reader -- XpuPeak's own included --
  // will load.
  if (!std::isfinite(ppm))
  {
    c.nonFinite = true;
    c.status = ResultStatus::Error;
    c.error = std::string(w.who) + " answer holds NaN or infinity where " + w.refFull +
              " is finite everywhere: it computed something other than this matmul, so there "
              "is no error figure to report";
    return;
  }
  c.ppm = ppm;
  bool zero = true;
  for (size_t i = 0; i < n && zero; i++)
    zero = (double)got[i] == 0.0;
  c.zero = zero;
}

namespace detail
{
inline std::string answerFigure(const AnswerCheck &c, const char *prefix, const char *ref)
{
  return std::string("(") + prefix + std::to_string((long long)c.ppm) + " ppm against " + ref + ")";
}
inline std::string answerPercent(const AnswerCheck &c)
{
  char pct[32];
  std::snprintf(pct, sizeof pct, "%.0f%%", c.ppm / 10000.0);
  return pct;
}
constexpr const char *kKernelCause =
    "a kernel that does not compute the format, not one that loses precision";
constexpr const char *kZeroCause = "an answer not computed or not returned, not one that loses precision";
} // namespace detail

// The reason a rate row is refused with, for a wrong answer `c` for `what`
// (the format, and the form where it has one); empty for a right one.
inline std::string wrongAnswerReason(const AnswerCheck &c, const AnswerWords &w, const std::string &what)
{
  if (!c.wrong())
    return std::string();
  const std::string head = std::string(w.who) + " answer for " + what;
  const std::string prefix = std::string(w.test) + ": ";
  if (c.nonFinite)
    return head + " holds NaN or infinity where " + w.ref + " is finite everywhere (" + w.test + ") -- " +
           detail::kKernelCause + " -- so its rate is not reported";
  if (c.zero)
    return head + " is zero everywhere " + detail::answerFigure(c, prefix.c_str(), w.ref) + " -- " +
           detail::kZeroCause + " -- so its rate is not reported";
  return head + " is wrong by " + detail::answerPercent(c) + " " + detail::answerFigure(c, prefix.c_str(), w.ref) +
         " -- " + detail::kKernelCause + " -- so its rate is not reported";
}

// The reason the accuracy row of a wrong answer files its Error under, the
// figure included; `consequence` says what became of the rate rows ("so its
// rate rows are withheld").  Empty for a right answer.
inline std::string wrongAnswerRowReason(const AnswerCheck &c, const AnswerWords &w,
                                        const std::string &consequence)
{
  if (!c.wrong())
    return std::string();
  if (c.nonFinite)
    return c.error;
  const std::string head = std::string(w.who) + " answer";
  if (c.zero)
    return head + " is zero everywhere " + detail::answerFigure(c, "", w.refFull) + " -- " + detail::kZeroCause +
           " -- " + consequence;
  return head + " is wrong by " + detail::answerPercent(c) + " " + detail::answerFigure(c, "", w.refFull) + " -- " +
         detail::kKernelCause + " -- " + consequence;
}

// What a kernel multiplied in, where its format leaves that open: a
// weight-only format's graph asks for float arithmetic over narrow weights,
// and a kernel may widen the weights (float) or quantize the activations as
// it goes and multiply integers (integer) -- XNNPACK's QD8 kernels, LiteRT's
// GPU 8-bit kernels, ONNX Runtime's MatMulNBits at accuracy level 4 on the
// CPU.  A rate row counts flops for the one and ops for the other.
enum class Multiply
{
  Unknown,
  Float,
  Integer,
};

// The error rounding the activations to int8 adds to an answer, beyond
// which a weight-only answer is taken to have been multiplied as integers.
// Every weight-only accuracy reference multiplies the codes the device was
// handed, so the weights' rounding costs nothing and a kernel that widens
// them answers like the 16-bit graph it becomes: the excess over that
// graph's error, root-sum-square, was 80-200 ppm wherever the kernel was
// float (Core ML on the Neural Engine, GPU and CPU, LiteRT's Metal
// accelerator, ONNX Runtime's CUDA provider).  Quantizing these operands'
// activations to int8 adds 3700-3900 ppm (XNNPACK's QD8 int8_weight 3918,
// ONNX Runtime's CPU MatMulNBits 3754 over its fp16, LiteRT's WebGPU 8-bit
// kernels 3734 over the same graph with them disallowed).  The line sits a
// factor of four from each.
constexpr double kActivationRoundingPpm = 1000.0;

// The fp16 graph can also be the less exact of the two.  Where its kernel
// keeps the running total in 16 bits it costs some 4700 ppm by itself, and an
// integer kernel, whose total is an int32, lands under it: ONNX Runtime's CPU
// provider on a Cortex-A78 read 4679 ppm for fp16 and 3759 for int8_weight,
// the very figure it reads where fp16 is 207, and LiteRT's 8-bit kernels on a
// Mali-G615 3926 against 4692.  An answer this far under fp16's,
// root-sum-square, did not keep that total, and a float kernel that did not
// would read a few hundred ppm: what it still has past kActivationRoundingPpm
// is the activations' rounding.  Those two sit 2570 and 2790 under; float
// kernels that share the 16-bit total scatter up to 1180 (LiteRT's Metal int4
// 4539 against 4690, Core ML's CPU int4 3218 against 3320).
constexpr double kWiderTotalPpm = 1750.0;

// What a weight-only format's kernel multiplied in, by its answer: `answer`
// is the format's, `widened` the same product in the 16-bit arithmetic a
// kernel that widens the weights computes in -- the 16-bit format's answer,
// or the format's own in a form known to be float.  Unknown when either
// could not be measured or is wrong.
inline Multiply weightOnlyMultiply(const AnswerCheck &answer, const AnswerCheck &widened)
{
  if (answer.ppm < 0.0 || widened.ppm < 0.0 || answer.wrong() || widened.wrong())
    return Multiply::Unknown;
  const double excess2 = answer.ppm * answer.ppm - widened.ppm * widened.ppm;
  if (excess2 >= kActivationRoundingPpm * kActivationRoundingPpm)
    return Multiply::Integer;
  if (answer.ppm >= kActivationRoundingPpm && -excess2 >= kWiderTotalPpm * kWiderTotalPpm)
    return Multiply::Integer;
  return Multiply::Float;
}

// The clause an integer weight-only row adds to its description, after "which
// multiplies in int8": the figures that say so, `widened` named by `what`
// ("for fp16", "with the GPU's 8-bit kernels disallowed").
inline std::string integerMultiplyEvidence(const AnswerCheck &answer, const AnswerCheck &widened,
                                           const std::string &what)
{
  return ": its answer carries the activations' int8 rounding (" + std::to_string((long long)answer.ppm) +
         " ppm against " + std::to_string((long long)widened.ppm) + " ppm " + what +
         (answer.ppm < widened.ppm ? ", whose running total is kept in 16 bits" : "") + ")";
}

// Whether a device holds an fp32 graph at half width.  Several accelerators
// run an fp32 graph in 16 bits and store its weights that way -- QNN's HTP
// (enable_htp_fp16_precision), OpenVINO's GPU and NPU, the XDNA NPUs in bf16,
// MediaTek's NeuroPilot APU through LiteRT -- so a reading that credits four
// bytes an element moved two and reads twice the rate the device has: the
// APU's fp32 decode row read 31.9 GB/s against fp16's 16.1 and the 15.7 its
// memory streams.  It takes both of two findings, each measured by the
// backend on its own graphs:
//
//   rounded  the fp32 answer carries 16-bit rounding (a narrowed
//            computation): above kFp32ExactPpm against a double-precision
//            reference
//   moved    the fp32 graph moved half the bytes it is credited with (a
//            narrowed storage): fp32 streams more than kNarrowedRateRatio
//            times fp16's bytes per second, or takes fp16's own time
//            (within kSameShapeTimeRatio either way) where the two graphs
//            hold the same number of elements -- one 16-bit kernel over the
//            same bytes, whatever dispatch, clocks or shape do
//
// Rounding alone would condemn NVIDIA's TF32, which rounds the arithmetic and
// still reads all four bytes (CUDA's fp32 answer, 261 ppm); speed alone would
// condemn a CPU whose fp16 path converts and so takes fp32's time.
struct Fp32Width
{
  // The fp32 answer's relative RMS error, in ppm; negative when unmeasured.
  double fp32Ppm = -1.0;
  // fp32's credited bytes per second over fp16's, from the same probe at
  // different shapes; 0 when unmeasured.
  double rateRatio = 0.0;
  // fp32's time over fp16's where both hold the same number of elements;
  // 0 when unmeasured.
  double sameShapeTimeRatio = 0.0;
};

// A full-width fp32 answer lands within a part per million or so of a
// double-precision reference -- 0.57 ppm for a 1024-deep product on every
// full-width unit in results/, under 2 ppm for the 2048-deep matrix-vector
// product ONNX Runtime's probe scores.  Operands held in 16 bits land near
// 300 ppm (333 on QNN's HTP and MediaTek's APU), TF32 near 260, bf16 near
// 2000.  20 ppm sits an order of magnitude from both.
constexpr double kFp32ExactPpm = 20.0;

// Narrowed storage streams the same bytes in half the time, so an fp32 rate
// per credited byte comes out near twice fp16's; full width, near equal.
constexpr double kNarrowedRateRatio = 1.5;

// Held at half width, fp32 and fp16 over the same elements are one kernel and
// take the same time: ONNX Runtime's decode rows read 0.99x and 1.01x on an
// Arc A380's OpenVINO GPU, the LiteRT block 1.00x on MediaTek's APU.  At full
// width fp32 moves twice the bytes, and only a device where fp32 streams 1.6x
// (2 / 1.25) fp16's bytes per second -- which the rate ratio already calls
// narrowed -- lands inside.
constexpr double kSameShapeTimeRatio = 1.25;

inline bool fp32Rounded(const Fp32Width &w)
{
  return w.fp32Ppm > kFp32ExactPpm;
}

inline bool fp32SameTime(const Fp32Width &w)
{
  return w.sameShapeTimeRatio >= 1.0 / kSameShapeTimeRatio && w.sameShapeTimeRatio <= kSameShapeTimeRatio;
}

inline bool fp32HeldNarrow(const Fp32Width &w)
{
  return fp32Rounded(w) && (w.rateRatio > kNarrowedRateRatio || fp32SameTime(w));
}

// An fp32 row whose device multiplied it in something narrower: NVIDIA's TF32
// through ONNX Runtime's CUDA provider (261 ppm, at a rate above cuBLAS's true
// fp32), or an accelerator that runs fp32 in 16 bits (333 ppm on MediaTek's
// APU).  Its rate is not fp32's, so it must not share fp32's measure key: the
// row takes `precision: reduced`, and its description says so in place of
// `note`, the sentence that calls it full width.  `c` is the fp32 answer of
// the form the row ran, `who` the unit, possessive ("this provider's").  Rows
// of any other format, and answers that could not be measured, are left
// alone.  Unlike fp32HeldNarrow() this is about the arithmetic alone: the
// answer settles it, however the operands are stored.  Before the row's id is
// spelled, which names the dim.
inline bool markFp32Reduced(Dims &dims, std::string &description, const std::string &note, const AnswerCheck &c,
                            const std::string &who)
{
  const DimValue *dtype = dims.find(toString(Dim::Dtype));
  if (!dtype || dtype->str() != toString(DType::Fp32) || dims.find(toString(Dim::Weights)) || c.wrong() ||
      c.ppm <= kFp32ExactPpm)
    return false;
  dims.set({Dim::Precision, dim::Precision::Reduced});
  const std::string said = "fp32 operands multiplied in a narrower type: " + who + " fp32 answer is " +
                           std::to_string((long long)std::lround(c.ppm)) +
                           " ppm off, where full 32-bit precision lands within 1.";
  if (!note.empty() && description.compare(0, note.size(), note) == 0)
    description.replace(0, note.size(), said);
  else
    description += "  " + said;
  return true;
}

// The clause a row credited at half width adds to its description, after
// its byte count and before its full stop: the figures that say so, `who`
// naming the unit ("this accelerator").
inline std::string fp32HeldNarrowEvidence(const Fp32Width &w, const std::string &who)
{
  char moved[96] = "";
  if (fp32SameTime(w))
    std::snprintf(moved, sizeof moved, ", and it takes %.2fx fp16's time over as many elements", w.sameShapeTimeRatio);
  else if (w.rateRatio > kNarrowedRateRatio)
    std::snprintf(moved, sizeof moved, ", and it streams %.2fx fp16's bytes per second", w.rateRatio);
  return ", fp32 counted at the 2 bytes " + who + " holds it in: its fp32 answer is " +
         std::to_string((long long)std::lround(w.fp32Ppm)) + " ppm off" + moved;
}

// The float formats a ladder's returned row comes back in.
enum class RowFormat { Fp32, Fp16, Bf16 };

// What a ladder's timed runs computed, read once they are over.  Each
// throughput graph reduces its answer to one row with a max, and nothing in
// these graphs can overflow -- the gemm chains keep each layer's magnitude,
// a convolution is a single layer, and the block's largest value sits some
// 30x under fp16's -- so a NaN or an infinity in that row is a runtime
// computing some other graph: TensorRT folding blocked int8 weights timed
// all-NaN chains at 47-75 TFLOPS.  The caller withholds the timing as Error,
// not Unsupported: the runtime took the graph rather than declining it, so
// this says nothing about whether it has the format.
//
// It sees only the reduced row: a tripwire, not an accuracy test.  A column
// that is NaN throughout survives the max, and so does +inf, but a scattered
// NaN survives only where the runtime's max propagates it -- IEEE maxNum,
// which CUDA's fmaxf follows, drops it -- and a wrong answer that stays
// finite passes.  The answer check (wrongAnswerReason) sees a different
// graph, the accuracy matmul, and cannot stand in.
//
// The reason, when any of the `count` values at `data`, in format `f`, is
// NaN or infinite; empty when none is.  `who` names what returned the row
// ("this provider"), `culprit` what computed it, as the subject after the
// colon ("it"), and `where` the point of the ladder, with its preposition
// ("at 1024-wide layers").
inline std::string nonFiniteReason(const void *data, size_t count, RowFormat f, const char *who,
                                   const char *culprit, const std::string &where)
{
  // Every exponent bit set is an infinity or a NaN in all three widths.  Read
  // as bits, so no floating-point mode can compile the test away.
  const unsigned char *p = static_cast<const unsigned char *>(data);
  size_t bad = 0;
  if (f == RowFormat::Fp32)
  {
    for (size_t i = 0; i < count; i++)
    {
      uint32_t x;
      std::memcpy(&x, p + 4 * i, 4);
      bad += (x & 0x7f800000u) == 0x7f800000u;
    }
  }
  else
  {
    const uint16_t exp = (f == RowFormat::Fp16) ? 0x7c00u : 0x7f80u;
    for (size_t i = 0; i < count; i++)
    {
      uint16_t h;
      std::memcpy(&h, p + 2 * i, 2);
      bad += (h & exp) == exp;
    }
  }
  if (bad == 0)
    return std::string();
  const std::string n = std::to_string(count);
  return std::string(who) + " returned NaN or infinity " + where + " (" +
         (bad == count ? "all " + n : std::to_string(bad) + " of the " + n) +
         " values of the row the graph reduces to), and every value in this graph stays far inside its "
         "type's range: " +
         culprit + " computed something other than this graph, so its timing is withheld";
}

} // namespace xpupeak

#endif // XPUPEAK_ANSWER_CHECK_H
