#ifndef XPUPEAK_ML_BLOCK_H
#define XPUPEAK_ML_BLOCK_H

// The transformer block of the ONNX Runtime, Core ML and LiteRT backends: the
// one layer all three build, what its rows count, when a point is too slow or
// too large to time (namespace ml_block), and what the rows say of their
// projections' arithmetic -- the last for the accuracy rows of the weight-only
// formats too, which only the block runs.  One copy, so that a row reads the
// same from all three and divides by another's.
//
// It is the rung between a raw matmul peak and tokens per second, in the two
// regimes that bound all LLM inference:
//
//   prefill (a 512-token prompt at once)   compute-bound -> FLOPS, or OPS
//   decode  (1 token, 2048 of context)     memory-bound  -> bytes a second
//
// A single matmul with resident operands can be unpacked once and then run at
// its kernel's rate.  A layer's activations are live and its projections
// interleave with attention, the softmax and the SwiGLU, so the block says
// whether a unit takes a format, and keeps its rate, where a model would ask.
// One point each: a ladder costs a session per point, which on an ahead-of-time
// compiler is a compile.
//
// Only a prompt's row speaks of arithmetic.  A token's counts the bytes its
// format stores, and is named for those, whatever multiplied them.
//
// A weight-only graph asks for floating-point arithmetic over narrow weights,
// and a kernel may run it so or quantize the activations as it goes and
// multiply integers.  Either way the row stands: the verdict decides whether it
// counts flops or ops.

#include <common/arith_proof.h>
#include <common/diagnostics.h>
#include <common/host_resources.h>
#include <common/logger.h>
#include <common/ml/answer_check.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_gemm.h>
#include <common/ml/ml_ladder.h>
#include <common/reading_id.h>
#include <common/run_cancel.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace xpupeak
{

// What a weight-only format's kernel multiplied in, and the evidence, as the
// clause after the colon.
struct MultiplyShown
{
  Multiply multiply = Multiply::Unknown;
  std::string evidence;

  bool integer() const { return multiply == Multiply::Integer; }
};

// By a check product (CancelProbe): Proven is integers and Refuted is not.
// Unknown where the probe could not run; the error's size is asked then.
inline MultiplyShown multiplyByProof(const ArithProof &p)
{
  if (p.proven())
    return {Multiply::Integer, "a check product came back exactly as integer arithmetic gives it" +
                                   (p.upTo > 0 ? ", up to sums of " + std::to_string(p.upTo) + " products"
                                               : std::string())};
  if (p.refuted())
    return {Multiply::Float, "in a check product " + outputShare(p.wrong, p.outputs) + " differ from integer arithmetic's"};
  return {};
}

// By the size of the answer's error against fp16's (weightOnlyMultiply): the
// weaker evidence, for a kernel no check product settles -- ONNX Runtime's
// MatMulNBits, whose integer kernel scales block by block.
inline MultiplyShown multiplyByError(const AnswerCheck &answer, const AnswerCheck &fp16)
{
  const Multiply m = weightOnlyMultiply(answer, fp16);
  if (m == Multiply::Unknown)
    return {};
  const std::string figures = std::to_string(std::llround(answer.ppm)) + " ppm against " +
                              std::to_string(std::llround(fp16.ppm)) + " ppm for fp16";
  if (m == Multiply::Float)
    return {m, "its answer carries no int8 rounding of the activations (" + figures + ")"};
  return {m, "its answer carries the activations' int8 rounding (" + figures +
                 (answer.ppm < fp16.ppm ? ", whose running total is kept in 16 bits" : "") + ")"};
}

// The sentence a weight-only row adds, and its `acc` into `dims`.  `whose` is
// the kernel's owner ("The projections'", or "The" for the accuracy row's one
// matmul), `act` the type of the graph's activations, and `total` gives the
// running total of the format's own graph (AbsorbProbe), asked only of a
// kernel that was not shown to multiply integers: an integer one's products
// are added up in integers, which no float accumulator names.
template <class AskTotal>
std::string nameWeightOnly(const MultiplyShown &m, Dims &dims, DType act, const std::string &whose, AskTotal total)
{
  if (m.integer())
    return whose + " kernel multiplies integers: " + m.evidence + ".";
  const TotalProof &sum = total();
  if (sum.total != Total::Unknown)
    dims.set({Dim::Acc, totalAcc(sum, act)});
  const std::string added = ", its products " + totalWords(sum);
  if (m.multiply == Multiply::Float)
    return whose + " kernel multiplies in floating point" + added + ": " + m.evidence + ".";
  return whose + " kernel could not be shown to multiply integers or floats, so it counts as floats" + added + ".";
}

// A prompt's sentence for a format quantized on both sides, whose row stands
// only where its answer was proven: `type` is the format's ("int8").  Not that
// the kernel is exact, which the check product does not ask past the ends of
// its range: an x86 CPU without VNNI saturates there (its accuracy row says
// by how much).
inline std::string provenKernel(const std::string &type, const ArithProof &p)
{
  return "The projections' kernel multiplies " + type + ": a check product came back exactly as " + type +
         " arithmetic gives it." + depthClause(p);
}

// And for an fp16 or bf16 one: the operands and the total, `type` the former's.
inline std::string floatKernel(const TotalProof &sum, const std::string &type)
{
  return "The projections' kernel takes " + totalClause(sum, type) + ".";
}

namespace ml_block
{

// ── The layer ──────────────────────────────────────────────────────────────

// Fixed geometry: llama-style proportions (SwiGLU hidden = 2.6875x d_model,
// 128-wide heads), sized so the weights -- 50.6M parameters, 101 MB at fp16
// -- overflow every cache on every device while still compiling in seconds on
// the NPU toolchains, which build graphs ahead of time.  A 7B block would be
// 4x this and push those compiles into minutes for no extra insight.
constexpr int64_t kDModel = 2048;
constexpr int64_t kHeads = 16;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kFfnHidden = 5504;
// The two points: the prompt and the context every row is read at.  The cache
// is baked into the decode graph, 16 MB at 2048.
constexpr int64_t kPrefillSeq = 512;
constexpr int64_t kDecodeKv = 2048;

// On a GPU, the prompt a variant's 512-token pass may be predicted from
// (borrowsRate): an eighth of that pass's arithmetic, as the gemm ladders'
// scout is of their first size.  Never a row.
constexpr int64_t kScoutSeq = 64;

// The width of the seed a prompt longer than it enters through, the gemm
// chains'.  A prompt no longer than the seed, and decode's one row, gain
// nothing from one: the seed's widening weights would be as large as the input
// they replace.  The 64-token scout keeps the plain input for its magnitudes
// too: seeded, its largest value would grow by a third to two thirds.  The
// seed's pass and its widening multiply stay inside a prompt's figure, about a
// quarter of a percent of the layer's arithmetic.
using ml_gemm::kSeedWidth;

// The layer at one point, into a backend's own shape struct.
template <class Shape>
void setGeometry(Shape &sh, bool decode, int64_t kvLen, int64_t prefillSeq)
{
  sh.dModel = kDModel;
  sh.heads = kHeads;
  sh.headDim = kHeadDim;
  sh.ffnHidden = kFfnHidden;
  sh.seq = decode ? 1 : prefillSeq;
  sh.kvLen = decode ? kvLen : 0;
  sh.seedWidth = sh.seq > kSeedWidth ? kSeedWidth : 0;
}

// ── What a row counts ──────────────────────────────────────────────────────

// Multiplies and adds of the seven projections, which are what a format
// quantizes: an ops row counts these alone.
inline double projectionFlops(int64_t seq)
{
  const double S = (double)seq, d = (double)kDModel, ffn = (double)kFfnHidden;
  return 4.0 * 2.0 * S * d * d + 3.0 * 2.0 * S * d * ffn;
}

// And of every matmul in the block, the attention scores and context with
// them, floating point in every format.
inline double blockFlops(int64_t seq, int64_t ctx)
{
  const double attn = 2.0 * 2.0 * (double)kHeads * (double)seq * (double)ctx * (double)kHeadDim;
  return projectionFlops(seq) + attn;
}

// K and V, every head, at the `elemBytes` an element the cache is held in.
inline uint64_t kvBytes(int64_t kv, uint64_t elemBytes)
{
  return 2ull * (uint64_t)kHeads * (uint64_t)kv * (uint64_t)kHeadDim * elemBytes;
}

// ── Whether a point is worth timing ────────────────────────────────────────

// Budget for one point's timed phase.  It doubles as the affordability test: a
// point whose single iteration costs more than the entire budget for measuring
// it cannot be measured properly anyway, so it is skipped.
constexpr unsigned int kBlockBudgetUs = 5000000;

// On a GPU, a rate borrowed from another precision predicts a variant's first
// prompt only with this much room under --max-time-ml-gpu.  Precisions run
// several times apart: through WebGPU on a Mali-G615 the 512-token pass took
// 4.57 s in fp32 against fp16's 0.87, and fp16's rate let it past a 1 s cap.
constexpr double kBorrowedRateMargin = 8.0;

// Whether a variant's prompt is predicted from `rate`, the last point's
// whichever variant it was (flops per microsecond, 0 before any).  Off a GPU
// always.  On one, where a run is capped at `runCapUs`, only with
// kBorrowedRateMargin of room under the cap.  Any closer, or with no rate yet,
// the variant's own kScoutSeq scout is timed first and predicts it.
inline bool borrowsRate(double rate, double runCapUs)
{
  if (runCapUs <= 0.0 || cancelRequested())
    return true;
  return rate > 0.0 && blockFlops(kPrefillSeq, kPrefillSeq) / rate * kBorrowedRateMargin <= runCapUs;
}

// Why a point whose one pass is `flops` at `rate` (flops per microsecond, from
// the last point timed; 0 before any) is not worth timing, or empty when it
// is: past the whole budget for measuring it, or on a GPU past what one run may
// keep the device busy (`runCapUs`, gpuRunCapUs).  `what` is "one pass" or "one
// token", `unit` what runs it ("this provider").
inline std::string tooSlow(double flops, double rate, double runCapUs, const char *what, const char *unit)
{
  if (rate <= 0.0)
    return std::string();
  const double us = flops / rate;
  if (us > (double)kBlockBudgetUs)
    return std::string(what) + " would take about " + std::to_string((long long)(us / 1.0e6)) + " s on " + unit +
           ", too slow to measure";
  if (runCapUs > 0.0 && us > runCapUs)
  {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f", us / 1.0e6);
    return std::string(what) + " would keep this GPU busy for about " + buf +
           " s, longer than --max-time-ml-gpu lets one run hold it -- a driver may reset a GPU held longer";
  }
  return std::string();
}

// The memory a variant needs besides its weights: the cache and the layer's
// activations, each at its own bytes an element.
inline uint64_t stateBytes(uint64_t cacheElemBytes, uint64_t actElemBytes)
{
  return kvBytes(kDecodeKv, cacheElemBytes) + (64ull << 20) * actElemBytes / 2;
}

// The most a variant may need, and what its rows say past it.
inline uint64_t memoryLimit() { return memoryBudget(~0ull, 8); }
constexpr const char *kTooLarge =
    "not enough memory for the canonical block; its geometry is fixed so the "
    "numbers stay comparable, and a smaller layer would not be the same test";

// ── One point ──────────────────────────────────────────────────────────────

// One regime of one variant as it was timed, or why it was not.
struct TimedPoint
{
  double us = -1.0;   // one pass, or one token
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

// The same where a variant races several forms of itself.
struct RacedPoint : TimedPoint
{
  double createUs = 0.0;    // building it, which the race's tie rule weighs
  // The slowest time among the forms that ran.  Every one runs at the prompt,
  // so this, not `us`, is what a scout predicts a GPU is held for.
  double slowestUs = -1.0;
  bool nonFinite = false;   // the timed graph returned NaN or infinity
  // Not timed: its build was predicted past the cap, or went past it
  // (MlBuild).  What it cost, not what the unit can run.
  bool capped = false;
  // No form ran, and the unit refused every one that was tried: a claim about
  // the format, where a run that failed is one about the run.
  bool refused = false;
};

// The rate a raced variant's scout predicts its prompt at: the slowest form's,
// since every form runs at the prompt.  A scout refused in every form settles
// the variant, as `refused`; one that failed otherwise leaves `borrowed`.
template <class Point>
double scoutRate(const Point &scout, double borrowed, const char *device, const char *label, Point &refused)
{
  if (scout.us <= 0.0)
  {
    XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout failed: %s\n", device, label, (long long)kScoutSeq,
                 scout.error.c_str());
    if (scout.refused)
    {
      refused = scout;
      refused.error = "refused at the " + std::to_string(kScoutSeq) + "-token scout: " + scout.error;
    }
    return borrowed;
  }
  const double rate = blockFlops(kScoutSeq, kScoutSeq) / scout.slowestUs;
  XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout %.1f ms at the slowest form, predicting %.2f s "
               "for prefill_s%lld\n",
               device, label, (long long)kScoutSeq, scout.slowestUs / 1.0e3,
               blockFlops(kPrefillSeq, kPrefillSeq) / rate / 1.0e6, (long long)kPrefillSeq);
  return rate;
}

// ── A point's build ────────────────────────────────────────────────────────

// Its key in the history (MlBuild), before the spelling: "prefill_s512",
// "decode_kv2048".
inline std::string pointKey(bool decode, int64_t kvLen, int64_t prefillSeq)
{
  return decode ? "decode_kv" + std::to_string(kvLen) : "prefill_s" + std::to_string(prefillSeq);
}

// Its graph, for the guard's overrun rule (MlGraphSize): a prompt attends to
// its own rows, the token to a resident cache.  `arith` is the format's word
// with the spelling's after it, an arithmetic of its own (mlGraphArith).
inline MlGraphSize pointSize(const std::string &arith, bool decode, int64_t kvLen, int64_t prefillSeq)
{
  return decode ? mlBlockSize(arith, kDModel, kHeads, kFfnHidden, 1, (double)kvLen, (double)kvLen)
                : mlBlockSize(arith, kDModel, kHeads, kFfnHidden, (double)prefillSeq, (double)prefillSeq, 0.0);
}

// Its plan.  A kScoutSeq prompt is a first build, and predicts the same
// spelling's 512-token prompt at eight times its own -- the same weights over
// eight times the rows (mlPredictRowsCreateUs) -- and its token, one row
// against the same weights, at its own.  Where the variant built no scout,
// nothing on this device predicts the point, and it is a first build.
inline MlBuildPlan pointPlan(const std::string &label, const std::string &spelling, bool decode, int64_t prefillSeq,
                             double capUs)
{
  if (!decode && prefillSeq == kScoutSeq)
    return MlBuildPlan::first(capUs);
  return mlPlanFrom("transformer-block", label, pointKey(false, 0, kScoutSeq) + spelling,
                    decode ? 1.0 : mlPredictRowsCreateUs(1.0, (double)prefillSeq / kScoutSeq), capUs);
}

// ── The rows ───────────────────────────────────────────────────────────────

// One reading's dims: its `format`'s, its phase, its context -- the prompt's
// tokens, or the cache's -- and whether attention ran as the runtime's own
// operator or as matmul, softmax and matmul.
inline Dims pointDims(Dims format, dim::Phase phase, int64_t context, bool fusedAttention)
{
  format.set({Dim::Phase, phase});
  format.set({Dim::Context, context});
  format.set({Dim::Form, fusedAttention ? "sdpa" : "explicit"});
  return format;
}

// Its id: the format's word, with a prompt's accumulator where its answer
// names one.  Each test holds one point, which its title names, and the
// spelling is a race's winner, which names nothing.
inline std::string pointId(const Dims &d)
{
  return readingId(d, {Dim::Dtype, Dim::Precision, Dim::Acc});
}

// The prompt's test, in flops or in ops: one text for both.  A pass is fixed
// work, so it states the counts: a duration is the count over the rate.
// `closing` is what the backend adds, "  " before it, and `axis` its word for
// what tells the rows apart.
inline logger::TestSpec prefillSpec(bool ops, const std::string &closing, const char *axis)
{
  char pass[32], projections[32];
  std::snprintf(pass, sizeof pass, "%.1f", blockFlops(kPrefillSeq, kPrefillSeq) / 1.0e9);
  std::snprintf(projections, sizeof projections, "%.1f", projectionFlops(kPrefillSeq) / 1.0e9);
  logger::TestSpec spec{ops ? "ops" : "flops",
                        std::string("Prompt processing through one 2048-wide, 16-head decoder block (SwiGLU "
                                    "feed-forward, 50.6M parameters) at each precision a model ships in -- what "
                                    "sets time to the first token.  One pass over a ") +
                            std::to_string(kPrefillSeq) + "-token prompt is " + pass +
                            " billion operations, every matmul's multiplies and adds; a row in OPS counts the " +
                            projections +
                            " billion of its integer projections, as attention stays in floating point." + closing,
                        TestShape::Heterogeneous, axis};
  spec.facet = TestFacet::Prefill;
  return spec;
}

// The token's.  `counted` says at which widths the bytes are counted, after
// "each format's weights".
inline logger::TestSpec decodeSpec(const std::string &counted, const std::string &unit, const char *axis)
{
  logger::TestSpec spec{"bps",
                        "Weight-streaming rate of the same block generating one token at 2048 context, counting "
                        "the bytes each format's weights " +
                            counted +
                            ".  A row is named for that storage and says nothing of what multiplied it.  A "
                            "narrow-weight row far below fp16 means " +
                            unit + " unpacks the weights to full width first.",
                        TestShape::Heterogeneous, axis};
  spec.facet = TestFacet::Decode;
  return spec;
}

// A token's row up to what the run found: what it reads (`stored`), and how
// much.
inline std::string tokenNote(const std::string &stored, uint64_t weightBytes, uint64_t cacheBytes)
{
  return stored + "  One token at " + std::to_string(kDecodeKv) + " context: " + std::to_string(weightBytes >> 20) +
         " MB of weights, " + std::to_string(cacheBytes >> 20) + " MB of cache";
}

} // namespace ml_block

} // namespace xpupeak

#endif // XPUPEAK_ML_BLOCK_H
