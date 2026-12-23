#ifdef ENABLE_COREML

// transformer-block: one fixed transformer decoder block through Core ML, run
// in the two regimes that bound all LLM inference, at each precision a language
// model ships in -- the rung above a raw matmul peak and below tokens per
// second, on the compute unit this device row names.
//
//   prefill (a 512-token prompt at once)   compute-bound -> effective FLOPS
//   decode  (1 token, 2048 of context)     memory-bound  -> effective B/s
//
// Geometry, points, precisions and reporting are the ONNX backend's
// (src/onnx/block.cpp), so a Core ML row divides by an ONNX one: the block
// is 2048 wide, 16 heads of 128, a 5504-wide SwiGLU feed-forward -- 50.6M
// parameters, 101 MB at fp16 -- timed at one prompt and one context, one row
// each per format.
//
// A format can be written more than one way, and the row is the fastest
// spelling, named in its dims.  Attention is Core ML's own fused op where
// the OS has it (macOS 15 / iOS 18), which is what a converted model
// carries, and the fp16 block also spells it out as matmul / softmax /
// matmul over a pre-transposed key cache (`form`: sdpa or explicit); older
// systems get only the explicit form.  4-bit weights are stored in blocks of
// 32 with a scale each and as indices into a 16-entry table, the same
// sixteen levels found two ways (`quant`: block or lut).  Every spelling is
// timed with the projection weights stored both ways, [in, out] and [out,
// in], and the faster stands for it, as in the gemm rows (CoremlLayoutRace):
// the prompt and the cache race separately, since a unit can take the wide
// multiply and the one-row one in opposite layouts.
//
// A prompt's row is published for the arithmetic its projections' answer
// shows (proof.cpp): int8_qdq only in a weight layout proven exact, fp16 and
// the weight-only formats named for the type their products are added up in,
// and fp16 and bf16 not at all on a CPU with no arithmetic in them.
// A token's row counts the bytes the format stores and speaks of nothing else,
// so it stays whatever multiplied them.
//
// The block is where the Neural Engine's real answer on compressed weights
// lives.  A single matmul with resident activations can be decompressed at
// load time and run as fp16; a layer's activations are live, and whether
// the Neural Engine takes a 4-bit projection *there* is what a model would
// meet.  The compute plan settles it per session, and a row it declines
// reports so instead of measuring the CPU.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/form_race.h>
#include <common/reading_id.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr int64_t kDModel = 2048;
constexpr int64_t kHeads = 16;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kFfnHidden = 5504;
// The two points: the prompt and the context every row is read at.
constexpr int64_t kPrefillSeq = 512;
constexpr int64_t kDecodeKv = 2048;
constexpr unsigned int kBlockBudgetUs = 5000000;

// On a GPU, the prompt a variant's 512-token pass may be predicted from, an
// eighth of its arithmetic: timed first unless another format's rate leaves
// kBorrowedRateMargin of room under --max-time-ml-gpu (src/onnx/block.cpp's
// rule, which has the case).  Never a row.
constexpr int64_t kScoutSeq = 64;
constexpr double kBorrowedRateMargin = 8.0;

// The width of the seed a prompt longer than it enters through
// (CoremlBlockShape::seedWidth), the ONNX block's kSeedWidth.  A prompt no
// longer than the seed, and decode's one row, gain nothing from one: the
// seed's widening weights would be as large as the input they replace.  The
// 64-token scout keeps the plain input for its magnitudes too -- seeded, its
// largest value would grow from 2059 to 2716 (coremlBlockModel).
constexpr int64_t kSeedWidth = 64;

// One way of writing a format's block: how its weights are encoded, and how
// attention is spelled.
struct Spelling
{
  CoremlWeight w;
  bool explicitAttention;
};

struct Variant
{
  const char *label;
  CoremlWeight w;     // the weights' encoding, the first spelling's
  const char *unit;   // nullptr: the scope's own unit
  const char *note;   // the prompt's: the operands, as the graph gives them
  const char *stored; // the token's: what it reads, and no arithmetic
  // A second encoding of the same stored width, raced against `w`; `w`
  // again where there is none.
  CoremlWeight altW;
  // Attention also spelled out (matmul, softmax, matmul) and raced against
  // the fused op -- the form the ONNX backend's block carries.  Raced in the
  // reference format; the other formats take the fused op a converted model
  // carries.
  bool raceAttention;
};

// A format is here when it adds a measurement: an arithmetic type (fp32,
// fp16, bf16, int8 QDQ), whose prompt times a whole layer in it, or a stored
// width (int8 and int4 weights) that changes decode's bytes.  fp8 weights
// would move int8's bytes and differ only by their dequantize kernel; an
// 8-bit cache saves 7% of decode's bytes at 2048 of context.
const Variant kVariants[] = {
    {"fp16", CoremlWeight::Fp16, nullptr, "16-bit weights and activations, the reference row.",
     "16-bit weights and cache, the reference row.", CoremlWeight::Fp16, /*raceAttention=*/true},
    {"int4_weight", CoremlWeight::Int4Block, nullptr, "4-bit weights against 16-bit activations.", "4-bit weights.",
     CoremlWeight::Int4Lut, false},
    {"int8_weight", CoremlWeight::Int8Channel, nullptr,
     "8-bit weights, one scale per output column, against 16-bit activations.",
     "8-bit weights, one scale per output column.", CoremlWeight::Int8Channel, false},
    {"int8_qdq", CoremlWeight::Int8Qdq, "ops",
     "8-bit activations and weights in the projections; attention stays in floating point.",
     "8-bit weights, in a graph that quantizes the projections' activations too.", CoremlWeight::Int8Qdq, false},
    {"fp32", CoremlWeight::Fp32, nullptr, "Full 32-bit precision.", "32-bit weights and cache.", CoremlWeight::Fp32,
     false},
    {"bf16", CoremlWeight::Bf16, nullptr, "bfloat16 weights and activations.", "bfloat16 weights and cache.",
     CoremlWeight::Bf16, false},
};

// A variant's spellings on an OS that accepts model specification `spec`,
// in the order a tie keeps: the fused op first, then attention spelled out,
// then the second weight encoding.  Below spec 9 there is no fused op, so
// every spelling spells attention out.
std::vector<Spelling> spellingsOf(const Variant &v, int spec)
{
  std::vector<Spelling> s;
  if (spec >= 9)
    s.push_back({v.w, false});
  if (spec < 9 || v.raceAttention)
    s.push_back({v.w, true});
  if (v.altW != v.w)
    s.push_back({v.altW, spec < 9});
  return s;
}

uint64_t weightBytes(CoremlWeight w)
{
  return 4 * coremlWeightBytes(w, kDModel, kDModel) + 2 * coremlWeightBytes(w, kDModel, kFfnHidden) +
         coremlWeightBytes(w, kFfnHidden, kDModel);
}

// K and V, every head, at the arithmetic width the cache is stored in.
uint64_t kvBytes(CoremlWeight w, int64_t kv)
{
  return 2ull * (uint64_t)kHeads * (uint64_t)kv * (uint64_t)kHeadDim * coremlElemBytes(coremlActDtype(w), 1);
}

// Multiplies and adds of the seven projections, which are what a format
// quantizes: an ops row counts these alone.
double projectionFlops(int64_t seq)
{
  const double S = (double)seq, d = (double)kDModel, ffn = (double)kFfnHidden;
  return 4.0 * 2.0 * S * d * d + 3.0 * 2.0 * S * d * ffn;
}

// And of every matmul in the block, the attention scores and context with
// them, floating point in every format.
double blockFlops(int64_t seq, int64_t ctx)
{
  const double attn = 2.0 * 2.0 * (double)kHeads * (double)seq * (double)ctx * (double)kHeadDim;
  return projectionFlops(seq) + attn;
}

struct Point
{
  double us = -1.0;
  std::string error;
  ResultStatus status = ResultStatus::Ok;
  std::string glue;   // negligible operations the plan placed elsewhere
  // The plan sent the work elsewhere though this unit could run it: the
  // planner's size decision, which says nothing about the variant's other
  // point.
  bool plannerDeclined = false;
  bool wrong = false;         // the answer came back NaN or infinite
  bool slow = false;          // not timed: one run predicted past its bound
  // Not timed: its build was predicted past the cap, or went past it
  // (xpupeak::MlBuild).  What it cost, not what the unit can run.
  bool capped = false;
  // No spelling ran, and the unit refused every one that was tried, not for
  // its size: a claim about the format, where a run that failed is one about
  // the run.
  bool refused = false;
  bool transposed = false;    // the weight layout `us` was measured in
  double createUs = 0.0;
  // The slowest time among the spellings and layouts that ran: what the
  // next point holds a GPU for, which `us` may not be.
  double slowestUs = -1.0;
  size_t spelling = 0;        // which of the variant's spellings this is
};

// One spelling of a variant, and what its runs have settled.
struct SpellingState
{
  Spelling sp;
  bool usable = true;
  std::string skipReason;
  ResultStatus skipStatus = ResultStatus::Unsupported;
  // One weight-layout race per shape (CoremlLayoutRace): decode is an M=1
  // multiply where prefill is a wide one, and a unit can take the two in
  // opposite layouts -- the M1 Pro's GPU prefills blockwise int4 faster
  // stored [in, out] and decodes it faster stored [out, in].
  CoremlLayoutRace prefillRace, decodeRace;
  bool decodeRaceSet = false;
  // The layouts whose answer for the format is wrong, which neither race
  // runs, and what the rows say of them.
  bool wrongLayout[2] = {false, false};
  std::string wrongNote;
  // Why the prompt does not run this spelling (unprovenAnswer) -- its answer
  // proves int8 in neither layout, or the unit is a CPU with no arithmetic in
  // its type -- and what its row says of one layout left out for the former.
  // The token runs either.
  std::string unproven, unprovenNote;
  // The unit refused this spelling at the prompt, not for its size: the
  // token, which needs the same operations, does not ask again.
  bool refused = false;
};

struct VariantResult
{
  bool usable = false;
  std::string skipReason;
  ResultStatus skipStatus = ResultStatus::Unsupported;
  std::vector<SpellingState> spellings;
  Point prefill, decode;
  bool prefillDone = false, decodeDone = false;
};

CoremlBlockShape shapeFor(const Spelling &sp, bool decode, int64_t kvLen, int64_t prefillSeq, int spec)
{
  CoremlBlockShape sh;
  sh.dModel = kDModel;
  sh.heads = kHeads;
  sh.headDim = kHeadDim;
  sh.ffnHidden = kFfnHidden;
  sh.seq = decode ? 1 : prefillSeq;
  sh.kvLen = decode ? kvLen : 0;
  sh.weights = sp.w;
  sh.fusedAttention = spec >= 9 && !sp.explicitAttention;
  sh.seedWidth = sh.seq > kSeedWidth ? kSeedWidth : 0;
  return sh;
}

} // namespace

int CoreMLPeak::runBlock(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  // The longest one prediction may be predicted to take: on a GPU,
  // --max-time-ml-gpu (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(dev.deviceType, cfg);
  const int spec = coremlSpecVersion();
  constexpr size_t kNVariants = sizeof(kVariants) / sizeof(kVariants[0]);
  std::vector<VariantResult> results(kNVariants);

  // Time one regime end to end in one spelling with the weights stored one
  // way: mean us per block, or negative with the point's status and error
  // set.
  auto measureOne = [&](const Variant &v, const Spelling &sp, bool decode, int64_t kvLen, int64_t prefillSeq,
                        bool transposed, Point &pt)
  {
    std::string err;
    CoremlBlockShape sh = shapeFor(sp, decode, kvLen, prefillSeq, spec);
    sh.transposedWeights = transposed;
    pt.transposed = transposed;
    const std::string spelling = " " + std::string(coremlWeightLabel(sp.w)) +
                                 (sh.fusedAttention ? " sdpa " : " explicit ") + coremlLayoutName(transposed);
    const std::string what =
        (decode ? "decode_kv" + std::to_string(kvLen) : "prefill_s" + std::to_string(prefillSeq)) + spelling;
    // The build's plan: a 64-token scout is a first build, and predicts this
    // spelling's 512-token prompt at eight times its own (the same weights
    // over eight times the rows, mlPredictRowsCreateUs) and its token at its
    // own; with no scout, nothing here predicts the point and it is a first
    // build.
    const std::string scoutKey = "prefill_s" + std::to_string(kScoutSeq) + spelling;
    xpupeak::MlBuild build(
        {"transformer-block", v.label, what,
         decode ? xpupeak::mlBlockSize(spelling.substr(1), kDModel, kHeads, kFfnHidden, 1, (double)kvLen,
                                       (double)kvLen)
                : xpupeak::mlBlockSize(spelling.substr(1), kDModel, kHeads, kFfnHidden, (double)prefillSeq,
                                       (double)prefillSeq, 0.0)},
        (!decode && prefillSeq == kScoutSeq)
            ? xpupeak::MlBuildPlan::first(xpupeak::kMlMaxBlockCreateUs)
            : xpupeak::mlPlanFrom("transformer-block", v.label, scoutKey,
                                  decode ? 1.0
                                         : xpupeak::mlPredictRowsCreateUs(1.0, (double)prefillSeq / kScoutSeq),
                                  xpupeak::kMlMaxBlockCreateUs));
    if (build.refused())
    {
      pt.error = build.reason();
      pt.status = build.status();
      pt.capped = true;
      return;
    }
    const CoremlProgram prog = coremlBlockModel(spec, sh);
    std::unique_ptr<CoremlSession> s;
    build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
    if (!s)
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: %s create failed: %s\n", dev.displayName.c_str(), v.label,
                   what.c_str(), err.c_str());
      pt.error = err;
      pt.status = ResultStatus::Unsupported;
      return;
    }
    pt.createUs = coremlCreateUs(*s);   // the race's tie rule weighs it
    if (!s->onDevice())
    {
      pt.error = coremlOffDeviceReason(dev, *s);
      pt.status = ResultStatus::Unsupported;
      pt.plannerDeclined = s->offDeviceCapable();
      XPUPEAK_VLOG("transformer-block[%s/%s]: %s %s\n", dev.displayName.c_str(), v.label, what.c_str(),
                   pt.error.c_str());
      return;
    }
    // A fixed point built past its cap is refused, its build paid.
    if (build.overran())
    {
      pt.error = build.reason();
      pt.status = build.status();
      pt.capped = true;
      return;
    }
    const int act = coremlActDtype(sp.w);
    if (!coremlBindScalar(*s, "s", act == CML_BF16 ? CML_FP16 : act, err))
    {
      pt.error = err;
      pt.status = ResultStatus::Error;
      return;
    }
    auto m = coremlMeasure(*s, warmupCount, kBlockBudgetUs, forceIters, specifiedIters);
    if (m.meanUs <= 0.0)
    {
      pt.error = m.error.empty() ? "run failed" : m.error;
      pt.status = m.status;
      return;
    }
    // What the timed runs computed.  A wrong answer withholds this point
    // alone: each point is its own graph and its own row.
    const std::string wrong = coremlNonFiniteReason(
        *s, "Yr", act,
        (decode ? "for one token against " + std::to_string(kvLen) + " of context"
                : "for a " + std::to_string(prefillSeq) + "-token prompt") +
            ", weights stored " + coremlLayoutName(transposed));
    if (!wrong.empty())
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label, wrong.c_str());
      pt.error = wrong;
      pt.status = ResultStatus::Error;
      pt.wrong = true;
      return;
    }
    pt.us = m.meanUs;
    pt.status = ResultStatus::Ok;
    pt.glue = coremlGlueNote(*s);
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s %.1f us\n", dev.displayName.c_str(), v.label, what.c_str(),
                 m.meanUs);
  };

  // One spelling at one point, its layouts raced (CoremlLayoutRace): each
  // weight layout the shape's race still runs is built and timed, and the
  // faster stands for the spelling.  A wrong answer from either withholds
  // it.  A layout that fails where the other runs leaves the race; where
  // both fail, the spelling reports it.
  auto measureLayouts = [&](const Variant &v, const Spelling &sp, bool decode, int64_t kvLen, int64_t prefillSeq,
                            CoremlLayoutRace &race, Point &pt)
  {
    Point one[2];
    bool tried[2] = {false, false};
    for (int t = 0; t < 2; t++)
    {
      if (!race.runs(t) || xpupeak::cancelRequested())
        continue;
      tried[t] = true;
      measureOne(v, sp, decode, kvLen, prefillSeq, t, one[t]);
      if (one[t].wrong)
      {
        pt = one[t];
        return;
      }
    }
    const bool ok[2] = {one[0].us > 0.0, one[1].us > 0.0};
    if (ok[0] && ok[1])
    {
      const double rate[2] = {1.0 / one[0].us, 1.0 / one[1].us};
      const double createUs[2] = {one[0].createUs, one[1].createUs};
      race.settle(rate, createUs);
      const bool t = one[1].us < one[0].us;
      pt = one[t];
      pt.slowestUs = one[!t].us;
      return;
    }
    if (ok[0] || ok[1])
    {
      const bool t = ok[1];
      if (tried[!t] && !one[!t].plannerDeclined && !one[!t].capped)
        race.drop(!t);
      pt = one[t];
      pt.slowestUs = pt.us;
      return;
    }
    // Neither ran.  The planner's size decision first, since it settles
    // nothing about the other point; then [in, out]'s reason.
    if (tried[1] && (one[1].plannerDeclined || !tried[0]))
      pt = one[1];
    else
      pt = one[0];
  };

  // The decode race of a spelling starts where its prefill one ended when
  // that was the same program either way (CoremlLayoutRace::nextShape), and
  // fresh when not.
  auto decodeRace = [&](SpellingState &ss) -> CoremlLayoutRace &
  {
    if (!ss.decodeRaceSet)
    {
      ss.decodeRace = ss.prefillRace.nextShape();
      for (int t = 0; t < 2; t++)
        if (ss.wrongLayout[t])
          ss.decodeRace.drop(t);
      ss.decodeRaceSet = true;
    }
    return ss.decodeRace;
  };

  // One point in every spelling the variant runs: the fastest stands for
  // it -- a tie keeps the first listed unless another was ready to run
  // twice as fast, FormRace's rule.  A NaN from any spelling withholds the
  // point: another spelling is no alibi for the unit.  A `scout` point is
  // timed on copies of the prompt's races, so a 64-token pass settles
  // nothing about the 512-token one.
  auto measurePoint = [&](const Variant &v, VariantResult &vr, bool decode, int64_t kvLen, int64_t prefillSeq,
                          bool scout, Point &pt)
  {
    const size_t n = vr.spellings.size();
    std::vector<Point> one(n);
    std::vector<bool> ran(n, false);
    for (size_t i = 0; i < n; i++)
    {
      SpellingState &ss = vr.spellings[i];
      if (!ss.usable || (decode ? ss.refused : !ss.unproven.empty()) || xpupeak::cancelRequested())
        continue;
      CoremlLayoutRace scratch = ss.prefillRace;
      CoremlLayoutRace &race = scout ? scratch : decode ? decodeRace(ss) : ss.prefillRace;
      measureLayouts(v, ss.sp, decode, kvLen, prefillSeq, race, one[i]);
      one[i].spelling = i;
      ran[i] = true;
      if (one[i].wrong)
      {
        pt = one[i];
        return;
      }
    }
    size_t w = n;
    for (size_t i = 0; i < n; i++)
    {
      if (!ran[i] || one[i].us <= 0.0)
        continue;
      if (w == n || one[w].us > one[i].us * xpupeak::kFormRaceTie ||
          (one[i].us * xpupeak::kFormRaceTie >= one[w].us &&
           one[w].createUs >= one[i].createUs * xpupeak::kFormRaceBuildGap))
        w = i;
    }
    // A spelling the unit cannot run in this form -- not one the planner
    // kept back for its size -- is not asked again at the token.
    if (!decode && !scout)
      for (size_t i = 0; i < n; i++)
        if (ran[i] && one[i].us <= 0.0 && one[i].status == ResultStatus::Unsupported && !one[i].plannerDeclined &&
            !one[i].capped)
          vr.spellings[i].refused = true;
    if (w != n)
    {
      pt = one[w];
      for (size_t i = 0; i < n; i++)
        if (ran[i] && one[i].us > 0.0)
          pt.slowestUs = std::max(pt.slowestUs, one[i].slowestUs);
      return;
    }
    // None ran: the planner's size decision first, then the first spelling
    // that tried.
    size_t r = n;
    bool declined = false, refused = true;
    for (size_t i = 0; i < n; i++)
      if (ran[i])
      {
        declined = declined || one[i].plannerDeclined;
        refused = refused && one[i].status == ResultStatus::Unsupported && !one[i].plannerDeclined &&
                  !one[i].capped;
        if (r == n || (one[i].plannerDeclined && !one[r].plannerDeclined))
          r = i;
      }
    if (r == n)
    {
      pt.status = ResultStatus::Error;
      pt.error = "no spelling of the block ran";
      return;
    }
    pt = one[r];
    pt.plannerDeclined = declined;
    pt.refused = refused;
  };

  // Core ML's compiler crashes -- a segfault inside BNNS's graph compiler,
  // reached through Espresso's CPU-backend lowering pass -- on the block's
  // decode form on macOS 27.0 (26A428): on the CPU compute unit for every
  // weight format (int4_weight's kv2048 point compiled, a longer context's
  // did not), on the GPU unit for fp16 weights, whose M=1 projections the
  // planner hands to BNNS.  Prefill of the same block compiles everywhere,
  // the Neural Engine (which takes the whole graph, so BNNS never compiles
  // it) runs every form, and the same build ran clean on 26.6.  A crash in a
  // system library cannot be caught, so on that OS those rows are not asked
  // for; lift the fence when a release fixes it.
  auto decodeFence = [&](const Variant &v) -> std::string {
    if (coremlOsMajorVersion() < 27 || dev.kind == CoremlDeviceKind::NeuralEngine)
      return std::string();
    if (dev.kind == CoremlDeviceKind::Cpu || v.w == CoremlWeight::Fp16)
      return "Core ML's compiler crashes (a segfault in BNNS graph compilation, macOS 27) on the "
             "block's decode form for this compute unit, so only prefill is sent to it";
    return std::string();
  };

  // Everything that has to be true before a variant is worth timing: the OS
  // accepts a spelling of its format, some layout of it answers right, and
  // the fixed geometry fits.  The prompt, timed next, is what settles
  // whether the unit takes it (measurePrefill).
  auto validateVariant = [&](const Variant &v, VariantResult &vr) -> bool
  {
    if (vr.usable || !vr.skipReason.empty())
      return vr.usable;
    uint64_t wBytes = 0;
    for (const Spelling &sp : spellingsOf(v, spec))
    {
      SpellingState ss;
      ss.sp = sp;
      wBytes = std::max(wBytes, weightBytes(sp.w));
      if (coremlSpecForWeight(sp.w) > spec)
      {
        ss.usable = false;
        ss.skipReason = "needs " + coremlOsForSpec(coremlSpecForWeight(sp.w)) + " (model specification " +
                        std::to_string(coremlSpecForWeight(sp.w)) + "); this OS accepts " + std::to_string(spec);
      }
      else
      {
        // A layout whose answer for the format is wrong leaves both races
        // (wrongAnswer, numeric_error.cpp), and a spelling with no layout
        // that answers right has no rate worth publishing.
        std::string wrongWhy[2];
        for (int t = 0; t < 2; t++)
          wrongWhy[t] = wrongAnswer(dev, sp.w, t);
        if (!wrongWhy[0].empty() && !wrongWhy[1].empty())
        {
          const int read = answerCheck(dev, sp.w).read;
          XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label,
                       wrongWhy[read == 1].c_str());
          ss.usable = false;
          ss.skipReason = wrongWhy[read == 1];
          ss.skipStatus = ResultStatus::Error;
        }
        else
          for (int t = 0; t < 2; t++)
            if (!wrongWhy[t].empty())
            {
              XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label, wrongWhy[t].c_str());
              ss.wrongLayout[t] = true;
              ss.prefillRace.drop(t);
              ss.wrongNote = std::string("; ") + coremlLayoutName(t) + " answered wrong";
            }
        // And the prompt runs only the layouts whose answer is the format's
        // arithmetic, where it claims one.
        std::string why[2];
        for (int t = 0; ss.usable && t < 2; t++)
          if (!ss.wrongLayout[t])
            why[t] = unprovenAnswer(dev, sp.w, t);
        for (int t = 0; t < 2; t++)
          if (!why[t].empty())
          {
            ss.prefillRace.drop(t);
            ss.unprovenNote = std::string("; ") + coremlLayoutName(t) + " was not proven int8";
            if (!ss.prefillRace.runs(!t))
              ss.unproven = why[0].empty() ? why[1] : why[0];
          }
      }
      vr.spellings.push_back(ss);
    }
    const SpellingState *usable = nullptr;
    for (const SpellingState &ss : vr.spellings)
      if (ss.usable && !usable)
        usable = &ss;
    if (!usable)
    {
      vr.skipReason = vr.spellings.front().skipReason;
      vr.skipStatus = vr.spellings.front().skipStatus;
      return false;
    }
    {
      const uint64_t needed = wBytes + kvBytes(v.w, kDecodeKv) +
                              (64ull << 20) * coremlElemBytes(coremlActDtype(v.w), 1) / 2;
      const uint64_t budget = xpupeak::memoryBudget(~0ull, 8);
      if (budget && budget < needed)
      {
        vr.skipReason = "not enough memory for the canonical block; its geometry is fixed so the "
                        "numbers stay comparable, and a smaller layer would not be the same test";
        return false;
      }
    }
    vr.usable = true;
    return true;
  };

  // Why no spelling of the variant may stand for its format's prompt, or
  // empty while one may.
  auto promptUnproven = [](const VariantResult &vr) -> std::string
  {
    std::string why;
    for (const SpellingState &ss : vr.spellings)
      if (ss.usable)
      {
        if (ss.unproven.empty())
          return std::string();
        if (why.empty())
          why = ss.unproven;
      }
    return why;
  };

  double refPrefillRate = 0.0, refDecodeRate = 0.0;
  // Why a point whose one pass is `flops` at `rate` (flops per microsecond,
  // from the last point timed; 0 before any) is not worth timing, or empty
  // when it is: past the whole budget for measuring it, or on a GPU past what
  // one prediction may keep the device busy.  `what` is "one pass" or "one
  // token".
  auto tooSlow = [&](double flops, double rate, const char *what) -> std::string
  {
    if (rate <= 0.0)
      return std::string();
    const double us = flops / rate;
    if (us > (double)kBlockBudgetUs)
      return std::string(what) + " would take about " + std::to_string((long long)(us / 1.0e6)) +
             " s on this compute unit, too slow to measure";
    if (runCapUs > 0.0 && us > runCapUs)
    {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%.1f", us / 1.0e6);
      return std::string(what) + " would keep this GPU busy for about " + buf +
             " s, longer than --max-time-ml-gpu lets one run hold it -- a driver may reset a GPU held longer";
    }
    return std::string();
  };

  // The rate a prompt is predicted from.  Off a GPU, the last point timed,
  // whichever variant's.  On a GPU that rate only with kBorrowedRateMargin
  // of room under the cap: formats run several times apart, and so do
  // layouts, and a 512-token pass predicted from another's rate can hold a
  // GPU far longer than one prediction may.  Nearer, or with no rate yet,
  // the variant's own 64-token scout, at the slowest spelling and layout,
  // since every one runs at the prompt.  A scout the unit refuses settles
  // the variant (`refused`); one that fails otherwise leaves the borrowed
  // rate.
  auto promptRate = [&](const Variant &v, VariantResult &vr, Point &refused) -> double
  {
    const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
    if (runCapUs <= 0.0 || xpupeak::cancelRequested() ||
        (refPrefillRate > 0.0 && flops / refPrefillRate * kBorrowedRateMargin <= runCapUs))
      return refPrefillRate;
    Point scout;
    measurePoint(v, vr, false, kDecodeKv, kScoutSeq, /*scout=*/true, scout);
    if (scout.us <= 0.0)
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout failed: %s\n", dev.displayName.c_str(), v.label,
                   (long long)kScoutSeq, scout.error.c_str());
      if (scout.refused)
      {
        refused = scout;
        refused.error = "refused at the " + std::to_string(kScoutSeq) + "-token scout: " + scout.error;
      }
      return refPrefillRate;
    }
    const double rate = blockFlops(kScoutSeq, kScoutSeq) / scout.slowestUs;
    XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout %.1f ms at the slowest form, predicting %.2f s "
                 "for prefill_s%lld\n",
                 dev.displayName.c_str(), v.label, (long long)kScoutSeq, scout.slowestUs / 1.0e3,
                 flops / rate / 1.0e6, (long long)kPrefillSeq);
    return rate;
  };

  // The prompt, once per variant.  The unit refusing every spelling of it
  // -- not the planner's size decision, not a prediction past a bound, not a
  // run that failed -- refuses the format, and the token reports the same.
  auto measurePrefill = [&](const Variant &v, VariantResult &vr)
  {
    if (vr.prefillDone)
      return;
    vr.prefillDone = true;
    Point &pt = vr.prefill;
    if (const std::string why = promptUnproven(vr); !why.empty())
    {
      // Only the prompt's row is withheld: the token still runs.
      pt.status = ResultStatus::Unsupported;
      pt.error = why;
      return;
    }
    const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
    Point refused;
    const double rate = promptRate(v, vr, refused);
    if (!refused.error.empty())
      pt = refused;
    else if (std::string slow = tooSlow(flops, rate, "one pass"); !slow.empty())
    {
      pt.status = ResultStatus::Error;
      pt.error = slow;
      pt.slow = true;
    }
    else
    {
      measurePoint(v, vr, false, kDecodeKv, kPrefillSeq, /*scout=*/false, pt);
      if (pt.us > 0.0)
        refPrefillRate = flops / pt.us;
    }
    if (pt.us <= 0.0 && pt.refused)
    {
      vr.usable = false;
      vr.skipReason = pt.error;
      vr.skipStatus = pt.status;
    }
  };

  auto measureDecode = [&](const Variant &v, VariantResult &vr)
  {
    if (vr.decodeDone)
      return;
    vr.decodeDone = true;
    Point &pt = vr.decode;
    const double flops = blockFlops(1, kDecodeKv);
    if (const std::string fence = decodeFence(v); !fence.empty())
    {
      pt.status = ResultStatus::Unsupported;
      pt.error = fence;
    }
    else if (std::string slow = tooSlow(flops, refDecodeRate, "one token"); !slow.empty())
    {
      pt.status = ResultStatus::Error;
      pt.error = slow;
    }
    else
    {
      measurePoint(v, vr, true, kDecodeKv, kPrefillSeq, /*scout=*/false, pt);
      if (pt.us > 0.0)
        refDecodeRate = flops / pt.us;
    }
  };

  // One reading's dims: its spelling's weight format (coremlWeightDims, whose
  // `quant` names the encoding), its phase and context -- the prompt's
  // tokens, or the cache's -- and how attention is spelled: Core ML's fused
  // op where this OS has one and the spelling uses it (shapeFor), matmul,
  // softmax and matmul otherwise.
  auto pointDims = [&](const Spelling &sp, xpupeak::dim::Phase phase, int64_t context) {
    Dims d = coremlWeightDims(sp.w);
    d.set({xpupeak::Dim::Phase, phase});
    d.set({xpupeak::Dim::Context, context});
    d.set({xpupeak::Dim::Form, (spec >= 9 && !sp.explicitAttention) ? "sdpa" : "explicit"});
    return d;
  };

  // One reading's id (reading_id.h): its format's word.  Each test holds one
  // point, which its title names, and the spelling is a race's winner, which
  // names nothing.
  auto pointId = [&](const Dims &d) { return xpupeak::readingId(d, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}); };

  // The spelling a point is, for a row's description: the one the variant
  // reports where it races more than one.
  auto spellingOf = [&](const VariantResult &vr, const Point &pt) -> const SpellingState * {
    return pt.spelling < vr.spellings.size() ? &vr.spellings[pt.spelling] : nullptr;
  };
  auto spellingClause = [&](const VariantResult &vr, const Spelling &sp) -> std::string
  {
    bool attention = false, weights = false;
    for (const SpellingState &o : vr.spellings)
    {
      attention = attention || o.sp.explicitAttention != sp.explicitAttention;
      weights = weights || o.sp.w != sp.w;
    }
    std::string s;
    if (weights)
      s += sp.w == CoremlWeight::Int4Lut ? ", stored as indices into a 16-entry table per matrix"
                                         : ", stored in blocks of 32 with a scale each";
    if (attention)
      s += sp.explicitAttention ? ", attention spelled out (matmul, softmax, matmul) over a pre-transposed key cache"
                                : ", attention as Core ML's fused op";
    return s;
  };
  // The clause on the winning spelling and the layout its weights were
  // stored in (CoremlLayoutRace); the spelling's wrongNote says which
  // layout's wrong answer kept it out of the race.
  auto formNote = [&](const VariantResult &vr, const Point &pt) -> std::string
  {
    const SpellingState *ss = spellingOf(vr, pt);
    if (!ss)
      return std::string();
    return spellingClause(vr, ss->sp) + ", weights stored " + coremlLayoutName(pt.transposed) + ss->wrongNote;
  };
  // The dims of a row: its point's spelling, or the variant's first where
  // it has none.
  auto rowDims = [&](const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
                     int64_t context) {
    const SpellingState *ss = pt ? spellingOf(vr, *pt) : nullptr;
    if (ss)
      return pointDims(ss->sp, phase, context);
    return pointDims(spellingsOf(v, spec).front(), phase, context);
  };

  // An fp32 row the unit multiplied in something narrower says so, by the
  // answer in the layout that ran (xpupeak::markFp32Reduced).
  auto markReduced = [&](logger::EmitOptions &o, const Variant &v, const Point &pt, const std::string &note) {
    if (v.w == CoremlWeight::Fp32)
      xpupeak::markFp32Reduced(o.dims, o.description, note,
                               answerCheck(dev, CoremlWeight::Fp32).layout[pt.transposed ? 1 : 0],
                               "this compute unit's");
  };

  auto emitPrefillTo = [&](logger::TestScope &test, const Variant &v, const VariantResult &vr)
  {
    const std::string prompt = std::string(v.note) + "  A " + std::to_string(kPrefillSeq) + "-token prompt";
    const Point *pt = vr.prefillDone ? &vr.prefill : nullptr;
    logger::EmitOptions o;
    o.description = prompt + ".";
    o.dims = rowDims(v, vr, pt, xpupeak::dim::Phase::Prefill, kPrefillSeq);
    const std::string metric = pointId(o.dims);
    if (v.unit)
      o.unit = v.unit;
    if (!vr.usable)
    {
      test.skip(metric, vr.skipStatus, vr.skipReason, o);
      return;
    }
    if (!pt)
      return; // cancelled before it was reached
    if (pt->us > 0.0)
    {
      const SpellingState *ss = spellingOf(vr, *pt);
      const CoremlWeight w = ss ? ss->sp.w : v.w;
      o.description = prompt + formNote(vr, *pt) + (ss ? ss->unprovenNote : std::string()) + pt->glue + ".";
      // What the projections' answer shows of the kernel, in the layout the
      // point ran.
      bool integer = v.unit != nullptr;
      if (w == CoremlWeight::Int8Qdq)
        o.description += "  " + xpupeak::provenKernel("int8", proof(dev, w, pt->transposed));
      else if (w == CoremlWeight::Fp16)
      {
        const xpupeak::TotalProof &sum = runningTotal(dev, pt->transposed);
        o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(sum, xpupeak::DType::Fp16)});
        o.description += "  " + xpupeak::floatKernel(sum, "fp16");
      }
      else if (coremlWeightOnly(w))
      {
        const xpupeak::MultiplyShown shown = weightOnlyKernel(dev, w, pt->transposed);
        integer = shown.integer();
        o.description += "  " + xpupeak::nameWeightOnly(shown, o.dims, xpupeak::DType::Fp16, "The projections'",
                                                        [&]() -> const xpupeak::TotalProof & {
                                                          return runningTotal(dev, w, pt->transposed);
                                                        });
      }
      if (integer)
        o.unit = "ops";
      markReduced(o, v, *pt, v.note);
      const double count = integer ? projectionFlops(kPrefillSeq) : blockFlops(kPrefillSeq, kPrefillSeq);
      test.emit(pointId(o.dims), (float)(count * 1.0e6 / pt->us), o);
    }
    else
      test.skip(metric, pt->status, pt->error, o);
  };

  // Revision 2 (3.0.1) for the prompt test: a prompt longer than the seed
  // enters through a 64-wide seed widened by one uncounted multiply, where
  // 3.0.0 scaled the whole input.  Decode's one row never had a seed.
  // Revision 3 (4.0.0): an ops row counts its integer projections alone, 4%
  // under the whole layer, whose attention is floating point.
  // A pass is fixed work, so the description states it: a duration is the
  // count over the rate.
  char passOps[32], projectionOps[32];
  std::snprintf(passOps, sizeof passOps, "%.1f", blockFlops(kPrefillSeq, kPrefillSeq) / 1.0e9);
  std::snprintf(projectionOps, sizeof projectionOps, "%.1f", projectionFlops(kPrefillSeq) / 1.0e9);
  logger::TestSpec prefillSpec = {"flops",
      std::string("Prompt processing through one 2048-wide, 16-head decoder block (SwiGLU "
                  "feed-forward, 50.6M parameters) at each precision a model ships in -- what "
                  "sets time to the first token.  One pass over a ") +
          std::to_string(kPrefillSeq) + "-token prompt is " + passOps +
          " billion operations, every matmul's multiplies and adds; a row in OPS counts the " + projectionOps +
          " billion of its integer projections, as attention stays in floating point.  " +
          (spec >= 9 ? "Attention is Core ML's fused op, raced in fp16 against attention spelled out"
                     : "Attention is explicit matmul, softmax and matmul") +
          ", and the compute plan confirms the block ran on this unit.",
      TestShape::Heterogeneous, "data type"};
  prefillSpec.revision = 3;
  prefillSpec.facet = xpupeak::TestFacet::Prefill;
  logger::TestSpec prefillOpsSpec = {"ops",
      prefillSpec.description, TestShape::Heterogeneous, "data type"};
  prefillOpsSpec.revision = 3;
  prefillOpsSpec.facet = xpupeak::TestFacet::Prefill;
  // Revision 2 (3.0.1): every point races the two weight layouts
  // (CoremlLayoutRace), where 3.0.0 stored one per unit -- the M1 Pro GPU's
  // blockwise int4 decode went from 18.7 GB/s to 48.6.
  logger::TestSpec decodeSpec = {"bps",
      "Weight-streaming rate of the same block generating one token at 2048 context, counting "
      "the bytes each format's weights and cache are stored in.  A row is named for that storage "
      "and says nothing of what multiplied it.  A narrow-weight row far below fp16 means this "
      "compute unit unpacks the weights to full width first.",
      TestShape::Heterogeneous, "data type"};
  decodeSpec.revision = 2;
  decodeSpec.facet = xpupeak::TestFacet::Decode;

  // ---- Prefill, flops and ops ----------------------------------------------
  for (const bool ops : {false, true})
  {
    auto test = currentDeviceScope->beginTest(ops ? prefillOpsSpec : prefillSpec);
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested())
        break;
      const Variant &v = kVariants[vi];
      if ((v.unit != nullptr) != ops)
        continue;
      VariantResult &vr = results[vi];
      if (validateVariant(v, vr))
      {
        measurePrefill(v, vr);
        if (!ops && vr.prefill.us > 0.0)
          refDecodeRate = blockFlops(kPrefillSeq, kPrefillSeq) / vr.prefill.us;
      }
      emitPrefillTo(test, v, vr);
    }
    test.end();
  }

  // ---- Decode --------------------------------------------------------------
  {
    auto test = currentDeviceScope->beginTest(decodeSpec);
    const Point *fp16Decode = nullptr;   // the reference row's point, once measured
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested())
        break;
      const Variant &v = kVariants[vi];
      VariantResult &vr = results[vi];
      if (vr.usable)
        measureDecode(v, vr);
      const Point *pt = vr.decodeDone ? &vr.decode : nullptr;
      const SpellingState *ss = pt ? spellingOf(vr, *pt) : nullptr;
      const CoremlWeight w = ss ? ss->sp.w : v.w;
      uint64_t wBytes = weightBytes(w);
      uint64_t kvB = kvBytes(w, kDecodeKv);
      // fp32 on a unit that holds it at half width moves two bytes an
      // element, and that is what the row is credited with
      // (xpupeak::fp32HeldNarrow) -- the LiteRT and ONNX blocks' rule.  The
      // fp16 row is the same block over as many elements, so its time is the
      // same-shape comparison, and the accuracy check, asked only once the
      // times agree, says whether the arithmetic was rounded too.  No Apple
      // unit has: the Neural Engine refuses fp32, and the GPU and CPU answer
      // fp32 within a part per million.
      std::string narrowed;
      if (w == CoremlWeight::Fp32 && pt && pt->us > 0.0 && fp16Decode && fp16Decode->us > 0.0)
      {
        xpupeak::Fp32Width width;
        width.sameShapeTimeRatio = pt->us / fp16Decode->us;
        if (xpupeak::fp32SameTime(width))
          width.fp32Ppm = answerCheck(dev, w).layout[pt->transposed ? 1 : 0].ppm;
        if (xpupeak::fp32HeldNarrow(width))
        {
          wBytes /= 2;
          kvB /= 2;
          narrowed = xpupeak::fp32HeldNarrowEvidence(width, "this compute unit");
        }
      }
      const std::string token = std::string(v.stored) + "  One token at 2048 context: " +
                                std::to_string((unsigned long long)(wBytes >> 20)) + " MB of weights, " +
                                std::to_string((unsigned long long)(kvB >> 20)) + " MB of cache";
      logger::EmitOptions o;
      o.description = token + ".";
      o.dims = rowDims(v, vr, pt, xpupeak::dim::Phase::Decode, kDecodeKv);
      const std::string metric = pointId(o.dims);
      if (!validateVariant(v, vr))
      {
        test.skip(metric, vr.skipStatus, vr.skipReason, o);
        continue;
      }
      if (!pt)
        continue; // cancelled before it was reached
      if (pt->us > 0.0)
      {
        o.description = token + formNote(vr, *pt) + pt->glue + narrowed + ".";
        markReduced(o, v, *pt, std::string());
        test.emit(pointId(o.dims), (float)((double)(wBytes + kvB) / (pt->us * 1.0e-6)), o);
      }
      else
        test.skip(metric, pt->status, pt->error, o);
      if (w == CoremlWeight::Fp16)
        fp16Decode = pt;
    }
    test.end();
  }

  return 0;
}

#endif // ENABLE_COREML
