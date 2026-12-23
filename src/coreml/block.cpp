#ifdef ENABLE_COREML

// transformer-block: one fixed transformer decoder block through Core ML, run
// in the two regimes that bound all LLM inference, at each precision a language
// model ships in -- the rung above a raw matmul peak and below tokens per
// second, on the compute unit this device row names.
//
//   prefill (a 512-token prompt at once)   compute-bound -> effective FLOPS
//   decode  (1 token, 2048 of context)     memory-bound  -> effective B/s
//
// Geometry, points and reporting are the three ML backends'
// (include/common/ml/ml_block.h), so a Core ML row divides by an ONNX one:
// one prompt and one context, one row each per format.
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
#include <common/ml/ml_block.h>

#include <algorithm>
#include <string>
#include <vector>

using namespace xpupeak::ml_block;

namespace
{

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

struct Point : RacedPoint
{
  std::string glue;   // negligible operations the plan placed elsewhere
  // The plan sent the work elsewhere though this unit could run it: the
  // planner's size decision, which says nothing about the variant's other
  // point, and is no refusal.
  bool plannerDeclined = false;
  bool transposed = false;    // the weight layout `us` was measured in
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
  setGeometry(sh, decode, kvLen, prefillSeq);
  sh.weights = sp.w;
  sh.fusedAttention = spec >= 9 && !sp.explicitAttention;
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
    const std::string what = pointKey(decode, kvLen, prefillSeq) + spelling;
    xpupeak::MlBuild build(
        {"transformer-block", v.label, what, pointSize(spelling.substr(1), decode, kvLen, prefillSeq)},
        pointPlan(v.label, spelling, decode, prefillSeq, xpupeak::kMlMaxBlockCreateUs));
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
      pt.nonFinite = true;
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
      if (one[t].nonFinite)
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
      if (one[i].nonFinite)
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
      const uint64_t elem = coremlElemBytes(coremlActDtype(v.w), 1);
      const uint64_t budget = memoryLimit();
      if (budget && budget < wBytes + stateBytes(elem, elem))
      {
        vr.skipReason = kTooLarge;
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
  // The rate a prompt is predicted from (borrowsRate, scoutRate): the last
  // point's, or the variant's own 64-token scout at the slowest spelling and
  // layout.  A scout the unit refuses settles the variant (`refused`).
  auto promptRate = [&](const Variant &v, VariantResult &vr, Point &refused) -> double
  {
    if (borrowsRate(refPrefillRate, runCapUs))
      return refPrefillRate;
    Point scout;
    measurePoint(v, vr, false, kDecodeKv, kScoutSeq, /*scout=*/true, scout);
    return scoutRate(scout, refPrefillRate, dev.displayName.c_str(), v.label, refused);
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
    else if (std::string slow = tooSlow(flops, rate, runCapUs, "one pass", "this compute unit"); !slow.empty())
    {
      pt.status = ResultStatus::Error;
      pt.error = slow;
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
    else if (std::string slow = tooSlow(flops, refDecodeRate, runCapUs, "one token", "this compute unit"); !slow.empty())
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
  // The dims of a row (pointDims): its point's spelling, or the variant's
  // first where it has none.  `quant` names the encoding, and attention is
  // Core ML's fused op where this OS has one and the spelling uses it
  // (shapeFor).
  auto rowDims = [&](const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
                     int64_t context) {
    const SpellingState *ss = pt ? spellingOf(vr, *pt) : nullptr;
    const Spelling sp = ss ? ss->sp : spellingsOf(v, spec).front();
    return pointDims(coremlWeightDims(sp.w), phase, context, spec >= 9 && !sp.explicitAttention);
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

  const std::string closing =
      std::string(spec >= 9 ? "  Attention is Core ML's fused op, raced in fp16 against attention spelled out"
                            : "  Attention is explicit matmul, softmax and matmul") +
      ", and the compute plan confirms the block ran on this unit.";

  // ---- Prefill, flops and ops ----------------------------------------------
  for (const bool ops : {false, true})
  {
    auto test = currentDeviceScope->beginTest(prefillSpec(ops, closing, "data type"));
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
    auto test = currentDeviceScope->beginTest(decodeSpec("and cache are stored in", "this compute unit", "data type"));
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
      uint64_t kvB = kvBytes(kDecodeKv, coremlElemBytes(coremlActDtype(w), 1));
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
      const std::string token = tokenNote(v.stored, wBytes, kvB);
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
