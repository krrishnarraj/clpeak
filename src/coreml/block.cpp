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
#include <memory>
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

  // The decode race starts where the prefill one ended when that was the
  // same program either way (CoremlLayoutRace::nextShape), and fresh when
  // not.
  CoremlLayoutRace &tokenRace()
  {
    if (!decodeRaceSet)
    {
      decodeRace = prefillRace.nextShape();
      for (int t = 0; t < 2; t++)
        if (wrongLayout[t])
          decodeRace.drop(t);
      decodeRaceSet = true;
    }
    return decodeRace;
  }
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

// Why no spelling of the variant may stand for its format's prompt, or
// empty while one may.
std::string promptUnproven(const VariantResult &vr)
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
}

// The spelling a point is, for a row's description: the one the variant
// reports where it races more than one.
const SpellingState *spellingOf(const VariantResult &vr, const Point &pt)
{
  return pt.spelling < vr.spellings.size() ? &vr.spellings[pt.spelling] : nullptr;
}

// What sets `sp` apart from the variant's other spellings.
std::string spellingClause(const VariantResult &vr, const Spelling &sp)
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
}

constexpr size_t kNVariants = sizeof(kVariants) / sizeof(kVariants[0]);

// The rows on one compute unit.
struct BlockRows
{
  CoreMLPeak &peak;
  const coreml_device_info_t &dev;
  const double runCapUs;   // the longest one prediction may hold a GPU (gpuRunCapUs), 0 elsewhere
  const int spec = coremlSpecVersion();

  VariantResult results[kNVariants];
  // The last points' rates, operations a microsecond, which predict the next
  // variant's (borrowsRate).
  double refPrefillRate = 0.0, refDecodeRate = 0.0;
  const Point *fp16Decode = nullptr;   // the reference row's token, once measured

  // The prompt's rows of one unit, and the token's.
  void prefill(logger::TestScope &test, bool ops);
  void decode(logger::TestScope &test);

  // Whether a variant is worth timing.
  bool validateVariant(const Variant &v, VariantResult &vr);
  SpellingState checkSpelling(const Variant &v, const Spelling &sp);
  std::string decodeFence(const Variant &v) const;

  // Timing a point: in one layout of one spelling, in a spelling's two
  // layouts, in every spelling.
  void timeForm(const Variant &v, const Spelling &sp, bool decode, int64_t prefillSeq, bool transposed, Point &pt);
  void raceLayouts(const Variant &v, const Spelling &sp, bool decode, int64_t prefillSeq, CoremlLayoutRace &race,
                   Point &pt);
  void raceForms(const Variant &v, VariantResult &vr, bool decode, int64_t prefillSeq, bool scout, Point &pt);
  double promptRate(const Variant &v, VariantResult &vr, Point &refused);
  void measurePrefill(const Variant &v, VariantResult &vr);
  void measureDecode(const Variant &v, VariantResult &vr);

  // Filing its rows.
  std::string formNote(const VariantResult &vr, const Point &pt) const;
  Dims rowDims(const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
               int64_t context) const;
  void markReduced(logger::EmitOptions &o, const Variant &v, const Point &pt, const std::string &note);
  bool nameKernel(CoremlWeight w, bool transposed, Dims &dims, std::string &says);
  void filePrefill(logger::TestScope &test, const Variant &v, const VariantResult &vr);
  std::string heldNarrow(const Point &pt);
  void fileDecode(logger::TestScope &test, const Variant &v, const VariantResult &vr);
};

// ── Whether a variant is worth timing ──────────────────────────────────────

// Everything that has to be true first: the OS accepts a spelling of its
// format, some layout of it answers right, and the fixed geometry fits.  The
// prompt, timed next, is what settles whether the unit takes it
// (measurePrefill).
bool BlockRows::validateVariant(const Variant &v, VariantResult &vr)
{
  if (vr.usable || !vr.skipReason.empty())
    return vr.usable;
  uint64_t wBytes = 0;
  for (const Spelling &sp : spellingsOf(v, spec))
  {
    wBytes = std::max(wBytes, weightBytes(sp.w));
    vr.spellings.push_back(checkSpelling(v, sp));
  }
  if (std::none_of(vr.spellings.begin(), vr.spellings.end(), [](const SpellingState &ss) { return ss.usable; }))
  {
    vr.skipReason = vr.spellings.front().skipReason;
    vr.skipStatus = vr.spellings.front().skipStatus;
    return false;
  }
  const uint64_t elem = coremlElemBytes(coremlActDtype(v.w), 1);
  const uint64_t budget = memoryLimit();
  if (budget && budget < wBytes + stateBytes(elem, elem))
  {
    vr.skipReason = kTooLarge;
    return false;
  }
  vr.usable = true;
  return true;
}

// Which of a spelling's layouts its two races start with, or why it has none.
SpellingState BlockRows::checkSpelling(const Variant &v, const Spelling &sp)
{
  SpellingState ss;
  ss.sp = sp;
  if (coremlSpecForWeight(sp.w) > spec)
  {
    ss.usable = false;
    ss.skipReason = "needs " + coremlOsForSpec(coremlSpecForWeight(sp.w)) + " (model specification " +
                    std::to_string(coremlSpecForWeight(sp.w)) + "); this OS accepts " + std::to_string(spec);
    return ss;
  }

  // A layout whose answer for the format is wrong leaves both races
  // (wrongAnswer, numeric_error.cpp), and a spelling with no layout
  // that answers right has no rate worth publishing.
  std::string wrongWhy[2];
  for (int t = 0; t < 2; t++)
    wrongWhy[t] = peak.wrongAnswer(dev, sp.w, t);
  if (!wrongWhy[0].empty() && !wrongWhy[1].empty())
  {
    const int read = peak.answerCheck(dev, sp.w).read;
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label,
                 wrongWhy[read == 1].c_str());
    ss.usable = false;
    ss.skipReason = wrongWhy[read == 1];
    ss.skipStatus = ResultStatus::Error;
    return ss;
  }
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
  for (int t = 0; t < 2; t++)
    if (!ss.wrongLayout[t])
      why[t] = peak.unprovenAnswer(dev, sp.w, t);
  for (int t = 0; t < 2; t++)
    if (!why[t].empty())
    {
      ss.prefillRace.drop(t);
      ss.unprovenNote = std::string("; ") + coremlLayoutName(t) + " was not proven int8";
      if (!ss.prefillRace.runs(!t))
        ss.unproven = why[0].empty() ? why[1] : why[0];
    }
  return ss;
}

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
std::string BlockRows::decodeFence(const Variant &v) const
{
  if (coremlOsMajorVersion() < 27 || dev.kind == CoremlDeviceKind::NeuralEngine)
    return std::string();
  if (dev.kind == CoremlDeviceKind::Cpu || v.w == CoremlWeight::Fp16)
    return "Core ML's compiler crashes (a segfault in BNNS graph compilation, macOS 27) on the "
           "block's decode form for this compute unit, so only prefill is sent to it";
  return std::string();
}

// ── Timing a point ─────────────────────────────────────────────────────────

// One regime end to end in one spelling with the weights stored one
// way: mean us per block, or negative with the point's status and error
// set.
void BlockRows::timeForm(const Variant &v, const Spelling &sp, bool decode, int64_t prefillSeq, bool transposed,
                         Point &pt)
{
  auto fail = [&](const std::string &why, ResultStatus status) {
    pt.error = why;
    pt.status = status;
  };
  std::string err;
  CoremlBlockShape sh = shapeFor(sp, decode, kDecodeKv, prefillSeq, spec);
  sh.transposedWeights = transposed;
  pt.transposed = transposed;
  const std::string spelling = " " + std::string(coremlWeightLabel(sp.w)) +
                               (sh.fusedAttention ? " sdpa " : " explicit ") + coremlLayoutName(transposed);
  const std::string what = pointKey(decode, kDecodeKv, prefillSeq) + spelling;
  xpupeak::MlBuild build(
      {"transformer-block", v.label, what, pointSize(spelling.substr(1), decode, kDecodeKv, prefillSeq)},
      pointPlan(v.label, spelling, decode, prefillSeq, xpupeak::kMlMaxBlockCreateUs));
  if (build.refused())
  {
    pt.capped = true;
    return fail(build.reason(), build.status());
  }
  const CoremlProgram prog = coremlBlockModel(spec, sh);
  std::unique_ptr<CoremlSession> s;
  build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!s)
  {
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s create failed: %s\n", dev.displayName.c_str(), v.label,
                 what.c_str(), err.c_str());
    return fail(err, ResultStatus::Unsupported);
  }
  pt.createUs = coremlCreateUs(*s);   // the race's tie rule weighs it
  if (!s->onDevice())
  {
    pt.plannerDeclined = s->offDeviceCapable();
    fail(coremlOffDeviceReason(dev, *s), ResultStatus::Unsupported);
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s %s\n", dev.displayName.c_str(), v.label, what.c_str(),
                 pt.error.c_str());
    return;
  }
  // A fixed point built past its cap is refused, its build paid.
  if (build.overran())
  {
    pt.capped = true;
    return fail(build.reason(), build.status());
  }

  const int act = coremlActDtype(sp.w);
  if (!coremlBindScalar(*s, "s", act == CML_BF16 ? CML_FP16 : act, err))
    return fail(err, ResultStatus::Error);
  auto m = coremlMeasure(*s, peak.warmupCount, kBlockBudgetUs, peak.forceIters, peak.specifiedIters);
  if (m.meanUs <= 0.0)
    return fail(m.error.empty() ? "run failed" : m.error, m.status);
  // What the timed runs computed.  A wrong answer withholds this point
  // alone: each point is its own graph and its own row.
  const std::string wrong = coremlNonFiniteReason(
      *s, "Yr", act,
      (decode ? "for one token against " + std::to_string(kDecodeKv) + " of context"
              : "for a " + std::to_string(prefillSeq) + "-token prompt") +
          ", weights stored " + coremlLayoutName(transposed));
  if (!wrong.empty())
  {
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label, wrong.c_str());
    pt.nonFinite = true;
    return fail(wrong, ResultStatus::Error);
  }
  pt.us = m.meanUs;
  pt.status = ResultStatus::Ok;
  pt.glue = coremlGlueNote(*s);
  XPUPEAK_VLOG("transformer-block[%s/%s]: %s %.1f us\n", dev.displayName.c_str(), v.label, what.c_str(),
               m.meanUs);
}

// One spelling at one point, its layouts raced (CoremlLayoutRace): each
// weight layout the shape's race still runs is built and timed, and the
// faster stands for the spelling.  A wrong answer from either withholds
// it.  A layout that fails where the other runs leaves the race; where
// both fail, the spelling reports it.
void BlockRows::raceLayouts(const Variant &v, const Spelling &sp, bool decode, int64_t prefillSeq,
                            CoremlLayoutRace &race, Point &pt)
{
  Point one[2];
  bool tried[2] = {false, false};
  for (int t = 0; t < 2; t++)
  {
    if (!race.runs(t) || xpupeak::cancelRequested())
      continue;
    tried[t] = true;
    timeForm(v, sp, decode, prefillSeq, t, one[t]);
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
}

// One point in every spelling the variant runs: the fastest stands for
// it -- a tie keeps the first listed unless another was ready to run
// twice as fast, FormRace's rule.  A NaN from any spelling withholds the
// point: another spelling is no alibi for the unit.  A `scout` point is
// timed on copies of the prompt's races, so a 64-token pass settles
// nothing about the 512-token one.
void BlockRows::raceForms(const Variant &v, VariantResult &vr, bool decode, int64_t prefillSeq, bool scout,
                          Point &pt)
{
  const size_t n = vr.spellings.size();
  std::vector<Point> one(n);
  std::vector<bool> ran(n, false);
  std::vector<double> rate(n, 0.0), build(n, 0.0);
  for (size_t i = 0; i < n; i++)
  {
    SpellingState &ss = vr.spellings[i];
    if (!ss.usable || (decode ? ss.refused : !ss.unproven.empty()) || xpupeak::cancelRequested())
      continue;
    CoremlLayoutRace scratch = ss.prefillRace;
    CoremlLayoutRace &race = scout ? scratch : decode ? ss.tokenRace() : ss.prefillRace;
    raceLayouts(v, ss.sp, decode, prefillSeq, race, one[i]);
    one[i].spelling = i;
    ran[i] = true;
    if (one[i].nonFinite)
    {
      pt = one[i];
      return;
    }
    if (one[i].us > 0.0)
    {
      rate[i] = 1.0 / one[i].us;
      build[i] = one[i].createUs;
    }
  }
  const size_t w = xpupeak::MultiFormRace::pick(rate, build);
  // Whether the unit cannot run a spelling in this form, which is not one the
  // planner kept back for its size.
  auto refused = [](const Point &p) {
    return p.status == ResultStatus::Unsupported && !p.plannerDeclined && !p.capped;
  };
  // Such a spelling is not asked again at the token.
  if (!decode && !scout)
    for (size_t i = 0; i < n; i++)
      if (ran[i] && one[i].us <= 0.0 && refused(one[i]))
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
  bool declined = false, allRefused = true;
  for (size_t i = 0; i < n; i++)
    if (ran[i])
    {
      declined = declined || one[i].plannerDeclined;
      allRefused = allRefused && refused(one[i]);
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
  pt.refused = allRefused;
}

// The rate a prompt is predicted from (borrowsRate, scoutRate): the last
// point's, or the variant's own 64-token scout at the slowest spelling and
// layout.  A scout the unit refuses settles the variant (`refused`).
double BlockRows::promptRate(const Variant &v, VariantResult &vr, Point &refused)
{
  if (borrowsRate(refPrefillRate, runCapUs))
    return refPrefillRate;
  Point scout;
  raceForms(v, vr, false, kScoutSeq, /*scout=*/true, scout);
  return scoutRate(scout, refPrefillRate, dev.displayName.c_str(), v.label, refused);
}

// The prompt, once per variant.  The unit refusing every spelling of it
// -- not the planner's size decision, not a prediction past a bound, not a
// run that failed -- refuses the format, and the token reports the same.
void BlockRows::measurePrefill(const Variant &v, VariantResult &vr)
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
    raceForms(v, vr, false, kPrefillSeq, /*scout=*/false, pt);
    if (pt.us > 0.0)
      refPrefillRate = flops / pt.us;
  }
  if (pt.us <= 0.0 && pt.refused)
  {
    vr.usable = false;
    vr.skipReason = pt.error;
    vr.skipStatus = pt.status;
  }
}

void BlockRows::measureDecode(const Variant &v, VariantResult &vr)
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
    raceForms(v, vr, true, kPrefillSeq, /*scout=*/false, pt);
    if (pt.us > 0.0)
      refDecodeRate = flops / pt.us;
  }
}

// ── What its rows say ──────────────────────────────────────────────────────

// The clause on the winning spelling and the layout its weights were
// stored in (CoremlLayoutRace); the spelling's wrongNote says which
// layout's wrong answer kept it out of the race.
std::string BlockRows::formNote(const VariantResult &vr, const Point &pt) const
{
  const SpellingState *ss = spellingOf(vr, pt);
  if (!ss)
    return std::string();
  return spellingClause(vr, ss->sp) + ", weights stored " + coremlLayoutName(pt.transposed) + ss->wrongNote;
}

// The dims of a row (pointDims): its point's spelling, or the variant's
// first where it has none.  `quant` names the encoding, and attention is
// Core ML's fused op where this OS has one and the spelling uses it
// (shapeFor).
Dims BlockRows::rowDims(const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
                        int64_t context) const
{
  const SpellingState *ss = pt ? spellingOf(vr, *pt) : nullptr;
  const Spelling sp = ss ? ss->sp : spellingsOf(v, spec).front();
  return pointDims(coremlWeightDims(sp.w), phase, context, spec >= 9 && !sp.explicitAttention);
}

// An fp32 row the unit multiplied in something narrower says so, by the
// answer in the layout that ran (xpupeak::markFp32Reduced).
void BlockRows::markReduced(logger::EmitOptions &o, const Variant &v, const Point &pt, const std::string &note)
{
  if (v.w == CoremlWeight::Fp32)
    xpupeak::markFp32Reduced(o.dims, o.description, note,
                             peak.answerCheck(dev, CoremlWeight::Fp32).layout[pt.transposed ? 1 : 0],
                             "this compute unit's");
}

// ── The prompt's rows ──────────────────────────────────────────────────────

void BlockRows::prefill(logger::TestScope &test, bool ops)
{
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
    filePrefill(test, v, vr);
  }
}

void BlockRows::filePrefill(logger::TestScope &test, const Variant &v, const VariantResult &vr)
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
  if (pt->us <= 0.0)
  {
    test.skip(metric, pt->status, pt->error, o);
    return;
  }
  const SpellingState *ss = spellingOf(vr, *pt);
  o.description = prompt + formNote(vr, *pt) + (ss ? ss->unprovenNote : std::string()) + pt->glue + ".";
  std::string says;
  const bool integer = nameKernel(ss ? ss->sp.w : v.w, pt->transposed, o.dims, says) || v.unit != nullptr;
  if (!says.empty())
    o.description += "  " + says;
  if (integer)
    o.unit = "ops";
  markReduced(o, v, *pt, v.note);
  const double count = integer ? projectionFlops(kPrefillSeq) : blockFlops(kPrefillSeq, kPrefillSeq);
  test.emit(pointId(o.dims), (float)(count * 1.0e6 / pt->us), o);
}

// What the projections' answer shows of the kernel, in the layout the point
// ran, as the prompt row's last sentence, with its `acc` into `dims`; true
// where they multiplied integers.
bool BlockRows::nameKernel(CoremlWeight w, bool transposed, Dims &dims, std::string &says)
{
  if (w == CoremlWeight::Int8Qdq)
  {
    says = xpupeak::provenKernel("int8", peak.proof(dev, w, transposed));
    return true;
  }
  if (w == CoremlWeight::Fp16)
  {
    const xpupeak::TotalProof &sum = peak.runningTotal(dev, transposed);
    dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(sum, xpupeak::DType::Fp16)});
    says = xpupeak::floatKernel(sum, "fp16");
    return false;
  }
  if (!coremlWeightOnly(w))
    return false;
  const xpupeak::MultiplyShown shown = peak.weightOnlyKernel(dev, w, transposed);
  says = xpupeak::nameWeightOnly(shown, dims, xpupeak::DType::Fp16, "The projections'",
                                 [&]() -> const xpupeak::TotalProof & { return peak.runningTotal(dev, w, transposed); });
  return shown.integer();
}

// ── The token's rows ───────────────────────────────────────────────────────

void BlockRows::decode(logger::TestScope &test)
{
  for (size_t vi = 0; vi < kNVariants; vi++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (validateVariant(kVariants[vi], results[vi]))
      measureDecode(kVariants[vi], results[vi]);
    fileDecode(test, kVariants[vi], results[vi]);
  }
}

void BlockRows::fileDecode(logger::TestScope &test, const Variant &v, const VariantResult &vr)
{
  const Point *pt = vr.decodeDone ? &vr.decode : nullptr;
  const SpellingState *ss = pt ? spellingOf(vr, *pt) : nullptr;
  const CoremlWeight w = ss ? ss->sp.w : v.w;
  uint64_t wBytes = weightBytes(w);
  uint64_t kvB = kvBytes(kDecodeKv, coremlElemBytes(coremlActDtype(w), 1));
  // fp32 on a unit that holds it at half width moves two bytes an element, and
  // that is what the row is credited with -- the LiteRT and ONNX blocks' rule.
  std::string narrowed;
  if (w == CoremlWeight::Fp32 && pt)
    narrowed = heldNarrow(*pt);
  if (!narrowed.empty())
  {
    wBytes /= 2;
    kvB /= 2;
  }
  const std::string token = tokenNote(v.stored, wBytes, kvB);
  logger::EmitOptions o;
  o.description = token + ".";
  o.dims = rowDims(v, vr, pt, xpupeak::dim::Phase::Decode, kDecodeKv);
  const std::string metric = pointId(o.dims);
  if (!vr.usable)
  {
    test.skip(metric, vr.skipStatus, vr.skipReason, o);
    return;
  }
  if (!pt)
    return; // cancelled before it was reached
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

// Whether fp32 is held at half width here (xpupeak::fp32HeldNarrow), by the
// fp32 token, as the clause that says so; empty where it is not.  The
// fp16 row is the same block over as many elements, so its time is the
// same-shape comparison, and the accuracy check, asked only once the
// times agree, says whether the arithmetic was rounded too.  No Apple
// unit has: the Neural Engine refuses fp32, and the GPU and CPU answer
// fp32 within a part per million.
std::string BlockRows::heldNarrow(const Point &pt)
{
  if (pt.us <= 0.0 || !fp16Decode || fp16Decode->us <= 0.0)
    return std::string();
  xpupeak::Fp32Width width;
  width.sameShapeTimeRatio = pt.us / fp16Decode->us;
  if (xpupeak::fp32SameTime(width))
    width.fp32Ppm = peak.answerCheck(dev, CoremlWeight::Fp32).layout[pt.transposed ? 1 : 0].ppm;
  return xpupeak::fp32HeldNarrow(width) ? xpupeak::fp32HeldNarrowEvidence(width, "this compute unit")
                                        : std::string();
}

} // namespace

int CoreMLPeak::runBlock(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  BlockRows rows{*this, dev, gpuRunCapUs(dev.deviceType, cfg)};
  const std::string closing =
      std::string(rows.spec >= 9 ? "  Attention is Core ML's fused op, raced in fp16 against attention spelled out"
                                 : "  Attention is explicit matmul, softmax and matmul") +
      ", and the compute plan confirms the block ran on this unit.";
  // Flops and ops are separate tests, one unit each.
  for (const bool ops : {false, true})
  {
    auto test = currentDeviceScope->beginTest(prefillSpec(ops, closing, "data type"));
    rows.prefill(test, ops);
    test.end();
  }
  auto test = currentDeviceScope->beginTest(decodeSpec("and cache are stored in", "this compute unit", "data type"));
  rows.decode(test);
  test.end();
  return 0;
}

#endif // ENABLE_COREML
