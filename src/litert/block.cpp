#ifdef ENABLE_LITERT

// transformer-block: one fixed transformer decoder block through LiteRT, run in
// the two regimes that bound all LLM inference, at each format a language
// model ships in -- the rung above a raw matmul peak and below tokens per
// second, on the accelerator this device row names.
//
//   prefill (a 512-token prompt at once)   compute-bound -> effective FLOPS
//   decode  (1 token, 2048 of context)     memory-bound  -> effective B/s
//
// Geometry, points and reporting are the three ML backends'
// (include/common/ml/ml_block.h), so a LiteRT row divides by an ONNX or Core
// ML one: one prompt and one context, one row each per format.  Attention is
// explicit batched matmul /
// softmax / matmul, the primitive spelling every runtime accepts; the fp16
// block also spells it as the odml.scaled_dot_product_attention composite AI
// Edge Torch and LiteRT-LM ship, and what each accelerator makes of that --
// fused, read into its own graph, or run as the decomposition -- races the
// explicit form, the row naming the faster (`form`: explicit or sdpa).
//
// A prompt's row is published for the arithmetic its projections' answer
// shows (proof.cpp): int8_qdq only in a form proven exact, fp16 not on a CPU
// without fp16 arithmetic, and fp16 and the weight-only formats named for the
// type their products are added up in.  A token's row counts the bytes the
// format stores and speaks of nothing else, so it stays whatever multiplied
// them.
//
// The block is where a format's real answer lives.  A single matmul with
// resident activations can be packed once and run at its kernel's rate; a
// layer's activations are live and its seven projections interleave with
// attention, the softmax and the SwiGLU, and whether an accelerator keeps
// its matmul rate through all of that is what a model would meet.

#include <common/form_race.h>
#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml/ml_block.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace xpupeak::ml_block;

namespace
{

struct Variant
{
  const char *label;
  LitertFormat f;
  const char *unit;   // "ops" for full-integer, the scope it runs in
  const char *note;   // the prompt's: the operands, as the graph gives them (promptNote)
  const char *stored; // the token's: what it reads, and no arithmetic
  // Attention also as the odml.scaled_dot_product_attention composite, raced
  // against the explicit form.  Raced in the reference format; the other
  // formats take the explicit form every accelerator accepts.
  bool raceComposite;
};

// A format is here when it adds a measurement: an arithmetic type (fp32,
// fp16, bf16, int8 QDQ), whose prompt times a whole layer in it, or a stored
// width (int8 and int4 weights) that changes decode's bytes.  fp8 weights
// would move int8's bytes and differ only by their dequantize kernel; an
// 8-bit cache saves 7% of decode's bytes at 2048 of context.
//
// Rows differ in more than the seven projections: the rest of the block runs
// in the plan's activation type (litertBlockModel), which on the CPU is fp32
// for every quantized format against the fp16 row's fp16.
const Variant kVariants[] = {
    {"fp16", LitertFormat::Fp16, nullptr, "16-bit weights and activations, the reference row.",
     "16-bit weights and cache, the reference row.", /*raceComposite=*/true},
    {"int4_weight", LitertFormat::Int4Weight, nullptr, "4-bit weights in blocks of 32",
     "4-bit weights in blocks of 32.", false},
    {"int8_weight", LitertFormat::Int8Weight, nullptr, "8-bit weights, one scale per output column,",
     "8-bit weights, one scale per output column.", false},
    {"int8_qdq", LitertFormat::Int8Qdq, "ops",
     "8-bit activations and weights in the projections; attention stays in floating point.",
     "8-bit weights, in a graph that quantizes the projections' activations too.", false},
    {"fp32", LitertFormat::Fp32, nullptr, "Full 32-bit precision.", "32-bit weights and cache.", false},
    {"bf16", LitertFormat::Bf16, nullptr, "bfloat16 weights and activations.", "bfloat16 weights and cache.", false},
};

// A prompt's first sentence.  What a weight-only format's activations are
// held in is the accelerator's policy, so the plan finishes it.
std::string promptNote(const Variant &v, const LitertPlan &p)
{
  return litertWeightOnly(p) ? std::string(v.note) + " against " + litertActivationWords(p) + " activations." : v.note;
}

// One way of running a format's block: the accelerator's choices
// (LitertForm, as gemm.cpp races them) and how attention is spelled.
struct BlockForm
{
  LitertForm gpu;
  bool composite = false;   // attention as the odml.scaled_dot_product_attention composite
};

uint64_t weightBytes(const LitertPlan &p)
{
  return 4 * litertWeightBytes(p, kDModel, kDModel) + 2 * litertWeightBytes(p, kFfnHidden, kDModel) +
         litertWeightBytes(p, kDModel, kFfnHidden);
}

// The bytes an element of the cache is held in: the width the accelerator
// holds the block's float parts in, attention and its cache among them in
// every format.  On a GPU under its fp16 policy that is half the width of the
// fp32 constant the weight-only and int8 models store.
uint64_t cacheElemBytes(const LitertPlan &p, LitertAccel accel)
{
  return litertHeldInHalf(p, accel) ? 2 : 4;
}

struct Point : RacedPoint
{
  size_t form = 0;   // which of the variant's forms this is (VariantResult::forms)
  // The kernel the projections ran as in that form, for a format whose
  // weights are integer: empty until profiled, and where a profile names none.
  bool profiled = false;
  std::string kernel;
};

struct VariantResult
{
  LitertPlan plan;   // the format's on this accelerator
  bool usable = false;
  std::string skipReason;
  ResultStatus skipStatus = ResultStatus::Unsupported;
  // The forms the variant runs in: on a GPU with 8-bit kernels for the
  // format, with them disallowed and allowed, and on one with two graph
  // pipelines each through both; for fp16 each of those with attention
  // explicit and as the composite.  Each regime races them as gemm.cpp does.
  std::vector<BlockForm> forms;
  size_t gpuForms = 1;   // how many of them differ in the accelerator's choices
  xpupeak::MultiFormRace prefillRace{1}, decodeRace{1};
  // Why the prompt runs in no form -- the format's answer is not its own
  // arithmetic in any (unprovenAnswer) -- and how many explicit forms it left
  // out for that.  The token runs them all.
  std::string unproven;
  size_t unprovenForms = 0;
  // Why the composite was not sent to this accelerator, for the prompt or
  // for the token (variantFence, decodeFence): the rows say so.
  std::string prefillWithheld, decodeWithheld;
  Point prefill, decode;
  bool prefillDone = false, decodeDone = false;
};

// Why a form's decode cannot be sent to this accelerator, or empty.  The GPU
// accelerator's graph reader CHECK-fails -- an abort, not a refusal
// (object_reader.cc, "CanReadValue(node_input_index)", LiteRT 2.2.0 to
// 2.4.1) -- on a composite whose input is a constant, and decode's cache is
// one; prefill, whose K and V are computed, is fine.  2.3.0's IrModel
// pipeline does not abort, but answers NaN.  The explicit form still runs
// the token.
std::string decodeFence(const BlockForm &form, LitertAccel accel)
{
  if (form.composite && accel == LitertAccel::Gpu)
    return "the GPU accelerator aborts the process on a composite with a constant input "
           "(LiteRT 2.2.0 to 2.4.1), and decode's cache is a constant";
  return std::string();
}

// Why a form cannot be sent to this device at all, or empty.  The WebGPU
// accelerator segfaults compiling any graph with the composite in it,
// prefill's too: marking the decomposition subgraph as one to skip
// (Subgraph::MarkSubgraphAsDelegationSkippable, in the accelerator's own
// copy of TFLite), it reads the runtime's subgraph list 24 bytes before
// where libLiteRt keeps it (offset 0x230 against 0x248 in the ai-edge-litert
// 2.3.0 Linux wheel; 2.2.0's and 2.4.1's die on the same graph) and dereferences the
// null it finds there.  The explicit form still runs both points.
std::string variantFence(const BlockForm &form, const litert_device_info_t &dev)
{
  if (form.composite && dev.accel == LitertAccel::Gpu && dev.vendor == "WebGPU")
    return "the WebGPU accelerator crashes the process compiling a composite (LiteRT 2.2.0 to 2.4.1)";
  return std::string();
}

LitertBlockShape shapeFor(const BlockForm &form, bool decode, int64_t kvLen, int64_t prefillSeq)
{
  LitertBlockShape sh;
  setGeometry(sh, decode, kvLen, prefillSeq);
  sh.composite = form.composite;
  return sh;
}

// A form in a build's key and the log's words, each graph's its own.
std::string spellingOf(const LitertPlan &plan, const BlockForm &form)
{
  return (form.composite ? " composite" : "") + litertGpuFormWords(plan, form.gpu);
}

// The plan the block's inputs and outputs are filled and read as: its float
// parts carry the scalar and return the row, an int8 format's too.
LitertPlan boundaryPlan(LitertPlan plan)
{
  if (plan.act == xpupeak_tflite::TfType::I8)
    plan.act = xpupeak_tflite::TfType::F32;
  return plan;
}

constexpr size_t kNVariants = sizeof(kVariants) / sizeof(kVariants[0]);

// The rows on one accelerator.
struct BlockRows
{
  LitertPeak &peak;
  const LitertRuntime &rt;
  const litert_device_info_t &dev;
  const double runCapUs;   // the longest one pass may hold a GPU (gpuRunCapUs), 0 elsewhere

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
  void listForms(const Variant &v, VariantResult &vr);
  void dropUnproven(const Variant &v, VariantResult &vr);

  // Timing a point: in one form, in every form its race still runs.
  void timeForm(const Variant &v, const VariantResult &vr, const BlockForm &form, bool decode, int64_t prefillSeq,
                Point &pt);
  void raceForms(const Variant &v, const VariantResult &vr, bool decode, int64_t prefillSeq,
                 xpupeak::MultiFormRace &race, xpupeak::MultiFormRace *carry, Point &pt);
  double promptRate(const Variant &v, VariantResult &vr, Point &refused);
  void measurePrefill(const Variant &v, VariantResult &vr);
  void profilePrefill(const Variant &v, VariantResult &vr);
  void measureDecode(const Variant &v, VariantResult &vr);

  // Filing its rows.
  std::string formNote(const VariantResult &vr, const Point &pt, const std::string &withheld) const;
  Dims rowDims(const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
               int64_t context) const;
  void markReduced(logger::EmitOptions &o, const Variant &v, const VariantResult &vr, const Point &pt,
                   const std::string &note);
  bool nameKernel(const Variant &v, const LitertPlan &plan, const LitertForm &form, Dims &dims, std::string &says);
  void filePrefill(logger::TestScope &test, const Variant &v, const VariantResult &vr);
  std::string heldNarrow();
  void fileDecode(logger::TestScope &test, const Variant &v, const VariantResult &vr);
};

// ── Whether a variant is worth timing ──────────────────────────────────────

// Everything that has to be true first: the format applies here, a form of it
// answers right, and the fixed geometry fits.  The prompt, timed next, is what
// settles whether the accelerator takes it (measurePrefill).
bool BlockRows::validateVariant(const Variant &v, VariantResult &vr)
{
  if (vr.usable || !vr.skipReason.empty())
    return vr.usable;
  vr.plan = litertPlanFor(v.f, dev.accel);
  if (!vr.plan.applies)
  {
    vr.skipReason = vr.plan.whyNot;
    return false;
  }
  listForms(v, vr);
  if (vr.forms.empty())
    return false;
  dropUnproven(v, vr);

  const uint64_t needed =
      2 * weightBytes(vr.plan) + stateBytes(cacheElemBytes(vr.plan, dev.accel), litertElemBytes(vr.plan.act, 1));
  const uint64_t budget = memoryLimit();
  if (budget && budget < needed)
  {
    vr.skipReason = kTooLarge;
    return false;
  }
  vr.usable = true;
  return true;
}

// The forms a variant runs in, each gated on the format's answer in that form
// with float inputs and outputs -- the block's own boundary: its int8
// projections quantize and dequantize inside the graph, so an
// accelerator that cannot return an int8 tensor still runs it.  None, with the
// reason, where no form answers right.
void BlockRows::listForms(const Variant &v, VariantResult &vr)
{
  std::string firstWrong;
  std::vector<LitertForm> asked;
  for (int k = 0; k <= (vr.plan.gpuInt8KernelChoice ? 1 : 0); k++)
    asked.push_back(LitertForm{false, k == 1, true});
  for (const LitertForm &form : litertWithPipelines(std::move(asked), vr.plan))
  {
    const std::string wrong = peak.wrongAnswer(rt, dev, v.f, form);
    if (wrong.empty())
      vr.forms.push_back(BlockForm{form, false});
    else if (firstWrong.empty())
      firstWrong = wrong;
  }
  if (vr.forms.empty())
  {
    vr.skipReason = firstWrong;
    vr.skipStatus = ResultStatus::Error;
    return;
  }

  // The composite after the explicit forms, so the explicit one keeps a
  // tie; a form this accelerator crashes on is not sent at all.
  vr.gpuForms = vr.forms.size();
  for (size_t f = 0; f < vr.gpuForms && v.raceComposite; f++)
  {
    const BlockForm c{vr.forms[f].gpu, true};
    if (const std::string why = variantFence(c, dev); !why.empty())
      vr.prefillWithheld = vr.decodeWithheld = why;
    else
      vr.forms.push_back(c);
  }
  vr.prefillRace = xpupeak::MultiFormRace(vr.forms.size());
  vr.decodeRace = xpupeak::MultiFormRace(vr.forms.size());
  for (size_t f = 0; f < vr.forms.size(); f++)
    if (const std::string why = decodeFence(vr.forms[f], dev.accel); !why.empty())
    {
      vr.decodeRace.drop(f);
      vr.decodeWithheld = why;
    }
}

// The prompt runs only the forms whose answer is the format's arithmetic,
// where it claims one, over the sums the layer is wide; the one projection
// back from the feed-forward sums kFfnHidden, and the row says where the
// proof stops short of it.  Attention's spelling is not the projections'.
void BlockRows::dropUnproven(const Variant &v, VariantResult &vr)
{
  for (size_t f = 0; f < vr.forms.size(); f++)
    if (const std::string why = peak.unprovenAnswer(rt, dev, v.f, vr.forms[f].gpu, 1, 1, kDModel); !why.empty())
    {
      vr.prefillRace.drop(f);
      vr.unprovenForms += f < vr.gpuForms;
      if (vr.unproven.empty())
        vr.unproven = why;
    }
  if (!vr.prefillRace.done())
    vr.unproven.clear();
}

// ── Timing a point ─────────────────────────────────────────────────────────

// One regime end to end in one form: mean us per block, or negative with the
// point's status and error set.
void BlockRows::timeForm(const Variant &v, const VariantResult &vr, const BlockForm &form, bool decode,
                         int64_t prefillSeq, Point &pt)
{
  auto fail = [&](const std::string &why, ResultStatus status) {
    pt.error = why;
    pt.status = status;
  };
  std::string err;
  const std::string spelling = spellingOf(vr.plan, form);
  const std::string what = pointKey(decode, kDecodeKv, prefillSeq) + spelling;
  xpupeak::MlBuild build(
      {"transformer-block", v.label, what, pointSize(v.label + spelling, decode, kDecodeKv, prefillSeq)},
      pointPlan(v.label, spelling, decode, prefillSeq, xpupeak::kMlMaxBlockCreateUs));
  if (build.refused())
  {
    pt.capped = true;
    return fail(build.reason(), build.status());
  }
  auto bytes = litertBlockModel(vr.plan, shapeFor(form, decode, kDecodeKv, prefillSeq));
  std::unique_ptr<LitertSession> s;
  build.run([&] {
    return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(vr.plan, form.gpu), err)) != nullptr;
  });
  if (!s)
  {
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s create failed: %s\n", dev.displayName.c_str(), v.label,
                 what.c_str(), err.c_str());
    return fail(err, ResultStatus::Unsupported);
  }
  pt.createUs = s->createUs;
  if (!s->onDevice())
    return fail(s->offDevice(), ResultStatus::Unsupported);
  // A fixed point built past its cap is refused, its build paid.
  if (build.overran())
  {
    pt.capped = true;
    return fail(build.reason(), build.status());
  }
  const LitertPlan io = boundaryPlan(vr.plan);
  if (!litertBindScalar(*s, io, err))
    return fail(err, ResultStatus::Error);
  auto m = litertMeasure(*s, peak.warmupCount, kBlockBudgetUs, peak.forceIters, peak.specifiedIters);
  pt.createUs += s->firstRunUs;   // the race's build cost, as in gemm.cpp
  if (m.meanUs <= 0.0)
  {
    pt.error = m.error.empty() ? "run failed" : m.error;
    pt.status = peak.runFailure(rt, dev, v.f, form.gpu, m.status, pt.error);
    return;
  }
  // What the timed runs computed, in the float parts' type the block
  // returns its row in.  A wrong answer withholds this point alone: each
  // point is its own graph and its own row.
  const std::string wrong = litertNonFiniteReason(
      *s, io.act,
      decode ? "for one token against " + std::to_string(kDecodeKv) + " of context"
             : "for a " + std::to_string(prefillSeq) + "-token prompt");
  if (!wrong.empty())
  {
    XPUPEAK_VLOG("transformer-block[%s/%s]: %s\n", dev.displayName.c_str(), v.label, wrong.c_str());
    pt.nonFinite = true;
    return fail(wrong, ResultStatus::Error);
  }
  pt.us = m.meanUs;
  pt.status = ResultStatus::Ok;
}

// One point in every form `race` still runs: the faster one's time -- a
// tie keeps the first unless the other was ready to run twice as fast,
// FormRace's rule.  A form that cannot run the point leaves `race`; the
// point fails only when no form runs it.  A form the accelerator refused
// (not one that ran and failed) also leaves `carry`, the token's race,
// where the prompt is timed: it needs the same operations.  No point
// settles a race for the next: the GPU uses its 8-bit kernels on large
// layers only, so a 64-token scout says nothing of the 512-token pass, and
// each regime has one point anyway.
void BlockRows::raceForms(const Variant &v, const VariantResult &vr, bool decode, int64_t prefillSeq,
                          xpupeak::MultiFormRace &race, xpupeak::MultiFormRace *carry, Point &pt)
{
  const size_t nf = vr.forms.size();
  std::vector<Point> pts(nf);
  std::vector<double> rate(nf, 0.0), build(nf, 0.0);
  for (size_t f = 0; f < nf; f++)
  {
    pts[f].form = f;
    if (!race.runs(f) || xpupeak::cancelRequested())
      continue;
    timeForm(v, vr, vr.forms[f], decode, prefillSeq, pts[f]);
    if (pts[f].us > 0.0)
    {
      rate[f] = 1.0 / pts[f].us;
      build[f] = pts[f].createUs;
    }
    else
    {
      race.drop(f);
      if (carry && pts[f].status == ResultStatus::Unsupported && !pts[f].capped)
        carry->drop(f);
    }
  }
  // A NaN from any form withholds the point, as in gemm.cpp: the other
  // form is no alibi for the accelerator.
  for (const Point &p : pts)
    if (p.nonFinite)
    {
      pt = p;
      return;
    }
  const size_t w = xpupeak::MultiFormRace::pick(rate, build);
  if (w != nf)
  {
    pt = pts[w];
    for (const Point &p : pts)
      if (p.us > 0.0)
        pt.slowestUs = std::max(pt.slowestUs, p.us);
    return;
  }

  // None ran: the first that failed, a refusal only where every one was.
  const auto failed = std::find_if(pts.begin(), pts.end(), [](const Point &p) { return !p.error.empty(); });
  if (failed == pts.end())
  {
    pt.status = ResultStatus::Error;
    pt.error = "no form of the block ran";
    return;
  }
  pt = *failed;
  pt.refused = std::none_of(pts.begin(), pts.end(), [](const Point &p) {
    return !p.error.empty() && (p.status != ResultStatus::Unsupported || p.capped);
  });
}

// The rate a prompt is predicted from (borrowsRate, scoutRate): the last
// point's, or the variant's own 64-token scout at its slowest form.  A scout
// the accelerator refuses in every form settles the variant (`refused`).
double BlockRows::promptRate(const Variant &v, VariantResult &vr, Point &refused)
{
  if (borrowsRate(refPrefillRate, runCapUs))
    return refPrefillRate;
  xpupeak::MultiFormRace scratch = vr.prefillRace;
  Point scout;
  raceForms(v, vr, false, kScoutSeq, scratch, nullptr, scout);
  return scoutRate(scout, refPrefillRate, dev.displayName.c_str(), v.label, refused);
}

// The prompt, once per variant.  The accelerator refusing every form of
// it -- not a prediction past a bound, not a run that failed -- refuses
// the format, and the token reports the same.
void BlockRows::measurePrefill(const Variant &v, VariantResult &vr)
{
  if (vr.prefillDone)
    return;
  vr.prefillDone = true;
  Point &pt = vr.prefill;
  if (!vr.unproven.empty())
  {
    // Only the prompt's row is withheld: the token still runs.
    pt.status = ResultStatus::Unsupported;
    pt.error = vr.unproven;
    return;
  }
  const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
  Point refused;
  const double rate = promptRate(v, vr, refused);
  if (!refused.error.empty())
    pt = refused;
  else if (std::string slow = tooSlow(flops, rate, runCapUs, "one pass", "this accelerator"); !slow.empty())
  {
    pt.status = ResultStatus::Error;
    pt.error = slow;
  }
  else
  {
    raceForms(v, vr, false, kPrefillSeq, vr.prefillRace, &vr.decodeRace, pt);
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

// The kernel the projections ran as at the prompt, in the form the
// point's time is, from a profiled session of its own (gemm.cpp: profiling
// never touches a timed one), for a format whose weights are integer.  The
// row names it and rests nothing on the name.
void BlockRows::profilePrefill(const Variant &v, VariantResult &vr)
{
  Point &pt = vr.prefill;
  if (!litertIntegerWeights(vr.plan) || !vr.prefillDone || pt.us <= 0.0 || pt.profiled)
    return;
  pt.profiled = true;
  if (!litertProfilesNameKernels(dev.accel))
    return;
  const BlockForm &form = vr.forms[pt.form];
  // The same graph as the prompt just timed, whose build predicts it.
  const std::string spelling = spellingOf(vr.plan, form);
  const std::string what = pointKey(false, kDecodeKv, kPrefillSeq) + spelling;
  pt.kernel = litertProfiledKernel(
      rt, dev, [&] { return litertBlockModel(vr.plan, shapeFor(form, false, kDecodeKv, kPrefillSeq)); },
      litertConfigFor(vr.plan, form.gpu, true), boundaryPlan(vr.plan),
      {"transformer-block", v.label, what + " profiled", pointSize(v.label + spelling, false, kDecodeKv, kPrefillSeq)},
      xpupeak::mlPlanFrom("transformer-block", v.label, what, 1.0, xpupeak::kMlMaxBlockCreateUs));
  XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld%s projections ran as '%s'\n", dev.displayName.c_str(),
               v.label, (long long)kPrefillSeq, litertGpuFormWords(vr.plan, form.gpu).c_str(), pt.kernel.c_str());
}

void BlockRows::measureDecode(const Variant &v, VariantResult &vr)
{
  if (vr.decodeDone)
    return;
  vr.decodeDone = true;
  Point &pt = vr.decode;
  const double flops = blockFlops(1, kDecodeKv);
  if (std::string slow = tooSlow(flops, refDecodeRate, runCapUs, "one token", "this accelerator"); !slow.empty())
  {
    pt.status = ResultStatus::Error;
    pt.error = slow;
    return;
  }
  raceForms(v, vr, true, kPrefillSeq, vr.decodeRace, nullptr, pt);
  if (pt.us > 0.0)
    refDecodeRate = flops / pt.us;
}

// ── What its rows say ──────────────────────────────────────────────────────

// A raced variant's winner, inside one of a row's sentences: the form the
// point's time is, in the choices that were raced, and the composite
// withheld from this accelerator where it was.
std::string BlockRows::formNote(const VariantResult &vr, const Point &pt, const std::string &withheld) const
{
  std::string s;
  if (pt.us > 0.0)
  {
    const BlockForm &form = vr.forms[pt.form];
    if (vr.gpuForms > 1)
      s += "," + litertGpuFormWords(vr.plan, form.gpu);
    if (vr.forms.size() > vr.gpuForms)
      s += form.composite ? ", attention as the odml.scaled_dot_product_attention composite"
                          : ", attention as matmul, softmax and matmul";
  }
  if (!withheld.empty())
    s += "; the composite form was not sent, as " + withheld;
  return s;
}

// The dims of a row (pointDims): its format's on this accelerator
// (litertFormatDims), and its winning form's attention, the composite or
// the explicit form, which a row with no winner takes.  A token's says
// nothing of an accumulator, which litertFormatDims names by the policy
// asked for.
Dims BlockRows::rowDims(const Variant &v, const VariantResult &vr, const Point *pt, xpupeak::dim::Phase phase,
                        int64_t context) const
{
  const bool composite = pt && pt->us > 0.0 && vr.forms[pt->form].composite;
  Dims d;
  for (const auto &e : litertFormatDims(v.f, vr.plan))
    if (phase == xpupeak::dim::Phase::Prefill || e.key != xpupeak::toString(xpupeak::Dim::Acc))
      d.set(e);
  return pointDims(d, phase, context, composite);
}

// An fp32 row the accelerator multiplied in something narrower says so, by
// the answer of the form that ran (xpupeak::markFp32Reduced).
void BlockRows::markReduced(logger::EmitOptions &o, const Variant &v, const VariantResult &vr, const Point &pt,
                            const std::string &note)
{
  if (v.f == LitertFormat::Fp32)
    xpupeak::markFp32Reduced(o.dims, o.description, note,
                             peak.answerCheck(rt, dev, LitertFormat::Fp32, vr.forms[pt.form].gpu),
                             "this accelerator's");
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
      profilePrefill(v, vr);
      if (!ops && vr.prefill.us > 0.0)
        refDecodeRate = blockFlops(kPrefillSeq, kPrefillSeq) / vr.prefill.us;
    }
    filePrefill(test, v, vr);
  }
}

void BlockRows::filePrefill(logger::TestScope &test, const Variant &v, const VariantResult &vr)
{
  const Point *pt = vr.prefillDone ? &vr.prefill : nullptr;
  const std::string prompt = promptNote(v, vr.plan) + "  A " + std::to_string(kPrefillSeq) + "-token prompt";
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
  o.description = prompt + formNote(vr, *pt, vr.prefillWithheld);
  if (!pt->kernel.empty())
    o.description += ", its projections as `" + pt->kernel + "`";
  if (vr.unprovenForms > 0)
    o.description += "; " + std::to_string(vr.unprovenForms) + " of " + std::to_string(vr.gpuForms) +
                     " forms were not proven int8 and left out";
  o.description += ".";
  std::string says;
  const bool integer = nameKernel(v, vr.plan, vr.forms[pt->form].gpu, o.dims, says);
  if (!says.empty())
    o.description += "  " + says;
  if (integer)
    o.unit = "ops";
  markReduced(o, v, vr, *pt, v.note);
  const double count = integer ? projectionFlops(kPrefillSeq) : blockFlops(kPrefillSeq, kPrefillSeq);
  test.emit(pointId(o.dims), (float)(count * 1.0e6 / pt->us), o);
}

// What the projections' answer shows of the kernel, in the form the point
// ran, as the prompt row's last sentence, with its `acc` into `dims`; true
// where they multiplied integers.
bool BlockRows::nameKernel(const Variant &v, const LitertPlan &plan, const LitertForm &form, Dims &dims,
                           std::string &says)
{
  if (plan.integerOps)
  {
    says = xpupeak::provenKernel("int8", peak.proof(rt, dev, v.f, form));
    return true;
  }
  xpupeak::DType half;
  if (litertHalfType(v.f, half))
  {
    const xpupeak::TotalProof &sum = peak.runningTotal(rt, dev, v.f, form);
    (void)litertNameTotal(v.f, sum, dims, v.note);
    says = xpupeak::floatKernel(sum, xpupeak::toString(half));
    return false;
  }
  if (!litertWeightOnly(plan))
    return false;
  const xpupeak::MultiplyShown shown = peak.weightOnlyKernel(rt, dev, v.f, form);
  says = xpupeak::nameWeightOnly(shown, dims, litertActivationType(plan), "The projections'",
                                 [&]() -> const xpupeak::TotalProof & { return peak.runningTotal(rt, dev, v.f, form); });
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
  uint64_t wBytes = weightBytes(vr.plan);
  uint64_t kvB = kvBytes(kDecodeKv, cacheElemBytes(vr.plan, dev.accel));
  // The block's fp32 parts on an accelerator that holds them at half width
  // move two bytes an element, and that is what a row is credited with:
  // the fp32 row's weights and cache, and the cache alone of an int8 or
  // weight-only one, whose narrow weights are as stored.
  std::string narrowed;
  if (pt && pt->us > 0.0 && !litertHeldInHalf(vr.plan, dev.accel))
    narrowed = heldNarrow();
  if (!narrowed.empty())
  {
    kvB /= 2;
    if (v.f == LitertFormat::Fp32)
      wBytes /= 2;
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
  o.description = token + formNote(vr, *pt, vr.decodeWithheld) + narrowed + ".";
  if (pt->us > 0.0)
  {
    markReduced(o, v, vr, *pt, std::string());
    test.emit(pointId(o.dims), (float)((double)(wBytes + kvB) / (pt->us * 1.0e-6)), o);
  }
  else
    test.skip(metric, pt->status, pt->error, o);
  if (v.f == LitertFormat::Fp16)
    fp16Decode = pt;
}

// Whether fp32 is held at half width here (xpupeak::fp32HeldNarrow), as
// the clause that says so; empty where it is not, or could not be told.
// The fp16 row is the same block over as many elements, so its time is the
// same-shape comparison -- though in the attention spelling that won it,
// which can only pull the two apart -- and the accuracy check says whether
// the arithmetic was rounded too.  Asked first, it is memoised: only where
// it was does a narrower format's row wait for the fp32 token.
std::string BlockRows::heldNarrow()
{
  size_t i = 0;
  while (i < kNVariants && kVariants[i].f != LitertFormat::Fp32)
    i++;
  if (i == kNVariants || !fp16Decode || fp16Decode->us <= 0.0)
    return std::string();
  xpupeak::Fp32Width width;
  width.fp32Ppm = peak.answerCheck(rt, dev, LitertFormat::Fp32, LitertForm()).ppm;
  if (!xpupeak::fp32Rounded(width) || !validateVariant(kVariants[i], results[i]))
    return std::string();
  measureDecode(kVariants[i], results[i]);
  const Point &p = results[i].decode;
  if (!results[i].decodeDone || p.us <= 0.0)
    return std::string();
  width.sameShapeTimeRatio = p.us / fp16Decode->us;
  XPUPEAK_VLOG("transformer-block[%s/fp32]: decode %.2fx fp16's time, fp32 answer %.2f ppm\n",
               dev.displayName.c_str(), width.sameShapeTimeRatio, width.fp32Ppm);
  return xpupeak::fp32HeldNarrow(width) ? xpupeak::fp32HeldNarrowEvidence(width, "this accelerator") : std::string();
}

} // namespace

int LitertPeak::runBlock(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg)
{
  BlockRows rows{*this, rt, dev, gpuRunCapUs(dev.deviceType, cfg)};
  // Flops and ops are separate tests, one unit each.
  for (const bool ops : {false, true})
  {
    auto test = currentDeviceScope->beginTest(
        prefillSpec(ops, "  LiteRT confirms every operation ran on this accelerator.", "format"));
    rows.prefill(test, ops);
    test.end();
  }
  auto test = currentDeviceScope->beginTest(
      decodeSpec("are stored in and the cache is held in", "this accelerator", "format"));
  rows.decode(test);
  test.end();
  return 0;
}

#endif // ENABLE_LITERT
