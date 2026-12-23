#ifdef ENABLE_LITERT

// transformer-block: one fixed transformer decoder block through LiteRT, run in
// the two regimes that bound all LLM inference, at each format a language
// model ships in -- the rung above a raw matmul peak and below tokens per
// second, on the accelerator this device row names.
//
//   prefill (a 512-token prompt at once)   compute-bound -> effective FLOPS
//   decode  (1 token, 2048 of context)     memory-bound  -> effective B/s
//
// Geometry, points, formats and reporting are the ONNX backend's
// (src/onnx/block.cpp), so a LiteRT row divides by an ONNX or Core ML one:
// the block is 2048 wide, 16 heads of 128, a 5504-wide SwiGLU feed-forward
// -- 50.6M parameters, 101 MB at fp16 -- timed at one prompt and one
// context, one row each per format.  Attention is explicit batched matmul /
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

#include <common/reading_id.h>

#include <algorithm>
#include <cmath>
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
// (LitertBlockShape::seedWidth), the ONNX block's kSeedWidth.  A prompt no
// longer than the seed, and decode's one row, gain nothing from one: the
// seed's widening weights would be as large as the input they replace.  The
// 64-token scout keeps the plain input for its magnitudes too -- seeded, its
// largest value would grow from 2073 to 3389 (litertBlockModel).
constexpr int64_t kSeedWidth = 64;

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

// K and V, every head, at the width the accelerator holds the block's float
// parts in, attention and its cache among them in every format.  On a GPU
// under its fp16 policy that is half the width of the fp32 constant the
// weight-only and int8 models store.
uint64_t kvBytes(const LitertPlan &p, LitertAccel accel, int64_t kv)
{
  return 2ull * (uint64_t)kHeads * (uint64_t)kv * (uint64_t)kHeadDim * (litertHeldInHalf(p, accel) ? 2ull : 4ull);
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
  double createUs = 0.0;
  // The form (VariantResult::forms) this point's time is.
  size_t form = 0;
  // The slowest form's time: every form runs at the prompt, so this, not
  // `us`, is what a scout predicts a GPU is held for.
  double slowestUs = -1.0;
  bool nonFinite = false;   // the timed graph returned NaN or infinity
  bool slow = false;        // not timed: one run predicted past its bound
  // Not timed: its build was predicted past the cap, or went past it
  // (xpupeak::MlBuild).  What it cost, not what the accelerator can run.
  bool capped = false;
  // No form ran, and the accelerator refused every one that was tried --
  // a claim about the format, where a run that failed is one about the run.
  bool refused = false;
  // The kernel the projections ran as in that form, for a format whose
  // weights are integer: empty until profiled, and where a profile names none.
  bool profiled = false;
  std::string kernel;
};

struct VariantResult
{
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
  sh.dModel = kDModel;
  sh.heads = kHeads;
  sh.headDim = kHeadDim;
  sh.ffnHidden = kFfnHidden;
  sh.seq = decode ? 1 : prefillSeq;
  sh.kvLen = decode ? kvLen : 0;
  sh.composite = form.composite;
  sh.seedWidth = sh.seq > kSeedWidth ? kSeedWidth : 0;
  return sh;
}

} // namespace

int LitertPeak::runBlock(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg)
{
  // The longest one pass may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(dev.deviceType, cfg);
  constexpr size_t kNVariants = sizeof(kVariants) / sizeof(kVariants[0]);
  std::vector<VariantResult> results(kNVariants);
  std::vector<LitertPlan> plans;
  for (const Variant &v : kVariants)
    plans.push_back(litertPlanFor(v.f, dev.accel));

  // A point's graph, for the build guard's overrun rule (MlGraphSize): a
  // prompt attends to its own rows, the token to a resident cache.
  // `spelling` is the form's, an arithmetic of its own (mlGraphArith).
  auto pointSize = [&](const Variant &v, const std::string &spelling, bool decode, int64_t kvLen,
                       int64_t prefillSeq) {
    const std::string arith = v.label + spelling;
    return decode ? xpupeak::mlBlockSize(arith, kDModel, kHeads, kFfnHidden, 1, (double)kvLen, (double)kvLen)
                  : xpupeak::mlBlockSize(arith, kDModel, kHeads, kFfnHidden, (double)prefillSeq,
                                         (double)prefillSeq, 0.0);
  };

  // Time one regime end to end: mean us per block, or negative with the
  // point's status and error set.
  auto measure = [&](const Variant &v, const LitertPlan &plan, const BlockForm &form, bool decode,
                     int64_t kvLen, int64_t prefillSeq, Point &pt)
  {
    std::string err;
    const std::string spelling = (form.composite ? " composite" : "") + litertGpuFormWords(plan, form.gpu);
    const std::string what =
        (decode ? "decode_kv" + std::to_string(kvLen) : "prefill_s" + std::to_string(prefillSeq)) + spelling;
    // The build's plan: a 64-token scout is a first build, and predicts this
    // form's 512-token prompt at eight times its own (the same weights over
    // eight times the rows, mlPredictRowsCreateUs) and its token at its own;
    // with no scout, nothing here predicts the point and it is a first build.
    xpupeak::MlBuild build(
        {"transformer-block", v.label, what, pointSize(v, spelling, decode, kvLen, prefillSeq)},
        (!decode && prefillSeq == kScoutSeq)
            ? xpupeak::MlBuildPlan::first(xpupeak::kMlMaxBlockCreateUs)
            : xpupeak::mlPlanFrom("transformer-block", v.label, "prefill_s" + std::to_string(kScoutSeq) + spelling,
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
    auto bytes = litertBlockModel(plan, shapeFor(form, decode, kvLen, prefillSeq));
    std::unique_ptr<LitertSession> s;
    build.run([&] {
      return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(plan, form.gpu), err)) != nullptr;
    });
    if (!s)
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: %s create failed: %s\n", dev.displayName.c_str(), v.label,
                   what.c_str(), err.c_str());
      pt.error = err;
      pt.status = ResultStatus::Unsupported;
      return;
    }
    pt.createUs = s->createUs;
    if (!s->onDevice())
    {
      pt.error = s->offDevice();
      pt.status = ResultStatus::Unsupported;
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
    LitertPlan sp = plan;
    if (sp.act == xpupeak_tflite::TfType::I8)
      sp.act = xpupeak_tflite::TfType::F32;   // the block's float parts carry the scalar
    if (!litertBindScalar(*s, sp, err))
    {
      pt.error = err;
      pt.status = ResultStatus::Error;
      return;
    }
    auto m = litertMeasure(*s, warmupCount, kBlockBudgetUs, forceIters, specifiedIters);
    pt.createUs += s->firstRunUs;   // the race's build cost, as in gemm.cpp
    if (m.meanUs <= 0.0)
    {
      pt.error = m.error.empty() ? "run failed" : m.error;
      pt.status = runFailure(rt, dev, v.f, form.gpu, m.status, pt.error);
      return;
    }
    // What the timed runs computed, in the float parts' type the block
    // returns its row in.  A wrong answer withholds this point alone: each
    // point is its own graph and its own row.
    const std::string wrong = litertNonFiniteReason(
        *s, sp.act,
        decode ? "for one token against " + std::to_string(kvLen) + " of context"
               : "for a " + std::to_string(prefillSeq) + "-token prompt");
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
  };

  // One point in every form `race` still runs: the faster one's time -- a
  // tie keeps the first unless the other was ready to run twice as fast,
  // FormRace's rule.  A form that cannot run the point leaves `race`; the
  // point fails only when no form runs it.  A form the accelerator refused
  // (not one that ran and failed) also leaves `carry`, the token's race,
  // where the prompt is timed: it needs the same operations.  No point
  // settles a race for the next: the GPU uses its 8-bit kernels on large
  // layers only, so a 64-token scout says nothing of the 512-token pass, and
  // each regime has one point anyway.
  auto measureRaced = [&](size_t vi, bool decode, int64_t kvLen, int64_t prefillSeq,
                          xpupeak::MultiFormRace &race, xpupeak::MultiFormRace *carry, Point &pt)
  {
    VariantResult &vr = results[vi];
    const size_t nf = vr.forms.size();
    std::vector<Point> pts(nf);
    std::vector<double> rate(nf, 0.0), build(nf, 0.0);
    for (size_t f = 0; f < nf; f++)
    {
      if (!race.runs(f) || xpupeak::cancelRequested())
        continue;
      measure(kVariants[vi], plans[vi], vr.forms[f], decode, kvLen, prefillSeq, pts[f]);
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
    for (size_t f = 0; f < nf; f++)
      if (pts[f].nonFinite)
      {
        pt = pts[f];
        pt.form = f;
        return;
      }
    size_t w = nf, failed = nf;
    for (size_t f = 0; f < nf; f++)
    {
      if (rate[f] > 0.0 && (w == nf || rate[f] > rate[w] * xpupeak::kFormRaceTie ||
                            (rate[f] * xpupeak::kFormRaceTie >= rate[w] && build[w] >= build[f] * xpupeak::kFormRaceBuildGap)))
        w = f;
      if (failed == nf && !pts[f].error.empty())
        failed = f;
    }
    if (w == nf)
    {
      if (failed != nf)
      {
        pt = pts[failed];
        pt.form = failed;
        pt.refused = true;
        for (size_t f = 0; f < nf; f++)
          if (!pts[f].error.empty() && (pts[f].status != ResultStatus::Unsupported || pts[f].capped))
            pt.refused = false;
      }
      else
      {
        pt.status = ResultStatus::Error;
        pt.error = "no form of the block ran";
      }
      return;
    }
    pt = pts[w];
    pt.form = w;
    for (size_t f = 0; f < nf; f++)
      if (rate[f] > 0.0)
        pt.slowestUs = std::max(pt.slowestUs, pts[f].us);
  };

  // Everything that has to be true before a variant is worth timing: the
  // format applies here, a form of it answers right, and the fixed geometry
  // fits.  The prompt, timed next, is what settles whether the accelerator
  // takes it (measurePrefill).
  auto validateVariant = [&](size_t vi) -> bool
  {
    const Variant &v = kVariants[vi];
    const LitertPlan &plan = plans[vi];
    VariantResult &vr = results[vi];
    if (vr.usable || !vr.skipReason.empty())
      return vr.usable;
    if (!plan.applies)
    {
      vr.skipReason = plan.whyNot;
      return false;
    }
    // The forms it runs in, each gated on the format's answer in that form
    // with float inputs and outputs -- the block's own boundary: its int8
    // projections quantize and dequantize inside the graph, so an
    // accelerator that cannot return an int8 tensor still runs it.
    vr.forms.clear();
    std::string firstWrong;
    std::vector<LitertForm> asked;
    for (int k = 0; k <= (plan.gpuInt8KernelChoice ? 1 : 0); k++)
      asked.push_back(LitertForm{false, k == 1, true});
    for (const LitertForm &form : litertWithPipelines(std::move(asked), plan))
    {
      const std::string wrong = wrongAnswer(rt, dev, v.f, form);
      if (wrong.empty())
        vr.forms.push_back(BlockForm{form, false});
      else if (firstWrong.empty())
        firstWrong = wrong;
    }
    if (vr.forms.empty())
    {
      vr.skipReason = firstWrong;
      vr.skipStatus = ResultStatus::Error;
      return false;
    }
    // The composite after the explicit forms, so the explicit one keeps a
    // tie; a form this accelerator crashes on is not sent at all.
    vr.gpuForms = vr.forms.size();
    if (v.raceComposite)
      for (size_t f = 0; f < vr.gpuForms; f++)
      {
        BlockForm c{vr.forms[f].gpu, true};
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
    // The prompt runs only the forms whose answer is the format's arithmetic,
    // where it claims one, over the sums the layer is wide; the one projection
    // back from the feed-forward sums kFfnHidden, and the row says where the
    // proof stops short of it.  Attention's spelling is not the projections'.
    for (size_t f = 0; f < vr.forms.size(); f++)
      if (const std::string why = unprovenAnswer(rt, dev, v.f, vr.forms[f].gpu, 1, 1, kDModel); !why.empty())
      {
        vr.prefillRace.drop(f);
        vr.unprovenForms += f < vr.gpuForms;
        if (vr.unproven.empty())
          vr.unproven = why;
      }
    if (!vr.prefillRace.done())
      vr.unproven.clear();
    {
      const uint64_t acts = (64ull << 20) * litertElemBytes(plan.act, 1) / 2;
      const uint64_t needed = 2 * weightBytes(plan) + kvBytes(plan, dev.accel, kDecodeKv) + acts;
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

  double refPrefillRate = 0.0, refDecodeRate = 0.0;
  // Why a point whose one pass is `flops` at `rate` (flops per microsecond,
  // from the last point timed; 0 before any) is not worth timing, or empty
  // when it is: past the whole budget for measuring it, or on a GPU past what
  // one run may keep the device busy.  `what` is "one pass" or "one token".
  auto tooSlow = [&](double flops, double rate, const char *what) -> std::string
  {
    if (rate <= 0.0)
      return std::string();
    const double us = flops / rate;
    if (us > (double)kBlockBudgetUs)
      return std::string(what) + " would take about " + std::to_string((long long)(us / 1.0e6)) +
             " s on this accelerator, too slow to measure";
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
  // forms, and a 512-token pass predicted from another's rate can hold a GPU
  // far longer than one run may.  Nearer, or with no rate yet, the
  // variant's own 64-token scout at its slowest form, since every form runs
  // at the prompt.  A scout the accelerator refuses in every form settles
  // the variant (`refused`); one that fails otherwise leaves the borrowed
  // rate.
  auto promptRate = [&](size_t vi, Point &refused) -> double
  {
    VariantResult &vr = results[vi];
    const double flops = blockFlops(kPrefillSeq, kPrefillSeq);
    if (runCapUs <= 0.0 || xpupeak::cancelRequested() ||
        (refPrefillRate > 0.0 && flops / refPrefillRate * kBorrowedRateMargin <= runCapUs))
      return refPrefillRate;
    xpupeak::MultiFormRace scratch = vr.prefillRace;
    Point scout;
    measureRaced(vi, false, kDecodeKv, kScoutSeq, scratch, nullptr, scout);
    if (scout.us <= 0.0)
    {
      XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld scout failed: %s\n", dev.displayName.c_str(),
                   kVariants[vi].label, (long long)kScoutSeq, scout.error.c_str());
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
                 dev.displayName.c_str(), kVariants[vi].label, (long long)kScoutSeq, scout.slowestUs / 1.0e3,
                 flops / rate / 1.0e6, (long long)kPrefillSeq);
    return rate;
  };

  // The prompt, once per variant.  The accelerator refusing every form of
  // it -- not a prediction past a bound, not a run that failed -- refuses
  // the format, and the token reports the same.
  auto measurePrefill = [&](size_t vi)
  {
    VariantResult &vr = results[vi];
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
    const double rate = promptRate(vi, refused);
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
      measureRaced(vi, false, kDecodeKv, kPrefillSeq, vr.prefillRace, &vr.decodeRace, pt);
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

  // The kernel the projections ran as at the prompt, in the form the
  // point's time is, from a profiled session of its own (gemm.cpp: profiling
  // never touches a timed one), for a format whose weights are integer.  The
  // row names it and rests nothing on the name.
  auto profilePrefill = [&](size_t vi)
  {
    const Variant &v = kVariants[vi];
    const LitertPlan &plan = plans[vi];
    VariantResult &vr = results[vi];
    Point &pt = vr.prefill;
    if (!litertIntegerWeights(plan) || !vr.prefillDone || pt.us <= 0.0 || pt.profiled)
      return;
    pt.profiled = true;
    if (!litertProfilesNameKernels(dev.accel))
      return;
    const BlockForm &form = vr.forms[pt.form];
    LitertPlan sp = plan;
    if (sp.act == xpupeak_tflite::TfType::I8)
      sp.act = xpupeak_tflite::TfType::F32;
    // The same graph as the prompt just timed, whose build predicts it.
    const std::string spelling = (form.composite ? " composite" : "") + litertGpuFormWords(plan, form.gpu);
    const std::string what = "prefill_s" + std::to_string(kPrefillSeq) + spelling;
    pt.kernel = litertProfiledKernel(
        rt, dev, [&] { return litertBlockModel(plan, shapeFor(form, false, kDecodeKv, kPrefillSeq)); },
        litertConfigFor(plan, form.gpu, true), sp,
        {"transformer-block", v.label, what + " profiled", pointSize(v, spelling, false, kDecodeKv, kPrefillSeq)},
        xpupeak::mlPlanFrom("transformer-block", v.label, what, 1.0, xpupeak::kMlMaxBlockCreateUs));
    XPUPEAK_VLOG("transformer-block[%s/%s]: prefill_s%lld%s projections ran as '%s'\n", dev.displayName.c_str(),
                 v.label, (long long)kPrefillSeq, litertGpuFormWords(plan, form.gpu).c_str(), pt.kernel.c_str());
  };

  auto measureDecode = [&](size_t vi)
  {
    VariantResult &vr = results[vi];
    if (vr.decodeDone)
      return;
    vr.decodeDone = true;
    Point &pt = vr.decode;
    const double flops = blockFlops(1, kDecodeKv);
    if (std::string slow = tooSlow(flops, refDecodeRate, "one token"); !slow.empty())
    {
      pt.status = ResultStatus::Error;
      pt.error = slow;
    }
    else
    {
      measureRaced(vi, true, kDecodeKv, kPrefillSeq, vr.decodeRace, nullptr, pt);
      if (pt.us > 0.0)
        refDecodeRate = flops / pt.us;
    }
  };

  // A raced variant's winner, inside one of a row's sentences: the form the
  // point's time is, in the choices that were raced, and the composite
  // withheld from this accelerator where it was.
  auto formClause = [&](size_t vi, const Point &pt, const std::string &withheld) -> std::string
  {
    const VariantResult &vr = results[vi];
    std::string s;
    if (pt.us > 0.0 && pt.form < vr.forms.size())
    {
      const BlockForm &form = vr.forms[pt.form];
      if (vr.gpuForms > 1)
        s += "," + litertGpuFormWords(plans[vi], form.gpu);
      if (vr.forms.size() > vr.gpuForms)
        s += form.composite ? ", attention as the odml.scaled_dot_product_attention composite"
                            : ", attention as matmul, softmax and matmul";
    }
    if (!withheld.empty())
      s += "; the composite form was not sent, as " + withheld;
    return s;
  };

  // One reading's dims: its format's on this accelerator (litertFormatDims),
  // its phase and context -- the prompt's tokens, or the cache's -- and how
  // its winning form spells attention: matmul, softmax and matmul, or the
  // odml.scaled_dot_product_attention composite.  A row with no winner takes
  // the explicit form's.  A token's says nothing of an accumulator, which
  // litertFormatDims names by the policy asked for.
  auto pointDims = [&](size_t vi, const Point *pt, xpupeak::dim::Phase phase, int64_t context) {
    const VariantResult &vr = results[vi];
    const bool composite = pt && pt->us > 0.0 && pt->form < vr.forms.size() && vr.forms[pt->form].composite;
    Dims d;
    for (const auto &e : litertFormatDims(kVariants[vi].f, plans[vi]))
      if (phase == xpupeak::dim::Phase::Prefill || e.key != xpupeak::toString(xpupeak::Dim::Acc))
        d.set(e);
    d.set({xpupeak::Dim::Phase, phase});
    d.set({xpupeak::Dim::Context, context});
    d.set({xpupeak::Dim::Form, composite ? "sdpa" : "explicit"});
    return d;
  };

  // One reading's id (reading_id.h): its format's word, with a prompt's
  // accumulator where its answer names one.  Each test holds one point, which
  // its title names, and the form is a race's winner, which names nothing.
  auto pointId = [&](const Dims &d) { return xpupeak::readingId(d, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}); };

  // An fp32 row the accelerator multiplied in something narrower says so, by
  // the answer of the form that ran (xpupeak::markFp32Reduced).
  auto markReduced = [&](logger::EmitOptions &o, size_t vi, const Point &pt, const std::string &note) {
    if (kVariants[vi].f != LitertFormat::Fp32)
      return;
    const VariantResult &vr = results[vi];
    const LitertForm form = pt.form < vr.forms.size() ? vr.forms[pt.form].gpu : LitertForm();
    xpupeak::markFp32Reduced(o.dims, o.description, note, answerCheck(rt, dev, LitertFormat::Fp32, form),
                             "this accelerator's");
  };

  auto emitPrefillTo = [&](logger::TestScope &test, size_t vi)
  {
    const Variant &v = kVariants[vi];
    const LitertPlan &plan = plans[vi];
    const VariantResult &vr = results[vi];
    const Point *pt = vr.prefillDone ? &vr.prefill : nullptr;
    const std::string prompt = promptNote(v, plan) + "  A " + std::to_string(kPrefillSeq) + "-token prompt";
    logger::EmitOptions o;
    o.description = prompt + ".";
    o.dims = pointDims(vi, pt, xpupeak::dim::Phase::Prefill, kPrefillSeq);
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
      o.description = prompt + formClause(vi, *pt, vr.prefillWithheld);
      if (!pt->kernel.empty())
        o.description += ", its projections as `" + pt->kernel + "`";
      if (vr.unprovenForms > 0)
        o.description += "; " + std::to_string(vr.unprovenForms) + " of " + std::to_string(vr.gpuForms) +
                         " forms were not proven int8 and left out";
      o.description += ".";
      // What the projections' answer shows of the kernel, in the form the
      // point ran.
      const LitertForm form = pt->form < vr.forms.size() ? vr.forms[pt->form].gpu : LitertForm();
      bool integer = plan.integerOps;
      xpupeak::DType half;
      if (integer)
        o.description += "  " + xpupeak::provenKernel("int8", proof(rt, dev, v.f, form));
      else if (litertHalfType(v.f, half))
      {
        const xpupeak::TotalProof &sum = runningTotal(rt, dev, v.f, form);
        (void)litertNameTotal(v.f, sum, o.dims, v.note);
        o.description += "  " + xpupeak::floatKernel(sum, xpupeak::toString(half));
      }
      else if (litertWeightOnly(plan))
      {
        const xpupeak::MultiplyShown shown = weightOnlyKernel(rt, dev, v.f, form);
        integer = shown.integer();
        o.description += "  " + xpupeak::nameWeightOnly(shown, o.dims, litertActivationType(plan), "The projections'",
                                                        [&]() -> const xpupeak::TotalProof & {
                                                          return runningTotal(rt, dev, v.f, form);
                                                        });
      }
      if (integer)
        o.unit = "ops";
      markReduced(o, vi, *pt, v.note);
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
          " billion of its integer projections, as attention stays in floating point.  LiteRT confirms every "
          "operation ran on this accelerator.",
      TestShape::Heterogeneous, "format"};
  prefillSpec.revision = 3;
  prefillSpec.facet = xpupeak::TestFacet::Prefill;
  logger::TestSpec prefillOpsSpec = {"ops",
      prefillSpec.description, TestShape::Heterogeneous, "format"};
  prefillOpsSpec.revision = 3;
  prefillOpsSpec.facet = xpupeak::TestFacet::Prefill;
  logger::TestSpec decodeSpec = {"bps",
      "Weight-streaming rate of the same block generating one token at 2048 context, counting "
      "the bytes each format's weights are stored in and the cache is held in.  A row is named for that storage "
      "and says nothing of what multiplied it.  A narrow-weight row far below fp16 means this "
      "accelerator unpacks the weights to full width first.",
      TestShape::Heterogeneous, "format"};
  // Revision 2 (4.0.0): an fp32 row on an accelerator that holds fp32 at
  // half width is credited the two bytes an element it moves, where it was
  // credited four -- MediaTek's APU read 31.9 GB/s for a 16 GB/s memory.
  // Revision 3 (4.0.0): so is the cache of a weight-only or int8 row, on a GPU,
  // which holds it in fp16, and on such an accelerator -- the APU's int8 row
  // read 17.8 GB/s beside fp16's 16.1.
  decodeSpec.revision = 3;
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
      if (validateVariant(vi))
      {
        measurePrefill(vi);
        profilePrefill(vi);
        if (!ops && vr.prefill.us > 0.0)
          refDecodeRate = blockFlops(kPrefillSeq, kPrefillSeq) / vr.prefill.us;
      }
      emitPrefillTo(test, vi);
    }
    test.end();
  }

  // ---- Decode --------------------------------------------------------------
  {
    auto test = currentDeviceScope->beginTest(decodeSpec);
    const Point *fp16Decode = nullptr;   // the reference row's point, once measured
    // Whether fp32 is held at half width here (xpupeak::fp32HeldNarrow), as
    // the clause that says so; empty where it is not, or could not be told.
    // The fp16 row is the same block over as many elements, so its time is the
    // same-shape comparison -- though in the attention spelling that won it,
    // which can only pull the two apart -- and the accuracy check says whether
    // the arithmetic was rounded too.  Asked first, it is memoised: only where
    // it was does a narrower format's row wait for the fp32 token.
    auto fp32HeldNarrow = [&]() -> std::string {
      size_t i = 0;
      while (i < kNVariants && kVariants[i].f != LitertFormat::Fp32)
        i++;
      if (i == kNVariants || !fp16Decode || fp16Decode->us <= 0.0)
        return std::string();
      xpupeak::Fp32Width width;
      width.fp32Ppm = answerCheck(rt, dev, LitertFormat::Fp32, LitertForm()).ppm;
      if (!xpupeak::fp32Rounded(width) || !validateVariant(i))
        return std::string();
      measureDecode(i);
      const Point &p = results[i].decode;
      if (!results[i].decodeDone || p.us <= 0.0)
        return std::string();
      width.sameShapeTimeRatio = p.us / fp16Decode->us;
      XPUPEAK_VLOG("transformer-block[%s/fp32]: decode %.2fx fp16's time, fp32 answer %.2f ppm\n",
                   dev.displayName.c_str(), width.sameShapeTimeRatio, width.fp32Ppm);
      return xpupeak::fp32HeldNarrow(width) ? xpupeak::fp32HeldNarrowEvidence(width, "this accelerator")
                                            : std::string();
    };
    for (size_t vi = 0; vi < kNVariants; vi++)
    {
      if (xpupeak::cancelRequested())
        break;
      const Variant &v = kVariants[vi];
      const LitertPlan &plan = plans[vi];
      VariantResult &vr = results[vi];
      const bool usable = validateVariant(vi);
      if (usable)
        measureDecode(vi);
      const Point *pt = vr.decodeDone ? &vr.decode : nullptr;
      uint64_t wBytes = weightBytes(plan);
      uint64_t kvB = kvBytes(plan, dev.accel, kDecodeKv);
      // The block's fp32 parts on an accelerator that holds them at half width
      // move two bytes an element, and that is what a row is credited with:
      // the fp32 row's weights and cache, and the cache alone of an int8 or
      // weight-only one, whose narrow weights are as stored.
      std::string narrowed;
      if (pt && pt->us > 0.0 && !litertHeldInHalf(plan, dev.accel))
      {
        narrowed = fp32HeldNarrow();
        if (!narrowed.empty())
        {
          kvB /= 2;
          if (v.f == LitertFormat::Fp32)
            wBytes /= 2;
        }
      }
      logger::EmitOptions o;
      const std::string head = std::string(v.stored) + "  One token at " + std::to_string(kDecodeKv) +
                               " context: " + std::to_string((unsigned long long)(wBytes >> 20)) +
                               " MB of weights, " + std::to_string((unsigned long long)(kvB >> 20)) +
                               " MB of cache";
      o.description = head + ".";
      o.dims = pointDims(vi, pt, xpupeak::dim::Phase::Decode, kDecodeKv);
      const std::string metric = pointId(o.dims);
      if (!usable)
      {
        test.skip(metric, vr.skipStatus, vr.skipReason, o);
        continue;
      }
      if (!pt)
        continue; // cancelled before it was reached
      o.description = head + formClause(vi, *pt, vr.decodeWithheld) + narrowed + ".";
      if (pt->us > 0.0)
      {
        markReduced(o, vi, *pt, std::string());
        test.emit(pointId(o.dims), (float)((double)(wBytes + kvB) / (pt->us * 1.0e-6)), o);
      }
      else
        test.skip(metric, pt->status, pt->error, o);
      if (v.f == LitertFormat::Fp16)
        fp16Decode = pt;
    }
    test.end();
  }

  return 0;
}

#endif // ENABLE_LITERT
