#ifdef ENABLE_LITERT

// gemm: matrix-multiply peak through LiteRT, on whichever of the NPU,
// the GPU and the CPU this device row names.
//
// The shape is the ONNX and Core ML backends' (src/onnx/gemm.cpp): sixteen
// distinct square FULLY_CONNECTED layers chained in one dispatch, each one's
// product the next one's input, swept over layer width.  The weights are
// model constants and the last product is reduced to one row, so nothing
// large crosses the host boundary per run, and the chain starts from a
// 64-wide seed that takes a runtime scalar and one more FULLY_CONNECTED, not
// counted, widens into the first layer's input -- so every multiply has a
// live operand and the scaling pass is a sliver of the work.  Widths double
// from 1024 until the rate stops improving, and the peak is reported with
// the width that produced it.
//
// One multiply per dispatch measured what surrounds the multiply as much as
// the multiply.  On QNN's HTP, through the ONNX backend, a single int8
// 8192-cube read 13 TOPS where the chain reads 35, and the Neural Engine
// gained 25% through Core ML -- the vendor runtimes this backend reaches on
// Android are where the difference lives.  On an M1 Pro, XNNPACK read 4-13%
// more in a back-to-back pair, inside its run-to-run spread, and the Metal
// accelerator up to 8% more in fp32 and the same elsewhere, where a single
// multiply already ran near the GPU's peak.
//
// One test, `gemm`: the same chain in every arithmetic type a LiteRT model
// computes in -- fp32, fp16 (and on the GPU fp16 with fp32 accumulation),
// bf16, int8 and int16x8.  Each accelerator runs a format as it can and the
// row says which kernel that was: XNNPACK names its GEMM by the types it
// packed, the GPU accelerator names the shader
// ("convolution1x1(conv_wave_matrix)" is a simdgroup-matrix kernel).  What it
// multiplied in is not for a name to say: the int8 and int16x8 rows are there
// only where the accelerator's answer is exactly that arithmetic's, and an
// fp16 row is named for the type its answer shows the products added up in
// (proof.cpp).  On an M1 Pro the GPU takes the int8 chain at 4.7 TOPS and its
// answer is not int8's.
// The weight-only formats have no row: a compute-bound chain spends its
// time on the multiply whatever the weights are stored in, and where their
// bytes matter is the transformer block's decode, which measures them.
//
// The int8 row races two spellings of its layers (xpupeak::MultiFormRace):
// FULLY_CONNECTED, and a 1x1 CONV_2D over a grid of as many positions as
// the layer is wide -- the same arithmetic in the operator NPU compilers
// were first built for, and on some of them the faster int8 path.  Through
// the ONNX backend (src/onnx/gemm_setup.cpp, kIntVariants) QNN's HTP ran
// the convolutions at 38 TOPS against 35, ONNX Runtime 1.24.4's built-in
// QNN at 36 against 5, and TensorRT at 142 against 135, while fp16 lost or
// tied on every provider tried -- so only int8 races.  On a GPU the int8
// row also races the accelerator's 8-bit FULLY_CONNECTED and convolution
// kernels, which it uses only when allowed: allowed, a Pixel 7a's Mali ran the
// int8_qdq chain at 1.24 TOPS against 702 GOPS, as int8 multiplies
// (`convolution_int8(conv_generic)`) rather than a float kernel between
// quantize and dequantize passes, and the Metal accelerator has none.  So
// int8_qdq is four forms there -- eight on a LiteRT that also has the
// IrModel pipeline, which every GPU row races against the GraphFloat32 one
// (litertWithPipelines).  The row reports the fastest and names it.
//
// LiteRT's own answer is the guard.  The runtime keeps the CPU as a fallback
// for any operation an accelerator declines and says nothing about it in
// the result; LiteRtCompiledModelIsFullyAccelerated says whether that
// happened, and a row it happened to reports unsupported rather than a CPU
// number under the accelerator's name.

#include <common/form_race.h>
#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml/ml_gemm.h>
#include <common/reading_id.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace xpupeak::ml_gemm;

// The form a format's race won on this run's device, which its accuracy row
// reads; defined beside that row, in numeric_error.cpp.
void litertNoteRaceWinner(const void *peak, const litert_device_info_t &dev, LitertFormat f,
                          const LitertForm &form);

namespace
{

// The size whose whole time is the cost of asking: 64^3 is 0.5 MFLOP.
constexpr int64_t kFloorDim = 64;

// Everything a rung holds at once (litertHeldBytes): the seed and every
// layer's weights, and every layer's output.
uint64_t rungBytes(const LitertPlan &p, LitertAccel accel, int64_t D)
{
  const int64_t sw = std::min(kSeedWidth, D);
  LitertHeld held;
  held.grid = (uint64_t)(D * sw);
  held.weights = (uint64_t)(D * sw + kChainLayers * D * D);
  held.weightBytes = litertWeightBytes(p, D, sw) + (uint64_t)kChainLayers * litertWeightBytes(p, D, D);
  held.activations = (uint64_t)((kChainLayers + 1) * D * D);
  return litertHeldBytes(p, accel, held);
}

struct Variant
{
  LitertFormat f;
  const char *note;   // the operands; what was multiplied is known once it is proven
};

const Variant kVariants[] = {
    {LitertFormat::Fp32, "Full 32-bit precision, unless the numeric-error row says otherwise."},
    {LitertFormat::Fp16, "fp16 operands."},
    {LitertFormat::Fp16Acc32, "The GPU's fp16 policy with fp32 accumulation."},
    {LitertFormat::Bf16, "bf16 operands."},
    {LitertFormat::Int8Qdq, "int8 activations and weights."},
    {LitertFormat::Int16x8, "int16 activations over int8 weights."},
};

// The forms a format's chain is raced in on this accelerator (LitertForm):
// int8's layers as FULLY_CONNECTED and as 1x1 CONV_2Ds over a grid of as
// many positions as the layer is wide -- the same multiply-accumulates in
// the operator NPU compilers were first built for -- and, where the GPU has
// 8-bit kernels for the format, each with them disallowed and allowed; on a
// GPU with two graph pipelines, each through both.  The first listed
// carries on through a tie.
std::vector<LitertForm> formsFor(LitertFormat f, const LitertPlan &plan)
{
  const bool ops = f == LitertFormat::Int8Qdq;
  std::vector<LitertForm> forms;
  for (int conv = 0; conv <= (ops ? 1 : 0); conv++)
    for (int k = 0; k <= (plan.gpuInt8KernelChoice ? 1 : 0); k++)
      forms.push_back(LitertForm{conv == 1, k == 1, false});
  return litertWithPipelines(std::move(forms), plan);
}

// One form in a row's words.
std::string formName(const LitertForm &form, const LitertPlan &plan)
{
  return (form.conv1x1 ? "1x1 convolutions" : "FULLY_CONNECTED operators") + litertGpuFormWords(plan, form);
}

// One form's climb up the ladder: its own caps, compile history, fold
// check, kernel and peak.
struct Lane : LadderPeak, LadderFailure
{
  LitertForm form;
  LitertPlan plan;              // the format's, in this form (litertFormPlan)
  std::string name;             // the form in the log's words (formName)
  // What keeps it out of the race, empty where nothing does, and whether that
  // is a wrong answer; else the widest layers its answer was proven over, 0
  // for all.
  std::string outWhy;
  bool wrongForm = false;
  int64_t upTo = 0;

  std::string kernel;
  int64_t startDim = kMinDim;   // kScoutDim when the scout says kMinDim is too slow
  int rungs = 0;
  double lastRate = 0.0;        // operations per microsecond, which predicts the next width
  ChainBuilds builds;
  FoldCheck folds;

  // Caught computing nothing: whatever this form measured is void.
  void folded(const std::string &why)
  {
    best = 0.0;
    firstErr = why;
    errStatus = ResultStatus::Error;
  }
};

std::string foldReason(const std::string &form, const char *tail)
{
  return (form.empty() ? std::string() : "written as " + form + ", ") +
         "the compiler folded the multiplies away: " + tail;
}

// One data type's row on one accelerator.  Its forms (formsFor) climb together,
// one race per row (xpupeak::MultiFormRace): every width times each form the
// race still runs, and the row reports the fastest.
struct GemmRow
{
  LitertPeak &peak;
  const LitertRuntime &rt;
  const litert_device_info_t &dev;
  const Variant &v;
  const double runCapUs;   // the longest one run may hold a GPU (gpuRunCapUs), 0 elsewhere
  const double floorUs;    // the cost of asking (submissionFloorUs)

  const char *const label = litertFormatLabel(v.f);
  const std::string tag = "gemm[" + dev.displayName + "/" + label + "]";   // of its log lines
  const LitertPlan plan = litertPlanFor(v.f, dev.accel);
  std::vector<Lane> lanes;
  xpupeak::MultiFormRace race{0};
  std::string wrong;       // a NaN from any form, which withholds the row

  void run(logger::TestScope &test);

  // A width's session in one form and what building it cost.
  struct Built
  {
    std::unique_ptr<LitertSession> s;
    double us = 0.0;       // the cap's, and the next width's plan
    // What the race weighs a form's build by: until it can run, the
    // first inference included (timeRung) -- constant sharing moves the GPU's
    // weight conversion out of creation and into that inference.
    double raceUs = 0.0;
    bool overran = false;
  };

  // The steps, in the order the row takes them; those of one width in one form
  // that return a bool say whether the form stays in the race.
  bool mayRun(std::string &why, ResultStatus &status);
  void timeScout(Lane &ln);
  void climb();
  bool fitsMemory(int64_t D) const;
  bool climbWidth(Lane &ln, int64_t D, double &rate, double &raceUs);
  bool proven(const Lane &ln, int64_t D) const;
  bool quickEnough(Lane &ln, int64_t D);
  Built buildRung(Lane &ln, int64_t D);
  LitertMeasurement timeRung(Lane &ln, int64_t D, Built &b);
  bool foldedAt(Lane &ln, int64_t D, double us);
  bool goesOn(Lane &ln, int64_t D, double rate, double us, double buildUs);
  bool measuredPastCap(const Lane &ln, int64_t D, double probeUs) const;
  void settle(int64_t D, const std::vector<double> &rate, const std::vector<double> &raceUs);
  void fileRow(logger::TestScope &test, const std::string &id, logger::EmitOptions &o);

  bool raced() const { return lanes.size() > 1; }
  // A form in a reason's words, which name it only where the row has more
  // than one.
  std::string whose(const Lane &ln) const { return raced() ? ln.name : std::string(); }
  // Whether the layers' spelling is raced.
  bool racesSpelling() const { return lanes.front().form.conv1x1 != lanes.back().form.conv1x1; }
  // A form's graph, for the build guard's overrun rule: each raced
  // spelling is an arithmetic of its own (mlGraphArith).
  xpupeak::MlGraphSize chainSize(const Lane &ln, int64_t D) const
  {
    return xpupeak::mlChainSize(std::string(label) + (ln.form.conv1x1 ? " conv1x1" : "") +
                                    litertGpuFormWords(plan, ln.form),
                                (double)D, (double)D, kChainLayers);
  }
};

void GemmRow::run(logger::TestScope &test)
{
  // fp32 accumulation is a setting of the GPU's fp16 policy, not a format:
  // where there is nothing to choose, fp16's row is the reading.
  if (v.f == LitertFormat::Fp16Acc32 && peak.acc32IsFp16(rt, dev, formsFor(v.f, plan)))
    return;

  logger::EmitOptions o;
  o.description = v.note;
  o.dims = litertFormatDims(v.f, plan);
  // Named before the race adds its winner's form, which names nothing.
  const std::string id = xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
  if (plan.integerOps)
    o.unit = "ops";

  std::string why;
  ResultStatus status = ResultStatus::Unsupported;
  if (!mayRun(why, status))
  {
    test.skip(id, status, why, o);
    return;
  }
  for (size_t f = 0; f < lanes.size() && mlLadderScouts(dev.deviceType); f++)
    if (race.runs(f) && !xpupeak::cancelRequested())
      timeScout(lanes[f]);
  climb();
  fileRow(test, id, o);
}

// Whether the row has a form worth timing.
bool GemmRow::mayRun(std::string &why, ResultStatus &status)
{
  if (!plan.applies)
  {
    why = plan.whyNot;
    return false;
  }
  // The forms this row races (formsFor), each in the inputs and outputs
  // it answers right with (resolveIo): one form for most formats.
  for (const LitertForm &asked : formsFor(v.f, plan))
  {
    Lane ln;
    ln.form = peak.resolveIo(rt, dev, v.f, asked);
    ln.plan = litertFormPlan(plan, ln.form);
    ln.name = formName(ln.form, plan);
    lanes.push_back(ln);
  }
  const size_t nf = lanes.size();
  race = xpupeak::MultiFormRace(nf);

  // A form whose answer is wrong (wrongAnswer, numeric_error.cpp), or is not
  // the arithmetic the row is named for (unprovenAnswer, proof.cpp), has no
  // rate worth publishing, and leaves the race rather than withholding the
  // row: a broken convolution kernel cannot take a FULLY_CONNECTED row with
  // it.
  size_t out = 0, told = nf;   // `told`: the first form that answers right
  for (size_t f = 0; f < nf; f++)
  {
    Lane &ln = lanes[f];
    ln.outWhy = peak.wrongAnswer(rt, dev, v.f, ln.form);
    ln.wrongForm = !ln.outWhy.empty();
    if (!ln.wrongForm)
    {
      ln.outWhy = peak.unprovenAnswer(rt, dev, v.f, ln.form);
      told = std::min(told, f);
      if (plan.integerOps && ln.outWhy.empty())
        ln.upTo = peak.proof(rt, dev, v.f, ln.form).upTo;
    }
    if (ln.outWhy.empty())
      continue;
    XPUPEAK_VLOG("%s: %s: %s\n", tag.c_str(), ln.name.c_str(), ln.outWhy.c_str());
    race.drop(f);
    out++;
  }
  if (out < nf)
    return true;
  why = lanes[told == nf ? 0 : told].outWhy;
  if (told == nf)
    status = ResultStatus::Error;
  return false;
}

// A form's first rung is predicted from a kScoutDim chain
// (mlLadderScouts); a scout that cannot be built or run leaves it
// unpredicted.
void GemmRow::timeScout(Lane &ln)
{
  std::string err;
  xpupeak::MlBuild build({"gemm", label,
                          std::to_string(kScoutDim) + "-wide x" + std::to_string(kChainLayers) + " " + ln.name +
                              " scout",
                          chainSize(ln, kScoutDim)},
                         xpupeak::MlBuildPlan::first(xpupeak::kMlMaxChainCreateUs));
  if (build.refused())
    err = build.reason();
  auto bytes = litertMatMulChainModel(ln.plan, kScoutDim, kChainLayers, kSeedWidth, ln.form.conv1x1);
  std::unique_ptr<LitertSession> s;
  if (build.run([&] {
        return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(ln.plan, ln.form), err)) !=
               nullptr;
      }))
    ln.builds.scoutUs = build.us();
  double us = -1.0;
  if (s && !s->onDevice())
    err = s->offDevice();
  else if (s && litertBindScalar(*s, ln.plan, err) && s->timeRuns(1, err) > 0.0)   // compile + warmup
    us = s->timeRuns(1, err);
  if (us <= 0.0)
  {
    XPUPEAK_VLOG("%s: %lld-wide %s scout failed, first rung unpredicted: %s\n", tag.c_str(), (long long)kScoutDim,
                 ln.name.c_str(), err.c_str());
    return;
  }
  ln.lastRate = chainOps(kScoutDim, kChainLayers) / us;
  ln.startDim = firstDimAfterScout(ln.lastRate, kChainLayers, runCapUs);
  XPUPEAK_VLOG("%s: %lld-wide x%d %s scout %.1f ms%s\n", tag.c_str(), (long long)kScoutDim, kChainLayers,
               ln.name.c_str(), us / 1.0e3,
               ln.startDim == kScoutDim ? ", too slow for the first size: climbing from the scout's" : "");
}

void GemmRow::climb()
{
  int64_t firstDim = kMinDim;
  for (const Lane &ln : lanes)
    firstDim = std::min(firstDim, ln.startDim);
  for (int64_t D = firstDim; D <= kMaxDim && !race.done() && wrong.empty(); D *= 2)
  {
    if (xpupeak::cancelRequested() || !fitsMemory(D))
      break;
    std::vector<double> rate(lanes.size(), 0.0), raceUs(lanes.size(), 0.0);
    for (size_t f = 0; f < lanes.size() && wrong.empty(); f++)
      if (race.runs(f) && D >= lanes[f].startDim && !climbWidth(lanes[f], D, rate[f], raceUs[f]))
        race.drop(f);
    settle(D, rate, raceUs);
  }
  // Whole-ladder backstop, per form: real work grows with the cube of the
  // size, so anything near flat computed nothing.
  for (Lane &ln : lanes)
    if (ln.best > 0.0 && ln.folds.ladderFlat())
      ln.folded(foldReason(whose(ln), "the timings do not scale with the problem size and mean nothing"));
}

bool GemmRow::fitsMemory(int64_t D) const
{
  const uint64_t bytes = rungBytes(plan, dev.accel, D), budget = maxRungBytes();
  if (bytes <= budget)
    return true;
  XPUPEAK_VLOG("%s: %lld-wide layers need %llu MB of a %llu MB budget, stopping\n", tag.c_str(), (long long)D,
               (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
  return false;
}

// One width in one form: its `rate`, and what building it cost the race.
bool GemmRow::climbWidth(Lane &ln, int64_t D, double &rate, double &raceUs)
{
  if (!proven(ln, D) || !quickEnough(ln, D))
    return false;
  Built b = buildRung(ln, D);
  if (!b.s)
    return false;
  const LitertMeasurement m = timeRung(ln, D, b);
  if (m.meanUs <= 0.0 || !wrong.empty())
    return false;

  ln.rungs++;
  const double ops = chainOps(D, kChainLayers), r = ops * 1.0e6 / m.meanUs;
  ln.lastRate = ops / m.meanUs;
  XPUPEAK_VLOG("%s: %lld-wide x%d %s -> %.3f (%.1f us, %u iters)\n", tag.c_str(), (long long)D, kChainLayers,
               ln.name.c_str(), r, m.meanUs, m.iters);
  if (foldedAt(ln, D, m.meanUs))
    return false;
  rate = r;
  raceUs = b.raceUs;

  if (!goesOn(ln, D, r, m.meanUs, b.us) || measuredPastCap(ln, D, m.probeUs))
    return false;
  // A size that compiled past the cap anyway is kept, and ends this
  // form's climb.  The first may exceed it once: its time seeds the
  // next size's plan, which the guard then refuses.
  if (D != ln.startDim && b.overran)
  {
    XPUPEAK_VLOG("%s: %s compiled past the cap at %lld-wide layers, stopping\n", tag.c_str(), ln.name.c_str(),
                 (long long)D);
    return false;
  }
  ln.builds.built(b.us);
  return true;
}

// Whether the form's answer was proven over sums this deep (ArithProof::upTo).
bool GemmRow::proven(const Lane &ln, int64_t D) const
{
  if (ln.upTo <= 0 || D <= ln.upTo)
    return true;
  XPUPEAK_VLOG("%s: %lld-wide %s: its answer is exact up to sums of %lld products, stopping\n", tag.c_str(),
               (long long)D, ln.name.c_str(), (long long)ln.upTo);
  return false;
}

// Whether one run would finish in reasonable time at the rate the width before
// managed.
bool GemmRow::quickEnough(Lane &ln, int64_t D)
{
  const double us = ln.lastRate > 0.0 ? chainOps(D, kChainLayers) / ln.lastRate : 0.0;
  const RunPast past = runPast(us, kChainLayers, runCapUs);
  if (past == RunPast::Neither)
    return true;
  if (past == RunPast::GpuCap)
    XPUPEAK_VLOG("%s: %lld-wide %s would keep the GPU busy ~%.2f s a run, past --max-time-ml-gpu (%.2f s), "
                 "stopping\n",
                 tag.c_str(), (long long)D, ln.name.c_str(), us / 1.0e6, runCapUs / 1.0e6);
  else
    XPUPEAK_VLOG("%s: %lld-wide %s would take ~%.1f s per multiply, stopping\n", tag.c_str(), (long long)D,
                 ln.name.c_str(), us / kChainLayers / 1.0e6);
  // Before any rung the prediction is the scout's, and it is all the
  // row has to say.
  if (ln.rungs == 0)
    ln.fail(noSizeReason(D, "a " + std::to_string(kScoutDim) + "-wide chain", "a " + std::to_string(D) + "-wide one",
                         us, past, "a run"),
            ResultStatus::Error);
  return false;
}

// One width in one form, within the compile cap (ChainBuilds::plan); no session
// where it could not be built or left the accelerator.
GemmRow::Built GemmRow::buildRung(Lane &ln, int64_t D)
{
  Built b;
  const std::string key = std::to_string(D) + "-wide x" + std::to_string(kChainLayers) + " " + ln.name;
  const xpupeak::MlBuildPlan buildPlan = ln.builds.plan(D, /*confirming=*/ln.plateau.flat > 0);
  xpupeak::MlBuild build({"gemm", label, key, chainSize(ln, D)}, buildPlan);
  if (build.refused())
  {
    // Before any rung, the scout's prediction is all the row has to say.
    if (ln.rungs == 0)
      ln.fail(build.reason(), build.status());
    return b;
  }

  auto model = [&] { return litertMatMulChainModel(ln.plan, D, kChainLayers, kSeedWidth, ln.form.conv1x1); };
  // A form's first rung is also profiled once, in a session of its
  // own: the kernel name is the row's evidence of what ran, and
  // profiling costs enough on the GPU (every kernel waited on) that it
  // never touches a timed session.
  if (ln.rungs == 0 && ln.kernel.empty())
  {
    ln.kernel = litertProfiledKernel(rt, dev, model, litertConfigFor(ln.plan, ln.form, true), ln.plan,
                                     {"gemm", label, key + " profiled", chainSize(ln, D)}, buildPlan);
    if (!ln.kernel.empty())
      XPUPEAK_VLOG("%s: %s kernel '%s'\n", tag.c_str(), ln.name.c_str(), ln.kernel.c_str());
  }

  std::string err;
  auto bytes = model();
  build.run([&] {
    return (b.s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(ln.plan, ln.form), err)) !=
           nullptr;
  });
  if (!b.s)
  {
    // Larger sizes need strictly more of everything.
    XPUPEAK_VLOG("%s: %lld-wide %s create failed: %s\n", tag.c_str(), (long long)D, ln.name.c_str(), err.c_str());
    ln.fail(err);
    return b;
  }
  b.us = build.us();
  b.overran = build.overran();
  if (!b.s->onDevice())
  {
    const std::string why = b.s->offDevice();
    XPUPEAK_VLOG("%s: %lld-wide %s %s\n", tag.c_str(), (long long)D, ln.name.c_str(), why.c_str());
    ln.fail(why);
    b.s.reset();
  }
  return b;
}

// Time a built width, and let it go.
LitertMeasurement GemmRow::timeRung(Lane &ln, int64_t D, Built &b)
{
  LitertMeasurement m;
  std::string err;
  if (!litertBindScalar(*b.s, ln.plan, err))
  {
    ln.fail(err, ResultStatus::Error);
    return m;
  }
  m = litertMeasure(*b.s, peak.warmupCount, kLadderSizeBudgetUs, peak.forceIters, peak.specifiedIters);
  b.raceUs = b.s->createUs + b.s->firstRunUs;
  // A wrong answer withholds the whole row, not just the rungs from
  // here up: a rung that came back finite, or another form, is no
  // alibi for the accelerator.
  if (m.meanUs > 0.0)
    wrong = litertNonFiniteReason(*b.s, litertIoType(ln.plan),
                                  "at " + std::to_string(D) + "-wide layers" +
                                      (raced() ? " written as " + ln.name : std::string()));
  b.s.reset();   // the model's memory goes before the next one is built
  if (!wrong.empty())
    XPUPEAK_VLOG("%s: %s\n", tag.c_str(), wrong.c_str());
  if (m.meanUs <= 0.0)
  {
    // Logged whatever the row says: above a measured rung it publishes
    // the rungs below, and this failure would leave no trace.
    XPUPEAK_VLOG("%s: %lld-wide %s run failed: %s\n", tag.c_str(), (long long)D, ln.name.c_str(), m.error.c_str());
    const ResultStatus st = peak.runFailure(rt, dev, v.f, ln.form, m.status, m.error);
    ln.fail(m.error, st);
  }
  return m;
}

// Whether a width's time is a folded chain's (FoldCheck).  The runtime scalar
// makes folding impossible for LiteRT's own runtime; a vendor compiler that
// hoisted the scalar out of the float chain and folded the constant
// product behind it would land here.  It voids what this form
// measured, and the others race on.
bool GemmRow::foldedAt(Lane &ln, int64_t D, double us)
{
  if (ln.folds.take(D, us, floorUs) == FoldCheck::Says::Multiplied)
    return false;
  XPUPEAK_VLOG("%s: %lld-wide %s took %.1f us against a %.1f us floor (previous %.1f us) -- the multiplies were "
               "folded away\n",
               tag.c_str(), (long long)D, ln.name.c_str(), us, floorUs, ln.folds.prevUs);
  ln.folded(foldReason(whose(ln), "the timings do not scale with the problem size, so they "
                                  "measure dispatch and a reduction rather than the matrix "
                                  "multiplies"));
  return true;
}

// Climb to the plateau (kLadderGain, one grace size).
bool GemmRow::goesOn(Lane &ln, int64_t D, double rate, double us, double buildUs)
{
  const double nextUs = 8.0 * us;
  const LadderStep step = ln.take(D, rate, kLadderGain, us, nextUs, buildUs);
  if (step == LadderStep::Fell)
    XPUPEAK_VLOG("%s: %lld-wide %s fell to %.0f%% of the best, and the next size would take ~%.0f s a run, "
                 "stopping\n",
                 tag.c_str(), (long long)D, ln.name.c_str(), 100.0 * rate / ln.best, nextUs / 1.0e6);
  else if (step == LadderStep::Flat)
    XPUPEAK_VLOG("%s: %s: no further gain past %lld-wide layers\n", tag.c_str(), ln.name.c_str(),
                 (long long)ln.bestSize);
  return step == LadderStep::GoesOn;
}

// Measured, not predicted: an extrapolation cannot see a cliff, and
// the next size is eight times the work.
bool GemmRow::measuredPastCap(const Lane &ln, int64_t D, double probeUs) const
{
  if (probeUs / kChainLayers > kLadderMaxPassUs)
  {
    XPUPEAK_VLOG("%s: %lld-wide %s measured %.1f s per multiply, stopping\n", tag.c_str(), (long long)D,
                 ln.name.c_str(), probeUs / kChainLayers / 1.0e6);
    return true;
  }
  if (runCapUs > 0.0 && probeUs > runCapUs)
  {
    XPUPEAK_VLOG("%s: %lld-wide %s measured %.2f s a run, past --max-time-ml-gpu (%.2f s), stopping\n", tag.c_str(),
                 (long long)D, ln.name.c_str(), probeUs / 1.0e6, runCapUs / 1.0e6);
    return true;
  }
  return false;
}

// Closes the forms a width's rates settle, where at least two ran.
void GemmRow::settle(int64_t D, const std::vector<double> &rate, const std::vector<double> &raceUs)
{
  if (std::count_if(rate.begin(), rate.end(), [](double r) { return r > 0.0; }) < 2)
    return;
  auto open = [&] {
    size_t n = 0;
    for (size_t f = 0; f < lanes.size(); f++)
      n += race.runs(f);
    return n;
  };
  const size_t before = open();
  race.settle(rate, raceUs);
  if (open() != 1 || before == 1)
    return;
  for (size_t f = 0; f < lanes.size(); f++)
    if (race.runs(f))
      XPUPEAK_VLOG("%s: forms settled at %lld-wide layers: %s go on\n", tag.c_str(), (long long)D,
                   lanes[f].name.c_str());
}

void GemmRow::fileRow(logger::TestScope &test, const std::string &id, logger::EmitOptions &o)
{
  const Lane *win = &lanes.front();
  for (const Lane &ln : lanes)
    if (ln.best > win->best)
      win = &ln;
  if (!wrong.empty() || win->best <= 0.0)
  {
    // The row's reason: a wrong answer first, then an error (a caught
    // fold, a failed run) over a capability, and the first form's over the
    // others'.
    LadderFailure l{wrong, ResultStatus::Error};
    for (const Lane &ln : lanes)
      if (ln.wrongForm)
        l.fail(ln.outWhy, ResultStatus::Error);
    if (l.firstErr.empty())
      l = ladderFailure(lanes);
    if (l.firstErr.empty())
      l = {"no size could be measured", ResultStatus::Error};
    test.skip(id, l.errStatus, l.firstErr, o);
    return;
  }

  if (plan.integerOps)
    o.description = v.f == LitertFormat::Int16x8
                        ? "int16 activations over int8 weights; the answer is exact int16x8 arithmetic."
                        : "int8 activations and weights; the answer is exact int8 arithmetic.";
  else
    o.description = litertNameTotal(v.f, peak.runningTotal(rt, dev, v.f, win->form), o.dims, v.note);
  // The winner, in what was raced: how its layers were written, whether the
  // GPU's 8-bit kernels were allowed, and which pipeline built its GPU graph.
  std::string winner;
  if (racesSpelling())
    winner = win->form.conv1x1 ? " as 1x1 convolutions" : " as FULLY_CONNECTED";
  if (raced())
    winner += litertGpuFormWords(plan, win->form);
  o.description += "  Fastest at " + std::to_string(win->bestSize) + "-wide layers" + winner;
  if (!win->kernel.empty())
    o.description += std::string(winner.empty() ? ", as `" : ", run as `") + win->kernel + "`";
  // What its own int8 or int16 inputs and outputs did is the accuracy row's to say.
  if (win->form.floatIo)
    o.description += ", with float inputs and outputs";
  o.description += ".";
  if (plan.integerOps)
    o.description += xpupeak::depthClause(peak.proof(rt, dev, v.f, win->form));
  o.dims.set({xpupeak::Dim::ProblemSize, win->bestSize});
  // Where the layers' spelling was raced, the one that won: the ONNX
  // backend's words for its two int8 rows.
  if (racesSpelling())
    o.dims.set({xpupeak::Dim::Form, win->form.conv1x1 ? "conv1x1" : "matmul"});
  // The format's accuracy row reads the form that won (numeric_error.cpp).
  if (raced())
    litertNoteRaceWinner(&peak, dev, v.f, win->form);
  xpupeak::markFp32Reduced(o.dims, o.description, v.note, peak.answerCheck(rt, dev, v.f, win->form),
                           "this accelerator's");
  test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
            (float)win->best, o);
}

// The cost of asking, measured once a device: a 64^3 multiply whose arithmetic
// is nothing, so its time is submission and the reduction.  0 where it could
// not be read.
double submissionFloorUs(const LitertPeak &peak, const LitertRuntime &rt, const litert_device_info_t &dev)
{
  double floorUs = 0.0;
  const LitertPlan fp = litertPlanFor(LitertFormat::Fp32, dev.accel);
  std::string err;
  xpupeak::MlBuild build({"gemm", "fp32", std::to_string(kFloorDim) + "^3 floor",
                          xpupeak::mlChainSize("fp32", (double)kFloorDim, (double)kFloorDim, 1)},
                         xpupeak::MlBuildPlan::first(xpupeak::kMlMaxChainCreateUs));
  auto bytes = litertMatMulModel(fp, kFloorDim, kFloorDim, kFloorDim);
  std::unique_ptr<LitertSession> s;
  build.run([&] { return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(fp), err)) != nullptr; });
  if (s && s->onDevice() && litertBindScalar(*s, fp, err))
  {
    auto m = litertMeasure(*s, peak.warmupCount, 200000, false, 0, 50);
    if (m.meanUs > 0.0)
      floorUs = m.meanUs;
  }
  XPUPEAK_VLOG("gemm[%s]: submission floor %.1f us\n", dev.displayName.c_str(), floorUs);
  return floorUs;
}

} // namespace

int LitertPeak::runGemm(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg)
{
  logger::TestSpec testSpec{"flops",
      "Matrix-multiply rate on this accelerator, one data type per row: "
      "sixteen chained square matmuls in one dispatch, swept over layer width "
      "and reported at its best.  Each row names the kernel that ran, and a "
      "format LiteRT hands back to the CPU, or whose answer is not the arithmetic "
      "it is named for, reports unsupported.",
      TestShape::Heterogeneous, "data type"};
  auto test = currentDeviceScope->beginTest(testSpec);
  const double floorUs = submissionFloorUs(*this, rt, dev);
  for (const Variant &v : kVariants)
  {
    if (xpupeak::cancelRequested())
      break;
    GemmRow{*this, rt, dev, v, gpuRunCapUs(dev.deviceType, cfg), floorUs}.run(test);
  }
  test.end();
  return 0;
}

#endif // ENABLE_LITERT
