#ifdef ENABLE_LITERT

// convolution: 2-D convolution peak through LiteRT.
//
// Mobile accelerators were built for convolution before they were asked to
// do anything else -- every NPU's headline TOPS figure is an int8
// convolution -- and the gap between this and gemm is an
// architectural number in its own right.  One row per format, fp32, fp16
// and full-integer int8, at a fixed 256 channels: a 3x3 at stride 2 raced
// against a 1x1 (arithmetically a matmul per pixel) at every feature-map
// size, each swept until its rate stops improving, the faster reported and
// named in `form`.  The recipe is the three ML backends'
// (include/common/ml/ml_conv.h, whose kShapes says why the 3x3's stride is 2:
// at 1, the GPU accelerator runs it as `convolution_winograd_3x3`); the int8
// row is this backend's own, because TFLite is where int8 convolution ships,
// and is there only for a shape whose answer is exact int8 arithmetic
// (proof.cpp).

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml/ml_conv.h>
#include <common/reading_id.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace xpupeak::ml_conv;

namespace
{

// Everything a rung holds at once (litertHeldBytes), capped at a quarter of
// physical memory and at a ceiling that still admits the 1024-square int8
// maps XNNPACK and a discrete GPU are fastest at: 2 GB, and 4.5 GB on the GPU
// accelerator, which holds an int8 map as floats.
uint64_t maxRungBytes(LitertAccel accel)
{
  return xpupeak::memoryBudget(accel == LitertAccel::Gpu ? 4608ull << 20 : 2ull << 30);
}

struct Format
{
  LitertFormat f;
  const char *note;
};

// A row's first sentence is its format's -- once it is known, with what the
// winner's answer shows was multiplied (proof.cpp) -- the second which form
// won and where it peaked.
const Format kFormats[] = {
    {LitertFormat::Fp32, "Full 32-bit precision."},
    {LitertFormat::Fp16, "fp16 operands."},
    {LitertFormat::Int8Qdq, "int8 activations and per-channel int8 weights."},
};

// One form's climb over feature-map sizes: a shape, through one of the
// GPU's choices.
struct ConvLane : Climb
{
  const Shape *shape = nullptr;
  LitertForm gpu;         // the choice, in the inputs and outputs it answers right with
  LitertPlan plan;        // the format's, in this form (litertFormPlan)
  std::string gpuWords;   // the choice in a row's words, where a row races more than one
  std::string words;      // the shape and the choice, in the log's
  // What keeps it out of the race: a wrong answer from the choice, or one from
  // the shape that is not the format's arithmetic.
  std::string wrong, unproven;
  std::string kernel;

  // Its graph as the checks and the probes spell it: the 1x1 as the
  // matmul's, which it is.
  LitertForm checked() const
  {
    LitertForm form = gpu;
    form.conv1x1 = shape->kernel == 1;
    return form;
  }
};

// One format's row on one accelerator.
//
// The race is over every shape through every GPU choice, the shapes' order
// outermost: lane f is shape f / choices through choice f % choices, so within a
// shape the first choice listed keeps a tie (gemm.cpp).
struct ConvRow
{
  LitertPeak &peak;
  const LitertRuntime &rt;
  const litert_device_info_t &dev;
  const Format &fmt;
  const double runCapUs;   // the longest one pass may hold a GPU (gpuRunCapUs), 0 elsewhere

  const LitertPlan plan = litertPlanFor(fmt.f, dev.accel);
  const Dims dims = litertFormatDims(fmt.f, plan);
  const std::string id = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
  const std::string tag = "convolution[" + dev.displayName + "/" + id + "]";   // of its log lines
  size_t choices = 1;      // of the GPU's, which each shape races
  std::vector<ConvLane> lanes;
  xpupeak::MultiFormRace race{0};
  bool wrong = false;      // a non-finite read-back, which withholds the row

  void run(logger::TestScope &test);

  // A size's session in one form and what building it cost.
  struct Built
  {
    std::unique_ptr<LitertSession> s;
    double us = 0.0;       // the cliff's, and the next size's plan
    double raceUs = 0.0;   // the race's build cost, as in gemm.cpp
    bool overran = false;
  };
  // One size's readings, a form each.
  struct Readings
  {
    std::vector<double> rate, raceUs;
    std::vector<bool> didWork;
    explicit Readings(size_t forms) : rate(forms, 0.0), raceUs(forms, 0.0), didWork(forms, false) {}
  };

  // The steps, in the order the row takes them; those of one size in one form
  // that return a bool say whether the form stays in the race.
  void listForms();
  bool mayRun(std::string &why, ResultStatus &status);
  void climb();
  bool climbSize(size_t f, int64_t sp, Readings &at);
  bool fitsMemory(const ConvLane &ln, int64_t sp) const;
  bool quickEnough(const ConvLane &ln, int64_t sp) const;
  Built buildRung(ConvLane &ln, int64_t sp);
  LitertMeasurement timeRung(ConvLane &ln, int64_t sp, Built &b);
  bool goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs);
  bool measuredPastCap(const ConvLane &ln, int64_t sp, double probeUs) const;
  void settleChoices(const Readings &at);
  void dropTrailing(int64_t sp, const Readings &at);
  void fileRow(logger::TestScope &test, logger::EmitOptions &o);

  // How many forms of a shape were timed at a size, and whether each did work.
  size_t timedOf(size_t shape, const Readings &at, bool &work) const
  {
    size_t timed = 0;
    for (size_t f = shape * choices; f < (shape + 1) * choices; f++)
      if (at.rate[f] > 0.0)
      {
        timed++;
        work = work && at.didWork[f];
      }
    return timed;
  }
};

void ConvRow::run(logger::TestScope &test)
{
  logger::EmitOptions o;
  o.description = fmt.note;
  o.dims = dims;
  if (plan.integerOps)
    o.unit = "ops";
  std::string why;
  ResultStatus status = ResultStatus::Unsupported;
  if (!mayRun(why, status))
  {
    test.skip(id, status, why, o);
    return;
  }
  climb();
  fileRow(test, o);
}

// The GPU's choices a row races: on a GPU with 8-bit kernels for the
// format, with them disallowed and allowed, and on one with two graph
// pipelines each through both (gemm.cpp has why).  Each is checked once,
// as the same product written as a 1x1 convolution -- the 1x1 shape's own
// graph, and for the 3x3 the nearest one there is -- in the inputs and
// outputs it answers right with.  A choice whose answer is wrong leaves
// the race in both shapes.
void ConvRow::listForms()
{
  std::vector<LitertForm> asked;
  for (int k = 0; k <= (plan.gpuInt8KernelChoice ? 1 : 0); k++)
    asked.push_back(LitertForm{true, k == 1, false});
  std::vector<ConvLane> ofShape;
  for (const LitertForm &a : litertWithPipelines(std::move(asked), plan))
  {
    ConvLane ln;
    ln.gpu = peak.resolveIo(rt, dev, fmt.f, a);
    ln.wrong = peak.wrongAnswer(rt, dev, fmt.f, ln.gpu);
    ln.gpu.conv1x1 = false;
    ln.plan = litertFormPlan(plan, ln.gpu);
    ofShape.push_back(ln);
  }
  choices = ofShape.size();
  for (const Shape &shape : kShapes)
    for (ConvLane ln : ofShape)
    {
      ln.shape = &shape;
      if (choices > 1)
        ln.gpuWords = litertGpuFormWords(plan, ln.gpu);
      ln.words = " " + std::string(shape.form) + ln.gpuWords;
      lanes.push_back(ln);
    }
  race = xpupeak::MultiFormRace(lanes.size());
}

// Whether the row has a form worth timing.
bool ConvRow::mayRun(std::string &why, ResultStatus &status)
{
  if (!plan.applies)
  {
    why = plan.whyNot;
    return false;
  }
  listForms();
  // What the row is named for is asked of each shape itself (unprovenAnswer,
  // proof.cpp), since one kernel may be integer and the other not: an RTX
  // 5060 runs the 1x1 through LiteRT's 8-bit kernels exactly, and the 3x3 in
  // float.  A shape that is not the format's arithmetic leaves the race.
  size_t out = 0;
  const ConvLane *told = nullptr;   // the first form that answers right
  for (size_t f = 0; f < lanes.size(); f++)
  {
    ConvLane &ln = lanes[f];
    if (ln.wrong.empty())
    {
      ln.unproven = peak.unprovenAnswer(rt, dev, fmt.f, ln.checked(), ln.shape->kernel, ln.shape->stride);
      if (!told)
        told = &ln;
    }
    const std::string &kept = ln.wrong.empty() ? ln.unproven : ln.wrong;
    if (kept.empty())
      continue;
    XPUPEAK_VLOG("%s:%s: %s\n", tag.c_str(), ln.words.c_str(), kept.c_str());
    race.drop(f);
    out++;
  }
  if (out < lanes.size())
    return true;
  why = told ? told->unproven : lanes.front().wrong;
  if (!told)
    status = ResultStatus::Error;
  return false;
}

void ConvRow::climb()
{
  for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done(); sp *= 2)
  {
    if (xpupeak::cancelRequested())
      break;
    Readings at(lanes.size());
    for (size_t f = 0; f < lanes.size() && !wrong; f++)
      if (race.runs(f) && !xpupeak::cancelRequested() && !climbSize(f, sp, at))
        race.drop(f);
    if (wrong)
      break;
    settleChoices(at);
    dropTrailing(sp, at);
  }
}

// One size in one form.
bool ConvRow::climbSize(size_t f, int64_t sp, Readings &at)
{
  ConvLane &ln = lanes[f];
  if (!fitsMemory(ln, sp) || !quickEnough(ln, sp))
    return false;
  Built b = buildRung(ln, sp);
  if (!b.s)
    return false;
  const LitertMeasurement m = timeRung(ln, sp, b);
  if (m.meanUs <= 0.0 || wrong)
    return false;

  at.didWork[f] = ln.doesWork(m.meanUs);
  const double flops = convFlops(*ln.shape, sp);
  at.rate[f] = flops * 1.0e6 / m.meanUs;
  at.raceUs[f] = b.raceUs;
  ln.lastRate = flops / m.meanUs;
  XPUPEAK_VLOG("%s: %lld%s -> %.3f (%.1f us)\n", tag.c_str(), (long long)sp, ln.words.c_str(), at.rate[f], m.meanUs);

  if (!goesOn(ln, sp, at.rate[f], m.meanUs, b.us) || measuredPastCap(ln, sp, m.probeUs))
    return false;
  // A compile cliff, or a size that compiled past the cap anyway, is
  // kept and ends the climb.
  const bool cliff = ln.prevCreateUs > 0.0 && b.us > xpupeak::kMlCreateGrowthFloor &&
                     b.us > ln.prevCreateUs * xpupeak::kMlCreateGrowthFactor;
  ln.prevCreateUs = b.us;
  return !cliff && !(sp != kMinSpatial && b.overran);
}

bool ConvRow::fitsMemory(const ConvLane &ln, int64_t sp) const
{
  const Elements n = elementsOf(*ln.shape, sp);
  LitertHeld held;
  held.grid = n.map;
  held.weights = n.filter;
  held.weightBytes = litertElemBytes(plan.weight, (int64_t)n.filter);
  held.activations = n.activations;
  const uint64_t bytes = litertHeldBytes(plan, dev.accel, held), budget = maxRungBytes(dev.accel);
  if (bytes <= budget)
    return true;
  XPUPEAK_VLOG("%s: %lld%s needs %llu MB of a %llu MB budget, stopping\n", tag.c_str(), (long long)sp,
               ln.words.c_str(), (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
  return false;
}

// Whether one pass would finish in reasonable time at the rate the size before
// managed.
bool ConvRow::quickEnough(const ConvLane &ln, int64_t sp) const
{
  const double us = ln.lastRate > 0.0 ? convFlops(*ln.shape, sp) / ln.lastRate : 0.0;
  if (us > kLadderMaxPassUs)
  {
    XPUPEAK_VLOG("%s: %lld%s would take too long, stopping\n", tag.c_str(), (long long)sp, ln.words.c_str());
    return false;
  }
  // On a GPU a pass is also held to what one run may keep the device
  // busy (gpuRunCapUs): a driver resets a GPU held too long.
  if (runCapUs > 0.0 && us > runCapUs)
  {
    XPUPEAK_VLOG("%s: %lld%s would keep the GPU busy ~%.2f s a pass, past --max-time-ml-gpu (%.2f s), stopping\n",
                 tag.c_str(), (long long)sp, ln.words.c_str(), us / 1.0e6, runCapUs / 1.0e6);
    return false;
  }
  return true;
}

// One size in one form, within the compile cap; no session where it could not
// be built or left the accelerator.
ConvRow::Built ConvRow::buildRung(ConvLane &ln, int64_t sp)
{
  Built b;
  const Shape &v = *ln.shape;
  // A doubled map compiles in up to four times the time -- above
  // what every session here costs whatever its graph
  // (litertCreateFloorUs), which on a MediaTek APU is 15 s and alone
  // would end the climb after its first size.
  // Checked before paying for the build (xpupeak::MlBuild); the
  // first size is a first build.
  const double floorUs = std::min(litertCreateFloorUs(dev.accel), ln.prevCreateUs);
  const xpupeak::MlBuildPlan buildPlan = xpupeak::MlBuildPlan::predicted(
      ln.prevCreateUs > 0.0 ? floorUs + (ln.prevCreateUs - floorUs) * 4.0 : 0.0, xpupeak::kMlMaxCreateUs);
  const std::string key = std::to_string(sp) + ln.words;
  const xpupeak::MlGraphSize size = graphSize(id + ln.words, v, sp);
  xpupeak::MlBuild build({"convolution", id, key, size}, buildPlan);
  if (build.refused())
  {
    // Before any size, the refusal is all this shape has to say.
    if (ln.rungs == 0)
      ln.fail(build.reason(), build.status());
    return b;
  }

  auto model = [&] { return litertConvModel(ln.plan, kChannels, sp, v.kernel, v.stride); };
  if (ln.rungs == 0 && ln.kernel.empty())
    ln.kernel = litertProfiledKernel(rt, dev, model, litertConfigFor(ln.plan, ln.gpu, true), ln.plan,
                                     {"convolution", id, key + " profiled", size}, buildPlan);
  std::string err;
  auto bytes = model();
  build.run([&] {
    return (b.s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(ln.plan, ln.gpu), err)) != nullptr;
  });
  if (!b.s)
  {
    XPUPEAK_VLOG("%s: %lld%s create failed: %s\n", tag.c_str(), (long long)sp, ln.words.c_str(), err.c_str());
    ln.fail(err);
    return b;
  }
  b.us = build.us();
  b.overran = build.overran();
  if (!b.s->onDevice())
  {
    ln.fail(b.s->offDevice());
    b.s.reset();
  }
  return b;
}

// Time a built size, and let it go.
LitertMeasurement ConvRow::timeRung(ConvLane &ln, int64_t sp, Built &b)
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
  std::string nonFinite;
  if (m.meanUs > 0.0)
    nonFinite = litertNonFiniteReason(*b.s, litertIoType(ln.plan), whereRead(*ln.shape, sp) + ln.gpuWords);
  b.s.reset();
  if (m.meanUs <= 0.0)
  {
    // Logged whatever the row says: above a measured size it
    // publishes the sizes below, and this failure would leave no
    // trace.
    XPUPEAK_VLOG("%s: %lld%s run failed: %s\n", tag.c_str(), (long long)sp, ln.words.c_str(), m.error.c_str());
    const ResultStatus st = peak.runFailure(rt, dev, fmt.f, ln.checked(), m.status, m.error);
    ln.fail(m.error, st);
  }
  // A wrong answer from any form withholds the whole row, as in
  // gemm.cpp.
  if (!nonFinite.empty())
  {
    XPUPEAK_VLOG("%s: %s\n", tag.c_str(), nonFinite.c_str());
    for (ConvLane &l : lanes)
    {
      l.best = 0.0;
      l.firstErr = nonFinite;
      l.errStatus = ResultStatus::Error;
    }
    wrong = true;
  }
  return m;
}

// Climb to the plateau (kLadderGain, one grace size); the next map is four
// times the work.
bool ConvRow::goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs)
{
  const double nextUs = 4.0 * us;
  const LadderStep step = ln.take(sp, rate, kLadderGain, us, nextUs, buildUs);
  if (step == LadderStep::Fell)
    XPUPEAK_VLOG("%s: %lld%s fell to %.0f%% of the best, and the next size would take ~%.0f s a pass, stopping\n",
                 tag.c_str(), (long long)sp, ln.words.c_str(), 100.0 * rate / ln.best, nextUs / 1.0e6);
  return step == LadderStep::GoesOn;
}

// Measured, not predicted: an extrapolation cannot see a cliff, and the next
// map is four times the work.
bool ConvRow::measuredPastCap(const ConvLane &ln, int64_t sp, double probeUs) const
{
  if (probeUs > kLadderMaxPassUs)
    return true;
  if (runCapUs > 0.0 && probeUs > runCapUs)
  {
    XPUPEAK_VLOG("%s: %lld%s measured %.2f s a pass, past --max-time-ml-gpu (%.2f s), stopping\n", tag.c_str(),
                 (long long)sp, ln.words.c_str(), probeUs / 1.0e6, runCapUs / 1.0e6);
    return true;
  }
  return false;
}

// Within a shape, the GPU's choices settle as gemm's do (MultiFormRace), at a
// size where every one timed did work.
void ConvRow::settleChoices(const Readings &at)
{
  for (size_t sh = 0; sh < kShapeCount && choices > 1; sh++)
  {
    bool work = true;
    if (timedOf(sh, at, work) < 2 || !work)
      continue;
    std::vector<double> mine(lanes.size(), 0.0);
    for (size_t f = sh * choices; f < (sh + 1) * choices; f++)
      mine[f] = at.rate[f];
    race.settle(mine, at.raceUs);
  }
}

// Across the shapes, a form that trails the fastest by kFormRaceBehind drops
// out, at a size both ran and every form timed did work.  Only a clear loser:
// two programs' margin moves with the map, and a tie at one size says nothing
// about the next (FormRace::dropTrailing).
void ConvRow::dropTrailing(int64_t sp, const Readings &at)
{
  bool work = true;
  for (size_t sh = 0; sh < kShapeCount; sh++)
    if (timedOf(sh, at, work) == 0)
      return;
  if (!work)
    return;
  const size_t lead = std::max_element(at.rate.begin(), at.rate.end()) - at.rate.begin();
  for (size_t f = 0; f < lanes.size(); f++)
    if (race.runs(f) && at.rate[f] > 0.0 && at.rate[lead] >= at.rate[f] * xpupeak::kFormRaceBehind)
    {
      XPUPEAK_VLOG("%s:%s trails%s by %.2fx at %lld, out of the race\n", tag.c_str(), lanes[f].words.c_str(),
                   lanes[lead].words.c_str(), at.rate[lead] / at.rate[f], (long long)sp);
      race.drop(f);
    }
}

// The fastest form's best, or why none has one.
void ConvRow::fileRow(logger::TestScope &test, logger::EmitOptions &o)
{
  const ConvLane *win = &lanes.front();
  for (const ConvLane &ln : lanes)
  {
    if (ln.best > win->best)
      win = &ln;
    XPUPEAK_VLOG("%s:%s best %.3f at %lld\n", tag.c_str(), ln.words.c_str(), ln.best, (long long)ln.bestSize);
  }
  if (win->best <= 0.0)
  {
    LadderFailure l = ladderFailure(lanes);
    for (const ConvLane &ln : lanes)
      if (!ln.wrong.empty())
        l.fail(ln.wrong, ResultStatus::Error);
    test.skip(id, l.errStatus, l.firstErr.empty() ? "no size could be measured" : l.firstErr, o);
    return;
  }

  // The row names its winning shape in `form`, a GPU's choices in its
  // words (gpuWords), and the arithmetic that shape's answer shows.
  const Shape &shape = *win->shape;
  o.dims.set({xpupeak::Dim::Form, shape.form});
  o.description =
      plan.integerOps
          ? "int8 activations and per-channel int8 weights; the answer is exact int8 arithmetic."
          : litertNameTotal(fmt.f, peak.runningTotal(rt, dev, fmt.f, win->checked(), shape.kernel, shape.stride),
                            o.dims, fmt.note);
  o.description += fastestAs(shape, win->bestSize) + win->gpuWords;
  if (!win->kernel.empty())
    o.description += ", as `" + win->kernel + "`";
  if (win->gpu.floatIo)
    o.description += ", with float inputs and outputs";
  o.description += ".";
  xpupeak::markFp32Reduced(o.dims, o.description, fmt.note, peak.answerCheck(rt, dev, fmt.f, win->gpu),
                           "this accelerator's");
  test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
            (float)win->best, o);
}

} // namespace

int LitertPeak::runConv(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(
      convSpec("this accelerator",
               "  A format whose answer is not the arithmetic it is named for reports unsupported.", "format"));
  for (const Format &fmt : kFormats)
  {
    if (xpupeak::cancelRequested())
      break;
    ConvRow{*this, rt, dev, fmt, gpuRunCapUs(dev.deviceType, cfg)}.run(test);
  }
  test.end();
  return 0;
}

#endif // ENABLE_LITERT
