#ifdef ENABLE_COREML

// convolution: 2-D convolution peak through Core ML.
//
// Accelerators were built for convolution before they were asked to do
// anything else, and the gap between this and gemm is an
// architectural number in its own right.  One row per data type, fp16 and
// fp32, at a fixed 256 channels: a 3x3 at stride 2 raced against a 1x1
// (arithmetically a matmul per pixel) at every feature-map size, each
// swept until its rate stops improving, the faster reported and named in
// `form`.  Neither wins everywhere: the Neural Engine reads 4.66 TFLOPS as a
// 1x1 against 4.24 as the 3x3, the CPU 1.32 against 2.00.  The recipe is the
// three ML backends' (include/common/ml/ml_conv.h, whose kShapes says why the
// 3x3's stride is 2).

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/ml/ml_conv.h>
#include <common/reading_id.h>

#include <memory>
#include <string>
#include <vector>

using namespace xpupeak::ml_conv;

namespace
{

// Everything a rung holds at once (coremlHeldBytes), capped at a quarter of
// physical memory and at 3 GB.
uint64_t maxRungBytes() { return xpupeak::memoryBudget(3ull << 30); }

// Each carries its reading's dims, which name it.  xpupeak::DType is
// qualified, never used: this file's own DType is the table row.
struct DType
{
  int dtype;
  xpupeak::DType type;
  const char *note;
};

// A row's description is its type's note -- for fp16 with the type the
// shape that won adds its products up in -- then a sentence on which shape
// won and where it peaked.
const DType kDTypes[] = {
    {CML_FP16, xpupeak::DType::Fp16, "fp16 operands."},
    {CML_FP32, xpupeak::DType::Fp32, "Full 32-bit precision."},
};

// One shape's climb over feature-map sizes.
struct ConvLane : Climb
{
  const Shape *shape = nullptr;
  std::string tag;   // of its log lines
  double prevPrevCreateUs = 0.0;
  std::string offDeviceNote, glueNote;
};

// One data type's row on one compute unit.  Its two shapes climb side by side,
// one size at a time, and a size at which both did work drops a clear loser
// (dropTrailingShape).
struct ConvRow
{
  CoreMLPeak &peak;
  const coreml_device_info_t &dev;
  const DType &dt;
  const double runCapUs;   // the longest one prediction may hold a GPU (gpuRunCapUs), 0 elsewhere

  const int spec = coremlSpecVersion();
  const CoremlWeight format = dt.dtype == CML_FP32 ? CoremlWeight::Fp32 : CoremlWeight::Fp16;
  const Dims dims{{xpupeak::Dim::Dtype, dt.type}};
  const std::string id = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
  // The type each shape adds fp16 products up in, which the row is named
  // for (proof.cpp): asked of the shape itself, the 3x3 included.
  const xpupeak::TotalProof *total[2] = {};

  xpupeak::FormRace race;
  ConvLane lanes[2];
  std::string wrong;       // a non-finite read-back, which withholds the row

  void run(logger::TestScope &test);

  // A size's session and what building it cost.
  struct Built
  {
    std::unique_ptr<CoremlSession> s;
    double us = 0.0;
    bool overran = false;
  };

  // The steps, in the order the row takes them; the ones that return a bool
  // say whether the shape stays in the race.
  bool mayRun(logger::TestScope &test);
  void climb();
  bool climbSize(ConvLane &ln, int64_t sp, double &rate, bool &didWork);
  bool fitsMemory(const ConvLane &ln, int64_t sp) const;
  bool quickEnough(const ConvLane &ln, int64_t sp) const;
  Built buildRung(ConvLane &ln, int64_t sp);
  bool climbsPast(ConvLane &ln, int64_t sp, const Built &b);
  CoremlMeasurement timeRung(ConvLane &ln, int64_t sp, Built &b);
  bool goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs);
  bool measuredPastCap(const ConvLane &ln, int64_t sp, double probeUs) const;
  void fileRow(logger::TestScope &test);

  logger::EmitOptions options() const
  {
    logger::EmitOptions o;
    o.description = dt.note;
    o.dims = dims;
    return o;
  }
};

void ConvRow::run(logger::TestScope &test)
{
  if (!mayRun(test))
    return;
  for (int f = 0; f < 2; f++)
  {
    lanes[f].shape = &kShapes[f];
    lanes[f].tag = "convolution[" + dev.displayName + "/" + id + " " + kShapes[f].form + "]";
    if (dt.type == xpupeak::DType::Fp16)
      total[f] = &peak.convRunningTotal(dev, kShapes[f].kernel, kShapes[f].stride);
  }
  climb();
  fileRow(test);
}

// Whether a ladder is worth building; the row is skipped where not.
bool ConvRow::mayRun(logger::TestScope &test)
{
  // A unit whose answer for this precision, written as a 1x1 convolution,
  // is wrong has no convolution rate worth publishing (wrongAnswer,
  // numeric_error.cpp): the 1x1 shape's operator, and the nearest there is
  // to the 3x3's, whose own kernel goes unchecked.
  if (const std::string why = peak.wrongAnswer(dev, format, false, /*conv1x1=*/true); !why.empty())
  {
    XPUPEAK_VLOG("convolution[%s/%s]: %s\n", dev.displayName.c_str(), id.c_str(), why.c_str());
    test.skip(id, ResultStatus::Error, why, options());
    return false;
  }
  // Nor has fp16 on a CPU with no arithmetic in it (unprovenAnswer,
  // proof.cpp), whichever shape would win.
  if (const std::string lacks = peak.unprovenAnswer(dev, format, false, /*conv1x1=*/true); !lacks.empty())
  {
    XPUPEAK_VLOG("convolution[%s/%s]: %s\n", dev.displayName.c_str(), id.c_str(), lacks.c_str());
    test.skip(id, ResultStatus::Unsupported, lacks, options());
    return false;
  }
  return true;
}

void ConvRow::climb()
{
  for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done() && wrong.empty(); sp *= 2)
  {
    if (xpupeak::cancelRequested())
      break;
    double rate[2] = {0.0, 0.0};
    bool didWork[2] = {false, false};
    for (int f = 0; f < 2 && wrong.empty(); f++)
    {
      const bool second = f == 1;
      if (!race.runs(second) || xpupeak::cancelRequested())
        continue;
      if (!climbSize(lanes[f], sp, rate[f], didWork[f]))
        race.drop(second);
    }
    dropTrailingShape(race, rate, didWork, dev.displayName + "/" + id, std::to_string(sp));
  }
}

// One size of one shape: its `rate`, and whether it was work rather than the
// cost of asking (Climb::doesWork).
bool ConvRow::climbSize(ConvLane &ln, int64_t sp, double &rate, bool &didWork)
{
  if (!fitsMemory(ln, sp) || !quickEnough(ln, sp))
    return false;
  Built b = buildRung(ln, sp);
  if (!b.s)
    return false;
  if (!b.s->onDevice())
    return climbsPast(ln, sp, b);
  const CoremlMeasurement m = timeRung(ln, sp, b);
  if (m.meanUs <= 0.0 || !wrong.empty())
    return false;

  didWork = ln.doesWork(m.meanUs);
  const double flops = convFlops(*ln.shape, sp);
  rate = flops * 1.0e6 / m.meanUs;
  ln.lastRate = flops / m.meanUs;
  XPUPEAK_VLOG("%s: %lld -> %.3f (%.1f us)\n", ln.tag.c_str(), (long long)sp, rate, m.meanUs);

  if (!goesOn(ln, sp, rate, m.meanUs, b.us) || measuredPastCap(ln, sp, m.probeUs))
    return false;
  // A compile cliff, or a size that compiled past the cap anyway, is
  // kept and ends the climb.
  const bool cliff = ln.prevCreateUs > 0.0 && b.us > xpupeak::kMlCreateGrowthFloor &&
                     b.us > ln.prevCreateUs * xpupeak::kMlCreateGrowthFactor;
  ln.prevPrevCreateUs = ln.prevCreateUs;
  ln.prevCreateUs = b.us;
  return !cliff && !(sp != kMinSpatial && b.overran);
}

bool ConvRow::fitsMemory(const ConvLane &ln, int64_t sp) const
{
  const Elements n = elementsOf(*ln.shape, sp);
  const uint64_t elemBytes = coremlElemBytes(dt.dtype, 1);
  const uint64_t bytes = coremlHeldBytes((n.map + n.filter) * elemBytes, n.activations * elemBytes);
  const uint64_t budget = maxRungBytes();
  if (bytes <= budget)
    return true;
  XPUPEAK_VLOG("%s: %lld needs %llu MB of a %llu MB budget, stopping\n", ln.tag.c_str(), (long long)sp,
               (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
  return false;
}

// Whether one prediction would finish in reasonable time at the rate the size
// before managed.
bool ConvRow::quickEnough(const ConvLane &ln, int64_t sp) const
{
  const double us = ln.lastRate > 0.0 ? convFlops(*ln.shape, sp) / ln.lastRate : 0.0;
  if (us > kLadderMaxPassUs)
  {
    XPUPEAK_VLOG("%s: %lld would take too long, stopping\n", ln.tag.c_str(), (long long)sp);
    return false;
  }
  // On a GPU a prediction is also held to what one run may keep the
  // device busy (gpuRunCapUs): a driver resets a GPU held too long.
  if (runCapUs > 0.0 && us > runCapUs)
  {
    XPUPEAK_VLOG("%s: %lld would keep the GPU busy ~%.2f s a prediction, past --max-time-ml-gpu (%.2f s), "
                 "stopping\n",
                 ln.tag.c_str(), (long long)sp, us / 1.0e6, runCapUs / 1.0e6);
    return false;
  }
  return true;
}

// The compile cap is checked before paying for the build (xpupeak::MlBuild,
// mlPredictCreateUs); the first size is a first build.
ConvRow::Built ConvRow::buildRung(ConvLane &ln, int64_t sp)
{
  Built b;
  const Shape &v = *ln.shape;
  const std::string arith = id + " " + v.form;
  xpupeak::MlBuild build({"convolution", arith, std::to_string(sp), graphSize(arith, v, sp)},
                         xpupeak::MlBuildPlan::doubling(ln.prevCreateUs, ln.prevPrevCreateUs,
                                                        /*confirming=*/ln.plateau.flat > 0,
                                                        xpupeak::kMlMaxCreateUs));
  if (build.refused())
  {
    // Before any size, the refusal is all this shape has to say.
    if (ln.rungs == 0)
      ln.fail(build.reason(), build.status());
    return b;
  }
  std::string err;
  const CoremlProgram prog = coremlConvModel(spec, kChannels, sp, v.kernel, v.stride, dt.dtype);
  build.run([&] { return (b.s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!b.s)
  {
    XPUPEAK_VLOG("%s: %lld create failed: %s\n", ln.tag.c_str(), (long long)sp, err.c_str());
    ln.fail(err);
  }
  b.us = build.us();
  b.overran = build.overran();
  return b;
}

// Whether the climb goes on to the next size past one that Core ML would run
// on another unit.
bool ConvRow::climbsPast(ConvLane &ln, int64_t sp, const Built &b)
{
  const std::string why = coremlOffDeviceReason(dev, *b.s);
  XPUPEAK_VLOG("%s: %lld %s\n", ln.tag.c_str(), (long long)sp, why.c_str());
  if (ln.rungs > 0)
  {
    ln.offDeviceNote = "; the " + std::string(coremlKindName(dev.kind)) + " declined larger maps";
    return false;
  }
  ln.fail(why);
  // Too small for the planner is not too big for the unit: a 32x32
  // map stays on the CPU where a 256x256 one goes to the Neural
  // Engine, so the climb goes on.  A shape the unit cannot run at
  // all will not become runnable by growing.
  return b.s->offDeviceCapable();
}

// Time a built size, and let it go.
CoremlMeasurement ConvRow::timeRung(ConvLane &ln, int64_t sp, Built &b)
{
  CoremlMeasurement m;
  std::string err;
  if (!coremlBindScalar(*b.s, "s", dt.dtype, err))
  {
    ln.fail(err, ResultStatus::Error);
    return m;
  }
  m = coremlMeasure(*b.s, peak.warmupCount, kLadderSizeBudgetUs, peak.forceIters, peak.specifiedIters);
  if (m.meanUs > 0.0)
  {
    ln.glueNote = coremlGlueNote(*b.s);
    // A wrong answer from either shape withholds the whole row, as in
    // gemm.cpp.
    wrong = coremlNonFiniteReason(*b.s, "out", dt.dtype, whereRead(*ln.shape, sp));
    if (!wrong.empty())
      XPUPEAK_VLOG("%s: %s\n", ln.tag.c_str(), wrong.c_str());
  }
  else
  {
    // Logged whatever the row says: above a measured size it publishes
    // the sizes below, and this failure would leave no trace.
    XPUPEAK_VLOG("%s: %lld run failed: %s\n", ln.tag.c_str(), (long long)sp, m.error.c_str());
    ln.fail(m.error, m.status);
  }
  b.s.reset();
  return m;
}

// Climb to the plateau (kLadderGain, one grace size); the next map is four
// times the work.
bool ConvRow::goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs)
{
  const double nextUs = 4.0 * us;
  const LadderStep step = ln.take(sp, rate, kLadderGain, us, nextUs, buildUs);
  if (step == LadderStep::Fell)
    XPUPEAK_VLOG("%s: %lld fell to %.0f%% of the best, and the next size would take ~%.0f s a prediction, "
                 "stopping\n",
                 ln.tag.c_str(), (long long)sp, 100.0 * rate / ln.best, nextUs / 1.0e6);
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
    XPUPEAK_VLOG("%s: %lld measured %.2f s a prediction, past --max-time-ml-gpu (%.2f s), stopping\n",
                 ln.tag.c_str(), (long long)sp, probeUs / 1.0e6, runCapUs / 1.0e6);
    return true;
  }
  return false;
}

// The faster shape's best, or why neither has one.
void ConvRow::fileRow(logger::TestScope &test)
{
  const int w = lanes[1].best > lanes[0].best ? 1 : 0;
  const ConvLane &win = lanes[w];
  XPUPEAK_VLOG("convolution[%s/%s]: %s best %.3f at %lld, %s best %.3f at %lld\n", dev.displayName.c_str(),
               id.c_str(), kShapes[0].form, lanes[0].best, (long long)lanes[0].bestSize, kShapes[1].form,
               lanes[1].best, (long long)lanes[1].bestSize);
  logger::EmitOptions o = options();
  if (!wrong.empty() || win.best <= 0.0)
  {
    // The reason a row gives is a non-finite read-back's, else its shapes'.
    LadderFailure l = ladderFailure(lanes);
    if (!wrong.empty())
      l = {wrong, ResultStatus::Error};
    test.skip(id, l.errStatus, l.firstErr.empty() ? "no size could be measured" : l.firstErr, o);
    return;
  }
  o.dims.set({xpupeak::Dim::Form, win.shape->form});
  if (total[w])
  {
    o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(*total[w], xpupeak::DType::Fp16)});
    o.description = xpupeak::totalClause(*total[w], "fp16") + ".";
  }
  o.description += fastestAs(*win.shape, win.bestSize) + win.offDeviceNote + win.glueNote + ".";
  xpupeak::markFp32Reduced(
      o.dims, o.description, dt.note,
      peak.answerCheck(dev, format, /*conv1x1=*/true).layout[0],
      "this compute unit's");
  test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
            (float)win.best, o);
}

} // namespace

int CoreMLPeak::runConv(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(convSpec("this compute unit", "", "data type"));
  for (const DType &dt : kDTypes)
  {
    if (xpupeak::cancelRequested())
      break;
    ConvRow{*this, dev, dt, gpuRunCapUs(dev.deviceType, cfg)}.run(test);
  }
  test.end();
  return 0;
}

#endif // ENABLE_COREML
