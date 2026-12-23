#ifdef ENABLE_COREML

// gemm: matrix-multiply peak through Core ML, on whichever of the
// Neural Engine, the GPU and the CPU this device row names.
//
// The shape is the ONNX backend's (src/onnx/gemm.cpp): sixteen distinct
// square layers chained in one prediction, each layer's product the next
// one's activations, swept over layer width.  The weights are model
// constants and the last product is reduced to one row, so nothing large
// crosses the host boundary per run, and the chain starts from a 64-wide seed
// that takes a runtime scalar and one more multiply, not counted, widens into
// the first layer's activations -- so every multiply has a live operand and
// no compiler can evaluate the chain at build time.  Widths double from 1024
// until the rate stops improving, and the peak is reported with the width
// that produced it.
//
// One multiply per prediction measured what surrounds the multiply as much
// as the multiply.  On an M1 Pro's Neural Engine a single 2048-cube read 8.3
// TFLOPS fp16 and sixteen chained 2048-wide layers read 10.5 -- int8_weight
// 8.4 against 11.0, int4_lut 8.4 against 11.4, int8_qdq 9.6 against 11.5
// TOPS -- the figure the ONNX backend's CoreML provider reads for its own
// chain (10.5).  A chain is also how a model runs, with live activations,
// and two readings the single multiply made were its constant activations'
// doing.  Blockwise int4, which they let through, is unsupported on that
// Neural Engine here, as it is in the transformer block.  And the CPU read
// fp16 at 5.0-5.2 TFLOPS with both operands constant, against 4.2 for the
// same multiply with a live input and 4.5-5.0 for the chain over three runs:
// its float rows read up to a tenth lower than before, and the chain is
// still the faster form.
//
// Each width is timed with the weights stored both ways, [in, out] and
// [out, in], until the readings settle which one this unit runs faster
// (CoremlLayoutRace), and the row takes the faster and names it.  On an M1
// Pro every row's race settles at the first width or the second, so the
// race costs about one more model per row; and on the Neural Engine, which
// runs the two at one rate, the climb goes on in the [out, in] layout its
// compiler takes as it is: 2048-wide layers compile in about a second there
// instead of fifteen.
//
// One test, `gemm`: the same chain in every arithmetic type Core ML has --
// fp16 and fp32, bf16 where the OS takes it, and int8_qdq, which counts ops
// and is a row only where the unit's answer proves int8 arithmetic
// (CoreMLPeak::proof, proof.cpp): on an M1 Pro the Neural Engine's does, and
// the GPU's and the CPU's, which take the same graph at 4.7 and 3.8 TOPS, do
// not.  An fp16 row is named for the type its products are added up in
// (`acc`), by the same kind of probe.  The weight-only formats have no row:
// their weights are unpacked into an fp16 multiply, and a compute-bound
// chain read them within a few percent of fp16 (the Neural Engine's
// int8_weight 11.0 and int4_lut 11.4 against 10.5 above).  Where their bytes
// matter is the transformer block's decode.
//
// The compute plan is the guard.  Core ML never refuses a model for lack of
// a Neural Engine kernel; it moves the operation to another compute unit and
// says nothing.  Every session here reads its plan, and a row whose matmuls
// landed anywhere but the device named reports unsupported with the
// operations that moved, rather than a CPU number under an accelerator's
// name.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/ml/ml_gemm.h>
#include <common/reading_id.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using namespace xpupeak::ml_gemm;

namespace
{

struct Variant
{
  CoremlWeight w;
  const char *note;   // the operands; what was multiplied is known once it is proven
};

const Variant kVariants[] = {
    {CoremlWeight::Fp16, "fp16 operands."},
    {CoremlWeight::Fp32, "Full 32-bit precision."},
    {CoremlWeight::Bf16, "bf16 operands."},
    {CoremlWeight::Int8Qdq, "int8 activations and weights."},
};

// A row's word on the layout of its weights (CoremlLayoutRace): the order
// the peak was measured in, and why there was no race when there was none --
// `otherOut` says what kept the other order out of it, where its answer did.
std::string layoutNote(bool transposed, int otherRungs, const std::string &otherOut)
{
  std::string s = ", weights stored " + std::string(coremlLayoutName(transposed));
  if (!otherOut.empty())
    s += "; " + std::string(coremlLayoutName(!transposed)) + " " + otherOut;
  else if (otherRungs == 0)
    s += ", the only order that ran";
  return s;
}

// The chain's constants -- the seed and the weights that widen it, then
// every layer's weights -- held as coremlHeldBytes says, and every layer's
// output.
uint64_t rungBytes(CoremlWeight w, int64_t D)
{
  const int64_t sw = std::min(kSeedWidth, D);
  const int act = coremlActDtype(w);
  const uint64_t constants = coremlElemBytes(act, D * sw) + coremlWeightBytes(w, sw, D) +
                             (uint64_t)kChainLayers * coremlWeightBytes(w, D, D);
  return coremlHeldBytes(constants, (uint64_t)(kChainLayers + 1) * coremlElemBytes(act, D * D));
}

// One layout's climb over layer widths.
struct Lane
{
  int64_t startDim = kMinDim;   // kScoutDim when the scout says kMinDim is too slow
  int rungs = 0;
  double lastRate = 0.0;        // operations per microsecond, which predicts the next width
  ChainBuilds builds;
  std::string offDeviceNote, glueNote;
};

// One data type's row on one compute unit.  Its two weight layouts climb
// together, one race per row (CoremlLayoutRace): every width times each layout
// the race still runs, each with its own caps and its own compile history, and
// the width's rate is the faster one's.
struct GemmRow
{
  CoreMLPeak &peak;
  const coreml_device_info_t &dev;
  const Variant &v;
  const double runCapUs;   // the longest one prediction may hold a GPU (gpuRunCapUs), 0 elsewhere

  const int spec = coremlSpecVersion();
  const char *const label = coremlWeightLabel(v.w);
  const std::string tag = "gemm[" + dev.displayName + "/" + label + "]";   // of its log lines
  const int ioDtype = coremlActDtype(v.w) == CML_BF16 ? CML_FP16 : coremlActDtype(v.w);

  // What keeps a layout out of the race, empty where nothing does, and whether
  // that is a wrong answer; and the type each layout left adds fp16 products
  // up in, which the row is named for.
  std::string outWhy[2];
  bool wrongLayout[2] = {false, false};
  const xpupeak::TotalProof *total[2] = {};

  // The climb.
  CoremlLayoutRace race;
  Lane lanes[2];
  LadderPeak top;
  bool bestTransposed = false;
  LadderFailure failure;
  bool wrong = false;      // a width answered NaN or infinity, which withholds the row

  void run(logger::TestScope &test);

  // A width's session in one layout and what building it cost.
  struct Built
  {
    std::unique_ptr<CoremlSession> s;
    double us = 0.0;       // the cap's, and the next width's plan
    double raceUs = 0.0;   // the race's tie rule weighs it
    bool overran = false;
  };

  // The steps, in the order the row takes them; those of one width in one
  // layout that return a bool say whether the layout stays in the race.
  bool mayRun(std::string &why, ResultStatus &status);
  void timeScout(bool t);
  void climb();
  bool fitsMemory(int64_t D) const;
  bool climbWidth(bool t, int64_t D, double &rate, double &raceUs);
  bool quickEnough(bool t, int64_t D);
  Built buildRung(bool t, int64_t D);
  bool climbsPast(bool t, int64_t D, const Built &b);
  CoremlMeasurement timeRung(bool t, int64_t D, Built &b);
  bool measuredPastCap(bool t, int64_t D, double probeUs) const;
  bool goesOn(int64_t D, const double rate[2], const double raceUs[2]);
  void fileRow(logger::TestScope &test, const std::string &id, logger::EmitOptions &o);

  // A build's word in the history: the data type and the layout.
  std::string arith(bool t) const { return std::string(label) + " " + coremlLayoutName(t); }
};

void GemmRow::run(logger::TestScope &test)
{
  logger::EmitOptions o;
  o.description = v.note;
  o.dims = coremlWeightDims(v.w);
  const std::string id = xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
  if (v.w == CoremlWeight::Int8Qdq)
    o.unit = "ops";

  std::string why;
  ResultStatus status = ResultStatus::Unsupported;
  if (!mayRun(why, status))
  {
    test.skip(id, status, why, o);
    return;
  }
  for (int t = 0; t < 2 && mlLadderScouts(dev.deviceType); t++)
    if (race.runs(t) && !xpupeak::cancelRequested())
      timeScout(t);
  climb();
  fileRow(test, id, o);
}

// Whether the row has a layout worth timing.
//
// A layout leaves the race where its answer is wrong (wrongAnswer,
// numeric_error.cpp) or is not the arithmetic the row is named for
// (unprovenAnswer, proof.cpp), and a format with no layout left has no
// rate worth publishing.  The reason given is that of the layout the
// accuracy row reads, which answers right if either does.
bool GemmRow::mayRun(std::string &why, ResultStatus &status)
{
  if (coremlSpecForWeight(v.w) > spec)
  {
    why = "needs " + coremlOsForSpec(coremlSpecForWeight(v.w)) +
          " (model specification " + std::to_string(coremlSpecForWeight(v.w)) +
          "); this OS accepts " + std::to_string(spec);
    return false;
  }
  for (int t = 0; t < 2; t++)
  {
    outWhy[t] = peak.wrongAnswer(dev, v.w, t);
    wrongLayout[t] = !outWhy[t].empty();
    if (!wrongLayout[t])
      outWhy[t] = peak.unprovenAnswer(dev, v.w, t);
  }
  if (!outWhy[0].empty() && !outWhy[1].empty())
  {
    const int read = peak.answerCheck(dev, v.w).read == 1;
    XPUPEAK_VLOG("%s: %s\n", tag.c_str(), outWhy[read].c_str());
    why = outWhy[read];
    if (wrongLayout[read])
      status = ResultStatus::Error;
    return false;
  }
  for (int t = 0; t < 2; t++)
    if (v.w == CoremlWeight::Fp16 && outWhy[t].empty())
      total[t] = &peak.runningTotal(dev, t);
  for (int t = 0; t < 2; t++)
    if (!outWhy[t].empty())
    {
      XPUPEAK_VLOG("%s: %s %s\n", tag.c_str(), coremlLayoutName(t), outWhy[t].c_str());
      race.drop(t);
    }
  return true;
}

// A layout's first rung is predicted from a kScoutDim chain
// (mlLadderScouts); a scout that cannot be built, is sent to another
// unit or cannot run leaves it unpredicted.
void GemmRow::timeScout(bool t)
{
  Lane &ln = lanes[t];
  std::string err;
  xpupeak::MlBuild build({"gemm", label,
                          std::to_string(kScoutDim) + "-wide x" + std::to_string(kChainLayers) + " " +
                              coremlLayoutName(t) + " scout",
                          xpupeak::mlChainSize(arith(t), (double)kScoutDim, (double)kScoutDim, kChainLayers)},
                         xpupeak::MlBuildPlan::first(xpupeak::kMlMaxChainCreateUs));
  if (build.refused())
    err = build.reason();
  const CoremlProgram prog = coremlMatMulChainModel(spec, kScoutDim, kChainLayers, kSeedWidth, v.w, t);
  std::unique_ptr<CoremlSession> s;
  if (build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; }))
    ln.builds.scoutUs = build.us();
  double us = -1.0;
  if (s && !s->onDevice())
    err = coremlOffDeviceReason(dev, *s);
  else if (s && coremlBindScalar(*s, "s", ioDtype, err) && s->timeRuns(1, err) > 0.0)   // compile + warmup
    us = s->timeRuns(1, err);
  if (us <= 0.0)
  {
    XPUPEAK_VLOG("%s: %lld-wide %s scout failed, first rung unpredicted: %s\n", tag.c_str(), (long long)kScoutDim,
                 coremlLayoutName(t), err.empty() ? "no reason given" : err.c_str());
    return;
  }
  ln.lastRate = chainOps(kScoutDim, kChainLayers) / us;
  ln.startDim = firstDimAfterScout(ln.lastRate, kChainLayers, runCapUs);
  XPUPEAK_VLOG("%s: %lld-wide x%d %s scout %.1f ms%s\n", tag.c_str(), (long long)kScoutDim, kChainLayers,
               coremlLayoutName(t), us / 1.0e3,
               ln.startDim == kScoutDim ? ", too slow for the first size: climbing from the scout's" : "");
}

void GemmRow::climb()
{
  const int64_t firstDim = std::min(lanes[0].startDim, lanes[1].startDim);
  for (int64_t D = firstDim; D <= kMaxDim && !race.done(); D *= 2)
  {
    if (xpupeak::cancelRequested() || !fitsMemory(D))
      break;
    double rate[2] = {0.0, 0.0}, raceUs[2] = {0.0, 0.0};
    for (int t = 0; t < 2 && !wrong; t++)
      if (race.runs(t) && D >= lanes[t].startDim && !climbWidth(t, D, rate[t], raceUs[t]))
        race.drop(t);
    if (wrong)
    {
      top.best = 0.0;
      break;
    }
    if (!goesOn(D, rate, raceUs))
      break;
  }
}

bool GemmRow::fitsMemory(int64_t D) const
{
  const uint64_t bytes = rungBytes(v.w, D), budget = maxRungBytes();
  if (bytes <= budget)
    return true;
  XPUPEAK_VLOG("%s: %lld-wide layers need %llu MB of a %llu MB budget, stopping\n", tag.c_str(), (long long)D,
               (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
  return false;
}

// One width in one layout: its `rate`, and what building it cost the race.
bool GemmRow::climbWidth(bool t, int64_t D, double &rate, double &raceUs)
{
  Lane &ln = lanes[t];
  if (!quickEnough(t, D))
    return false;
  Built b = buildRung(t, D);
  if (!b.s)
    return false;
  if (!b.s->onDevice())
    return climbsPast(t, D, b);
  const CoremlMeasurement m = timeRung(t, D, b);
  if (m.meanUs <= 0.0 || wrong)
    return false;

  ln.rungs++;
  const double ops = chainOps(D, kChainLayers);
  rate = ops * 1.0e6 / m.meanUs;
  raceUs = b.raceUs;
  ln.lastRate = ops / m.meanUs;
  ln.builds.built(b.us);
  XPUPEAK_VLOG("%s: %lld-wide x%d %s -> %.3f (%.1f us, %u iters)\n", tag.c_str(), (long long)D, kChainLayers,
               coremlLayoutName(t), rate, m.meanUs, m.iters);

  if (measuredPastCap(t, D, m.probeUs))
    return false;
  // A size that compiled past the cap anyway is kept, and ends this
  // layout's climb.  The first may exceed it once: its time seeds the
  // next size's plan, which the guard then refuses.
  if (D != ln.startDim && b.overran)
  {
    XPUPEAK_VLOG("%s: %lld-wide layers %s compiled past the cap, stopping\n", tag.c_str(), (long long)D,
                 coremlLayoutName(t));
    return false;
  }
  return true;
}

// Whether one prediction would finish in reasonable time at the rate the width
// before managed.
bool GemmRow::quickEnough(bool t, int64_t D)
{
  const Lane &ln = lanes[t];
  const double us = ln.lastRate > 0.0 ? chainOps(D, kChainLayers) / ln.lastRate : 0.0;
  const RunPast past = runPast(us, kChainLayers, runCapUs);
  if (past == RunPast::Neither)
    return true;
  if (past == RunPast::GpuCap)
    XPUPEAK_VLOG("%s: %lld-wide layers %s would keep the GPU busy ~%.2f s a prediction, past --max-time-ml-gpu "
                 "(%.2f s), stopping\n",
                 tag.c_str(), (long long)D, coremlLayoutName(t), us / 1.0e6, runCapUs / 1.0e6);
  else
    XPUPEAK_VLOG("%s: %lld-wide layers %s would take ~%.1f s per multiply, stopping\n", tag.c_str(), (long long)D,
                 coremlLayoutName(t), us / kChainLayers / 1.0e6);
  // Before any rung the prediction is the scout's, and it is all the
  // row has to say.
  if (ln.rungs == 0)
    failure.fail(noSizeReason(D, "a " + std::to_string(kScoutDim) + "-wide chain",
                              "a " + std::to_string(D) + "-wide one", us, past, "a prediction"),
                 ResultStatus::Error);
  return false;
}

// One width in one layout, within the compile cap (ChainBuilds::plan).
GemmRow::Built GemmRow::buildRung(bool t, int64_t D)
{
  Lane &ln = lanes[t];
  Built b;
  xpupeak::MlBuild build(
      {"gemm", label, std::to_string(D) + "-wide x" + std::to_string(kChainLayers) + " " + coremlLayoutName(t),
       xpupeak::mlChainSize(arith(t), (double)D, (double)D, kChainLayers)},
      ln.builds.plan(D, /*confirming=*/top.plateau.flat > 0));
  if (build.refused())
  {
    // Before any rung, the scout's prediction is all the row has to say.
    if (ln.rungs == 0)
      failure.fail(build.reason(), build.status());
    return b;
  }
  std::string err;
  const CoremlProgram prog = coremlMatMulChainModel(spec, D, kChainLayers, kSeedWidth, v.w, t);
  build.run([&] { return (b.s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!b.s)
  {
    // Larger sizes need strictly more of everything.
    XPUPEAK_VLOG("%s: %lld-wide %s create failed: %s\n", tag.c_str(), (long long)D, coremlLayoutName(t),
                 err.c_str());
    failure.fail(err);
    return b;
  }
  b.us = build.us();
  b.raceUs = coremlCreateUs(*b.s);
  b.overran = build.overran();
  XPUPEAK_VLOG("%s: %lld-wide x%d %s compile %.2f s, load %.2f, plan %.2f\n", tag.c_str(), (long long)D,
               kChainLayers, coremlLayoutName(t), b.s->compileUs / 1.0e6, b.s->loadUs / 1.0e6,
               b.s->planUs / 1.0e6);
  return b;
}

// Whether the climb goes on to the next width past one that Core ML would run
// on another unit.
bool GemmRow::climbsPast(bool t, int64_t D, const Built &b)
{
  Lane &ln = lanes[t];
  const std::string why = coremlOffDeviceReason(dev, *b.s);
  XPUPEAK_VLOG("%s: %lld-wide %s %s\n", tag.c_str(), (long long)D, coremlLayoutName(t), why.c_str());
  if (ln.rungs > 0)
  {
    ln.offDeviceNote = "; the " + std::string(coremlKindName(dev.kind)) + " declined wider layers";
    return false;
  }
  failure.fail(why);
  ln.builds.built(b.us);
  // Too small for the planner is not too big for the unit; the
  // ladder climbs on.  A shape the unit cannot run at all will not
  // become runnable by growing.
  return b.s->offDeviceCapable();
}

// Time a built width, and let it go.
CoremlMeasurement GemmRow::timeRung(bool t, int64_t D, Built &b)
{
  Lane &ln = lanes[t];
  CoremlMeasurement m;
  std::string err;
  if (!coremlBindScalar(*b.s, "s", ioDtype, err))
  {
    failure.fail(err, ResultStatus::Error);
    return m;
  }
  m = coremlMeasure(*b.s, peak.warmupCount, kLadderSizeBudgetUs, peak.forceIters, peak.specifiedIters);
  std::string bad;
  if (m.meanUs > 0.0)
  {
    ln.glueNote = coremlGlueNote(*b.s);
    bad = coremlNonFiniteReason(*b.s, "out", ioDtype,
                                "at " + std::to_string(D) + "-wide layers, weights stored " + coremlLayoutName(t));
  }
  b.s.reset();   // the temp files go before the next model is written
  if (m.meanUs <= 0.0)
  {
    // Logged whatever the row says: above a measured width it
    // publishes the widths below, and this failure would leave no trace.
    XPUPEAK_VLOG("%s: %lld-wide %s run failed: %s\n", tag.c_str(), (long long)D, coremlLayoutName(t),
                 m.error.c_str());
    failure.fail(m.error, m.status);
  }
  // A wrong answer withholds the whole row, not just the rungs from
  // here up: a rung that came back finite, or the other layout, is no
  // alibi for the unit.
  else if (!bad.empty())
  {
    XPUPEAK_VLOG("%s: %s\n", tag.c_str(), bad.c_str());
    failure.firstErr = bad;
    failure.errStatus = ResultStatus::Error;
    wrong = true;
  }
  return m;
}

// Measured, not predicted: an extrapolation cannot see a cliff, and
// the next size is eight times the work.
bool GemmRow::measuredPastCap(bool t, int64_t D, double probeUs) const
{
  if (probeUs / kChainLayers > kLadderMaxPassUs)
  {
    XPUPEAK_VLOG("%s: %lld-wide layers %s measured %.1f s per multiply, stopping\n", tag.c_str(), (long long)D,
                 coremlLayoutName(t), probeUs / kChainLayers / 1.0e6);
    return true;
  }
  // The same for a GPU's prediction (gpuRunCapUs): this one held the
  // device longer than --max-time-ml-gpu and survived it, and the next
  // would hold it eight times as long.
  if (runCapUs > 0.0 && probeUs > runCapUs)
  {
    XPUPEAK_VLOG("%s: %lld-wide layers %s measured %.2f s a prediction, past --max-time-ml-gpu (%.2f s), "
                 "stopping\n",
                 tag.c_str(), (long long)D, coremlLayoutName(t), probeUs / 1.0e6, runCapUs / 1.0e6);
    return true;
  }
  return false;
}

// Settles the layouts where both ran, takes the faster one's rate, and climbs
// to the plateau (kLadderGain, one grace size).
bool GemmRow::goesOn(int64_t D, const double rate[2], const double raceUs[2])
{
  if (rate[0] > 0.0 && rate[1] > 0.0)
  {
    race.settle(rate, raceUs);
    if (!race.runs(0) || !race.runs(1))
      XPUPEAK_VLOG("%s: layouts settled at %lld-wide layers: %s goes on\n", tag.c_str(), (long long)D,
                   coremlLayoutName(race.runs(1)));
  }
  const bool t = rate[1] > rate[0];
  if (rate[t] <= 0.0)
    return true;   // neither layout measured this width: the planner's size decision

  if (rate[t] > top.best)
    bestTransposed = t;
  const double runUs = chainOps(D, kChainLayers) * 1.0e6 / rate[t], nextUs = 8.0 * runUs;
  // The width was built once for each layout still in the race.
  const LadderStep step = top.take(D, rate[t], kLadderGain, runUs, nextUs, raceUs[0] + raceUs[1]);
  if (step == LadderStep::Fell)
    XPUPEAK_VLOG("%s: %lld-wide layers fell to %.0f%% of the best, and the next size would take ~%.0f s a "
                 "prediction, stopping\n",
                 tag.c_str(), (long long)D, 100.0 * rate[t] / top.best, nextUs / 1.0e6);
  else if (step == LadderStep::Flat)
    XPUPEAK_VLOG("%s: no further gain past %lld-wide layers\n", tag.c_str(), (long long)top.bestSize);
  return step == LadderStep::GoesOn;
}

void GemmRow::fileRow(logger::TestScope &test, const std::string &id, logger::EmitOptions &o)
{
  if (top.best <= 0.0)
  {
    test.skip(id, failure.errStatus, failure.firstErr.empty() ? "no size could be measured" : failure.firstErr, o);
    return;
  }
  const Lane &ln = lanes[bestTransposed];
  const int other = !bestTransposed;
  std::string note = v.note;
  if (v.w == CoremlWeight::Int8Qdq)
    note = "int8 activations and weights; the answer is exact int8 arithmetic.";
  else if (const xpupeak::TotalProof *sum = total[bestTransposed])
  {
    note = xpupeak::totalClause(*sum, "fp16") + ".";
    o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(*sum, xpupeak::DType::Fp16)});
  }
  o.description = note + "  Fastest at " + std::to_string(top.bestSize) + "-wide layers" +
                  layoutNote(bestTransposed, lanes[other].rungs,
                             outWhy[other].empty() ? "" : wrongLayout[other] ? "answered wrong"
                                                                             : "was not proven int8") +
                  ln.offDeviceNote + ln.glueNote + ".";
  o.dims.set({xpupeak::Dim::ProblemSize, top.bestSize});
  xpupeak::markFp32Reduced(o.dims, o.description, v.note, peak.answerCheck(dev, v.w).layout[bestTransposed ? 1 : 0],
                           "this compute unit's");
  test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
            (float)top.best, o);
}

} // namespace

int CoreMLPeak::runGemm(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  logger::TestSpec testSpec{"flops",
      "Matrix-multiply rate on this compute unit, one data type per row: "
      "sixteen chained square matmuls in one prediction, swept over layer width "
      "and reported at its best in the faster of the two weight layouts.  A row "
      "Core ML would move to another unit, or whose answer is not the arithmetic "
      "it is named for, reports unsupported.",
      TestShape::Heterogeneous, "data type"};
  auto test = currentDeviceScope->beginTest(testSpec);
  for (const Variant &v : kVariants)
  {
    if (xpupeak::cancelRequested())
      break;
    GemmRow{*this, dev, v, gpuRunCapUs(dev.deviceType, cfg)}.run(test);
  }
  test.end();
  return 0;
}

#endif // ENABLE_COREML
