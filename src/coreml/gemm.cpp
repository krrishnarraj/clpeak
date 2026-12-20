#ifdef ENABLE_COREML

// coreml-gemm: matrix-multiply peak through Core ML, on whichever of the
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

#include <common/reading_id.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace
{

constexpr int64_t kMinDim = 1024;
constexpr int64_t kMaxDim = 32768;

// Layers per chain, and the width of the seed the runtime scalar scales: the
// ONNX backend's (src/onnx/gemm.cpp, gemm_setup.h), so the rows divide.
constexpr int kChainLayers = 16;
constexpr int64_t kSeedWidth = 64;

// A size counts as an improvement only if it beats the best so far by this
// much; two failures in a row end the search, not counting a cheap one
// (LadderPlateau), and so does one that fell where the next size would cost
// seconds (ladderDropEnds; both include/common/ml_ladder.h).
constexpr double kImproveFactor = 1.03;
constexpr int kMaxStrikes = 2;

// One multiply, predicted from the previous rung's rate, must not take
// longer than this; a rung that measures slower ends the ladder outright.
// One multiply, not one prediction: bounding the sixteen together stops a
// slow unit at a quarter of the width it would reach alone, as the ONNX
// ladder found on a CPU provider.
constexpr double kMaxIterUs = 2.0e6;

// On a GPU one prediction is bounded too, at --max-time-ml-gpu (gpuRunCapUs).
// Each layout's first rung, which has no rate to be predicted from, is
// predicted from a chain this wide timed once beforehand (mlLadderScouts) --
// the ONNX ladder's rule, for its reason (src/onnx/gemm.cpp).  The scout is
// no rung: the row neither publishes it nor counts it toward the plateau.  A
// layout it says is too slow for kMinDim climbs from kScoutDim instead.
constexpr int64_t kScoutDim = 512;

// Per-size budget for the timed phase.
constexpr unsigned int kSizeBudgetUs = 2000000;

// Everything a rung holds at once (rungBytes), capped at a quarter of
// physical memory -- a fixed ceiling would be a crash on a phone and a
// needless limit on a Mac Studio -- and at 8 GB, which still admits an
// 8192-wide fp16 chain, for a GPU that runs one inside --max-time-ml-gpu.
uint64_t maxRungBytes() { return xpupeak::memoryBudget(8ull << 30); }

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

} // namespace

int CoreMLPeak::runGemm(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  // The longest one prediction may be predicted to take: on a GPU,
  // --max-time-ml-gpu (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(dev.deviceType, cfg);
  const int spec = coremlSpecVersion();

  logger::TestSpec testSpec{"flops",
      "Matrix-multiply rate on this compute unit, one data type per row: "
      "sixteen chained square matmuls in one prediction, swept over layer width "
      "and reported at its best in the faster of the two weight layouts.  A row "
      "Core ML would move to another unit, or whose answer is not the arithmetic "
      "it is named for, reports unsupported.",
      TestShape::Heterogeneous, "data type"};
  // Revision 2 (3.0.1): the sixteen-layer chain from a live seed, where
  // 3.0.0 timed one multiply per prediction (the header says what moved).
  // Revision 3 (4.0.0): fp16 keeps subnormals (include/common/float_formats.h),
  // so fp8_weight's block scales at 4096-wide layers and wider, which fall
  // under 2^-14, are stored; they were flushed to zero, and every layer after
  // the first multiplied zero (or NaN) weights.
  // Revision 4 (4.0.0): a size that was cheap to run and build no longer ends
  // the climb (LadderPlateau, include/common/ml_ladder.h), so a row whose
  // peak lies past two flat sizes now reaches it.
  testSpec.revision = 4;
  auto test = currentDeviceScope->beginTest(testSpec);

  for (const Variant &v : kVariants)
  {
    if (xpupeak::cancelRequested())
      break;
    const char *label = coremlWeightLabel(v.w);
    const bool isInt = (v.w == CoremlWeight::Int8Qdq);
    const int act = coremlActDtype(v.w);
    const int ioDtype = (act == CML_BF16) ? CML_FP16 : act;

    logger::EmitOptions o;
    o.description = v.note;
    o.dims = coremlWeightDims(v.w);
    const std::string id = xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
    if (isInt)
      o.unit = "ops";

    if (coremlSpecForWeight(v.w) > spec)
    {
      test.skip(id, ResultStatus::Unsupported,
                "needs " + coremlOsForSpec(coremlSpecForWeight(v.w)) +
                    " (model specification " + std::to_string(coremlSpecForWeight(v.w)) +
                    "); this OS accepts " + std::to_string(spec),
                o);
      continue;
    }

    // A layout leaves the race where its answer is wrong (wrongAnswer,
    // numeric_error.cpp) or is not the int8 arithmetic the row is named for
    // (unprovenAnswer, proof.cpp), and a format with no layout left has no
    // rate worth publishing.  The reason given is that of the layout the
    // accuracy row reads, which answers right if either does.
    std::string outWhy[2];
    bool wrongLayout[2];
    for (int t = 0; t < 2; t++)
    {
      outWhy[t] = wrongAnswer(dev, v.w, t);
      wrongLayout[t] = !outWhy[t].empty();
      if (!wrongLayout[t])
        outWhy[t] = unprovenAnswer(dev, v.w, t);
    }
    if (!outWhy[0].empty() && !outWhy[1].empty())
    {
      const int read = answerCheck(dev, v.w).read == 1;
      XPUPEAK_VLOG("gemm[%s/%s]: %s\n", dev.displayName.c_str(), label, outWhy[read].c_str());
      test.skip(id, wrongLayout[read] ? ResultStatus::Error : ResultStatus::Unsupported, outWhy[read], o);
      continue;
    }
    // The type each layout left adds fp16 products up in, which the row is
    // named for.
    const xpupeak::TotalProof *total[2] = {};
    for (int t = 0; t < 2; t++)
      if (v.w == CoremlWeight::Fp16 && outWhy[t].empty())
        total[t] = &runningTotal(dev, t);

    double best = 0.0;
    int64_t bestDim = 0;
    bool bestTransposed = false;
    std::string firstErr;
    ResultStatus errStatus = ResultStatus::Unsupported;
    LadderPlateau plateau;
    bool wrong = false;

    // The two weight layouts climb together, one race per row
    // (CoremlLayoutRace): every width times each layout the race still
    // runs, each with its own caps and its own compile history, and the
    // width's rate is the faster one's.
    CoremlLayoutRace race;
    for (int t = 0; t < 2; t++)
      if (!outWhy[t].empty())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %s %s\n", dev.displayName.c_str(), label, coremlLayoutName(t),
                     outWhy[t].c_str());
        race.drop(t);
      }
    struct Lane
    {
      int64_t startDim = kMinDim;   // kScoutDim when the scout says kMinDim is too slow
      int rungs = 0;
      double lastRate = 0.0, prevCreateUs = 0.0, prevPrevCreateUs = 0.0;
      double scoutCreateUs = 0.0;   // predicts the first rung's build
      std::string offDeviceNote, glueNote;
    } lanes[2];

    // Each layout's first rung is predicted from a kScoutDim chain
    // (mlLadderScouts); a scout that cannot be built, is sent to another
    // unit or cannot run leaves it unpredicted.
    for (int t = 0; t < 2 && mlLadderScouts(dev.deviceType); t++)
    {
      if (!race.runs(t) || xpupeak::cancelRequested())
        continue;
      std::string err;
      xpupeak::MlBuild build({"gemm", label,
                              std::to_string(kScoutDim) + "-wide x" + std::to_string(kChainLayers) + " " +
                                  coremlLayoutName(t) + " scout",
                              xpupeak::mlChainSize(std::string(label) + " " + coremlLayoutName(t), (double)kScoutDim,
                                                   (double)kScoutDim, kChainLayers)},
                             xpupeak::MlBuildPlan::first(xpupeak::kMlMaxChainCreateUs));
      if (build.refused())
        err = build.reason();
      const CoremlProgram prog = coremlMatMulChainModel(spec, kScoutDim, kChainLayers, kSeedWidth, v.w, t);
      std::unique_ptr<CoremlSession> s;
      if (build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; }))
        lanes[t].scoutCreateUs = build.us();
      double us = -1.0;
      if (s && !s->onDevice())
        err = coremlOffDeviceReason(dev, *s);
      else if (s && coremlBindScalar(*s, "s", ioDtype, err) && s->timeRuns(1, err) > 0.0)   // compile + warmup
        us = s->timeRuns(1, err);
      s.reset();
      if (us > 0.0)
      {
        lanes[t].lastRate = 2.0 * (double)kScoutDim * (double)kScoutDim * (double)kScoutDim * kChainLayers / us;
        const double firstUs = 2.0 * (double)kMinDim * (double)kMinDim * (double)kMinDim * kChainLayers /
                               lanes[t].lastRate;
        if ((runCapUs > 0.0 && firstUs > runCapUs) || firstUs / kChainLayers > kMaxIterUs)
          lanes[t].startDim = kScoutDim;
        XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide x%d %s scout %.1f ms%s\n", dev.displayName.c_str(), label,
                     (long long)kScoutDim, kChainLayers, coremlLayoutName(t), us / 1.0e3,
                     lanes[t].startDim == kScoutDim ? ", too slow for the first size: climbing from the scout's"
                                                    : "");
      }
      else
        XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide %s scout failed, first rung unpredicted: %s\n",
                     dev.displayName.c_str(), label, (long long)kScoutDim, coremlLayoutName(t),
                     err.empty() ? "no reason given" : err.c_str());
    }

    const int64_t firstDim = std::min(lanes[0].startDim, lanes[1].startDim);
    for (int64_t D = firstDim; D <= kMaxDim && !race.done(); D *= 2)
    {
      if (xpupeak::cancelRequested())
        break;

      const uint64_t bytes = rungBytes(v.w, D), budget = maxRungBytes();
      if (bytes > budget)
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers need %llu MB of a %llu MB budget, stopping\n",
                     dev.displayName.c_str(), label, (long long)D, (unsigned long long)(bytes >> 20),
                     (unsigned long long)(budget >> 20));
        break;
      }
      const double layerOps = 2.0 * (double)D * (double)D * (double)D;
      double rate[2] = {0.0, 0.0}, createUs[2] = {0.0, 0.0};

      for (int t = 0; t < 2 && !wrong; t++)
      {
        if (!race.runs(t) || D < lanes[t].startDim)
          continue;
        Lane &ln = lanes[t];
        const char *layout = coremlLayoutName(t);
        const double runUs = ln.lastRate > 0.0 ? layerOps * kChainLayers / ln.lastRate : 0.0;
        const bool runTooLong = runCapUs > 0.0 && runUs > runCapUs;
        if (runTooLong || runUs / kChainLayers > kMaxIterUs)
        {
          if (runTooLong)
            XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers %s would keep the GPU busy ~%.2f s a "
                         "prediction, past --max-time-ml-gpu (%.2f s), stopping\n",
                         dev.displayName.c_str(), label, (long long)D, layout, runUs / 1.0e6,
                         runCapUs / 1.0e6);
          else
            XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers %s would take ~%.1f s per multiply, "
                         "stopping\n",
                         dev.displayName.c_str(), label, (long long)D, layout,
                         runUs / kChainLayers / 1.0e6);
          // Before any rung the prediction is the scout's, and it is all the
          // row has to say.
          if (ln.rungs == 0 && firstErr.empty())
          {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.1f", runUs / 1.0e6);
            firstErr = (D == kScoutDim ? "a " + std::to_string(kScoutDim) + "-wide chain took about " + buf +
                                             " s a prediction, "
                                       : "at the rate a " + std::to_string(kScoutDim) + "-wide chain ran, a " +
                                             std::to_string(D) + "-wide one would take about " + buf +
                                             " s a prediction, ") +
                       (runTooLong ? "longer than --max-time-ml-gpu lets one run hold a GPU -- a driver "
                                     "may reset a GPU held longer -- "
                                   : "longer than one multiply may take, ") +
                       "so no size was measured";
            errStatus = ResultStatus::Error;
          }
          race.drop(t);
          continue;
        }
        // The compile cap, checked before paying for the build
        // (xpupeak::MlBuild): each size predicted from the layout's last two
        // builds (mlPredictCreateUs), the first from its scout's, one
        // doubling narrower or the same width, and with neither a first
        // build.
        xpupeak::MlBuild build(
            {"gemm", label, std::to_string(D) + "-wide x" + std::to_string(kChainLayers) + " " + layout,
             xpupeak::mlChainSize(std::string(label) + " " + layout, (double)D, (double)D, kChainLayers)},
            ln.prevCreateUs > 0.0
                ? xpupeak::MlBuildPlan::doubling(ln.prevCreateUs, ln.prevPrevCreateUs, plateau.flat > 0,
                                                 xpupeak::kMlMaxChainCreateUs)
                : xpupeak::MlBuildPlan::predicted(
                      D == kScoutDim ? ln.scoutCreateUs : xpupeak::mlPredictCreateUs(ln.scoutCreateUs, 0.0, false),
                      xpupeak::kMlMaxChainCreateUs));
        if (build.refused())
        {
          // Before any rung, the scout's prediction is all the row has to say.
          if (ln.rungs == 0 && firstErr.empty())
            firstErr = build.reason();
          race.drop(t);
          continue;
        }

        std::string err;
        const CoremlProgram prog = coremlMatMulChainModel(spec, D, kChainLayers, kSeedWidth, v.w, t);
        std::unique_ptr<CoremlSession> s;
        build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
        if (!s)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide %s create failed: %s\n",
                       dev.displayName.c_str(), label, (long long)D, layout, err.c_str());
          if (firstErr.empty())
            firstErr = err;
          // Larger sizes need strictly more of everything.
          race.drop(t);
          continue;
        }
        const double cu = coremlCreateUs(*s);   // the race's tie rule weighs it
        const double bu = build.us();           // the cap's, and the next size's plan
        XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide x%d %s compile %.2f s, load %.2f, plan %.2f\n",
                     dev.displayName.c_str(), label, (long long)D, kChainLayers, layout,
                     s->compileUs / 1.0e6, s->loadUs / 1.0e6, s->planUs / 1.0e6);

        if (!s->onDevice())
        {
          const std::string why = coremlOffDeviceReason(dev, *s);
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide %s %s\n", dev.displayName.c_str(), label,
                       (long long)D, layout, why.c_str());
          if (ln.rungs == 0)
          {
            if (firstErr.empty())
              firstErr = why;
            // Too small for the planner is not too big for the unit; the
            // ladder climbs on.  A shape the unit cannot run at all will not
            // become runnable by growing.
            if (s->offDeviceCapable())
            {
              s.reset();
              ln.prevPrevCreateUs = ln.prevCreateUs;
              ln.prevCreateUs = bu;
              continue;
            }
          }
          else
            ln.offDeviceNote = "; the " + std::string(coremlKindName(dev.kind)) + " declined wider layers";
          race.drop(t);
          continue;
        }

        if (!coremlBindScalar(*s, "s", ioDtype, err))
        {
          if (firstErr.empty())
          {
            firstErr = err;
            errStatus = ResultStatus::Error;
          }
          race.drop(t);
          continue;
        }

        auto m = coremlMeasure(*s, warmupCount, kSizeBudgetUs, forceIters, specifiedIters);
        std::string bad;
        if (m.meanUs > 0.0)
        {
          ln.glueNote = coremlGlueNote(*s);
          bad = coremlNonFiniteReason(*s, "out", ioDtype,
                                      "at " + std::to_string(D) + "-wide layers, weights stored " + layout);
        }
        s.reset();   // the temp files go before the next model is written
        if (m.meanUs <= 0.0)
        {
          // Logged whatever the row says: above a measured width it
          // publishes the widths below, and this failure would leave no trace.
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide %s run failed: %s\n", dev.displayName.c_str(), label,
                       (long long)D, layout, m.error.c_str());
          if (firstErr.empty())
          {
            firstErr = m.error;
            errStatus = m.status;
          }
          race.drop(t);
          continue;
        }
        // A wrong answer withholds the whole row, not just the rungs from
        // here up: a rung that came back finite, or the other layout, is no
        // alibi for the unit.
        if (!bad.empty())
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s\n", dev.displayName.c_str(), label, bad.c_str());
          firstErr = bad;
          errStatus = ResultStatus::Error;
          wrong = true;
          break;
        }

        ln.rungs++;
        rate[t] = layerOps * kChainLayers * 1.0e6 / m.meanUs;
        createUs[t] = cu;
        ln.lastRate = layerOps * kChainLayers / m.meanUs;
        XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide x%d %s -> %.3f (%.1f us, %u iters)\n",
                     dev.displayName.c_str(), label, (long long)D, kChainLayers, layout, rate[t],
                     m.meanUs, m.iters);

        // Measured, not predicted: an extrapolation cannot see a cliff, and
        // the next size is eight times the work.
        if (m.probeUs / kChainLayers > kMaxIterUs)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers %s measured %.1f s per multiply, "
                       "stopping\n",
                       dev.displayName.c_str(), label, (long long)D, layout,
                       m.probeUs / kChainLayers / 1.0e6);
          race.drop(t);
        }
        // The same for a GPU's prediction (gpuRunCapUs): this one held the
        // device longer than --max-time-ml-gpu and survived it, and the next
        // would hold it eight times as long.
        else if (runCapUs > 0.0 && m.probeUs > runCapUs)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers %s measured %.2f s a prediction, past "
                       "--max-time-ml-gpu (%.2f s), stopping\n",
                       dev.displayName.c_str(), label, (long long)D, layout, m.probeUs / 1.0e6,
                       runCapUs / 1.0e6);
          race.drop(t);
        }
        // A size that compiled past the cap anyway is kept, and ends this
        // layout's climb.  The first may exceed it once: its time seeds the
        // next size's plan, which the guard then refuses.
        else if (D != ln.startDim && build.overran())
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers %s compiled past the cap, stopping\n",
                       dev.displayName.c_str(), label, (long long)D, layout);
          race.drop(t);
        }
        ln.prevPrevCreateUs = ln.prevCreateUs;
        ln.prevCreateUs = bu;
      }
      if (wrong)
      {
        best = 0.0;
        break;
      }

      if (rate[0] > 0.0 && rate[1] > 0.0)
      {
        race.settle(rate, createUs);
        if (!race.runs(0) || !race.runs(1))
          XPUPEAK_VLOG("gemm[%s/%s]: layouts settled at %lld-wide layers: %s goes on\n",
                       dev.displayName.c_str(), label, (long long)D,
                       race.runs(1) ? coremlLayoutName(true) : coremlLayoutName(false));
      }
      const bool t = rate[1] > rate[0];
      if (rate[t] <= 0.0)
        continue;   // neither layout measured this width: the planner's size decision

      if (rate[t] > best * kImproveFactor)
      {
        plateau.gained();
        best = rate[t];
        bestDim = D;
        bestTransposed = t;
      }
      else
      {
        if (rate[t] > best)
        {
          best = rate[t];
          bestDim = D;
          bestTransposed = t;
        }
        const double runUs = layerOps * kChainLayers * 1.0e6 / rate[t], nextUs = 8.0 * runUs;
        if (ladderDropEnds(rate[t], best, nextUs))
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld-wide layers fell to %.0f%% of the best, and the next size "
                       "would take ~%.0f s a prediction, stopping\n",
                       dev.displayName.c_str(), label, (long long)D, 100.0 * rate[t] / best, nextUs / 1.0e6);
          break;
        }
        // The width was built once for each layout still in the race.
        if (plateau.ends(runUs, createUs[0] + createUs[1], kMaxStrikes))
        {
          XPUPEAK_VLOG("gemm[%s/%s]: no further gain past %lld-wide layers\n",
                       dev.displayName.c_str(), label, (long long)bestDim);
          break;
        }
      }
    }

    if (best > 0.0)
    {
      const Lane &ln = lanes[bestTransposed];
      const int other = !bestTransposed;
      std::string note = v.note;
      if (isInt)
        note = "int8 activations and weights; the answer is exact int8 arithmetic.";
      else if (const xpupeak::TotalProof *sum = total[bestTransposed])
      {
        note = xpupeak::totalClause(*sum, "fp16") + ".";
        o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(*sum, xpupeak::DType::Fp16)});
      }
      o.description = note + "  Fastest at " + std::to_string(bestDim) + "-wide layers" +
                      layoutNote(bestTransposed, lanes[other].rungs,
                                 outWhy[other].empty() ? "" : wrongLayout[other] ? "answered wrong"
                                                                                 : "was not proven int8") +
                      ln.offDeviceNote + ln.glueNote + ".";
      o.dims.set({xpupeak::Dim::ProblemSize, bestDim});
      xpupeak::markFp32Reduced(o.dims, o.description, v.note, answerCheck(dev, v.w).layout[bestTransposed ? 1 : 0],
                               "this compute unit's");
      test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
                (float)best, o);
    }
    else
      test.skip(id, errStatus, firstErr.empty() ? "no size could be measured" : firstErr, o);
  }

  test.end();
  return 0;
}

#endif // ENABLE_COREML
