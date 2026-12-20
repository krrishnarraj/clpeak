#ifdef ENABLE_COREML

// coreml-conv: 2-D convolution peak through Core ML.
//
// Accelerators were built for convolution before they were asked to do
// anything else, and the gap between this and coreml-gemm is an
// architectural number in its own right.  One row per data type, fp16 and
// fp32, at a fixed 256 channels: a 3x3 at stride 2 raced against a 1x1
// (arithmetically a matmul per pixel) at every feature-map size, each
// swept until its rate stops improving, the faster reported and named in
// `form`.  Neither wins everywhere: the Neural Engine reads 4.66 TFLOPS as a
// 1x1 against 4.24 as the 3x3, the CPU 1.32 against 2.00.  The recipe is the
// ONNX backend's (src/onnx/conv.cpp, whose kShapes says why the 3x3's stride
// is 2: at 1, Core ML's GPU ran it with fewer multiplies than counted and
// read 6.0 TFLOPS on an M1 Pro whose GPU peaks at 5.3), so the two divide
// row for row.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/form_race.h>
#include <common/reading_id.h>

#include <algorithm>
#include <string>
#include <vector>

namespace
{

constexpr int64_t kChannels = 256;
constexpr int64_t kMinSpatial = 32;
constexpr int64_t kMaxSpatial = 4096;
// The gemm ladder's climb (gemm.cpp): a size gains by kImproveFactor, two
// that do not end the climb, not counting a cheap one (LadderPlateau), and
// so does one that fell where the next size would cost seconds
// (ladderDropEnds).
constexpr double kImproveFactor = 1.03;
constexpr int kMaxStrikes = 2;
constexpr double kMaxIterUs = 2.0e6;
constexpr unsigned int kSizeBudgetUs = 2000000;

// The shapes race only on feature maps large enough to be work, not
// dispatch, as in src/onnx/conv.cpp: a size may drop a shape once each took
// this many times as long a prediction there as at its first size.  On the
// Neural Engine a small prediction is the cost of asking, some 0.6 ms,
// which the 3x3 -- 2.25 times the arithmetic of a 1x1 on the same map --
// would turn into 2.25 times the rate.
constexpr double kRaceWorkFactor = 8.0;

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

// A spelling of the row's work: the shape, its `form` word, and what the
// row's description calls it.  The first listed is FormRace's first form.
struct Shape
{
  int64_t kernel;
  int64_t stride;
  const char *form;
  const char *note;
};

// A row's description is its type's note -- for fp16 with the type the
// shape that won adds its products up in -- then a sentence on which shape
// won and where it peaked.
const DType kDTypes[] = {
    {CML_FP16, xpupeak::DType::Fp16, "fp16 operands."},
    {CML_FP32, xpupeak::DType::Fp32, "Full 32-bit precision."},
};

const Shape kShapes[2] = {
    {3, 2, "conv3x3s2", "the stride-2 3x3"},
    {1, 1, "conv1x1", "the 1x1"},
};

double convFlops(const Shape &v, int64_t spatial)
{
  const double out = (double)(spatial / v.stride);   // the output's side
  return 2.0 * (double)kChannels * out * out * (double)kChannels * (double)(v.kernel * v.kernel);
}

// One shape's climb over feature-map sizes.
struct ConvLane
{
  double best = 0.0;
  int64_t bestSp = 0;
  double firstUs = 0.0;   // the mean prediction at its first size: what asking costs
  std::string firstErr;
  ResultStatus errStatus = ResultStatus::Unsupported;
  double lastRate = 0.0, prevCreateUs = 0.0, prevPrevCreateUs = 0.0;
  int rungs = 0;
  LadderPlateau plateau;
  std::string offDeviceNote, glueNote;

  void fail(const std::string &why, ResultStatus status = ResultStatus::Unsupported)
  {
    if (firstErr.empty())
    {
      firstErr = why;
      errStatus = status;
    }
  }
};

} // namespace

int CoreMLPeak::runConv(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  // The longest one prediction may be predicted to take: on a GPU,
  // --max-time-ml-gpu (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(dev.deviceType, cfg);
  const int spec = coremlSpecVersion();

  logger::TestSpec testSpec{"flops",
      "2-D convolution rate on this compute unit at 256 channels: a stride-2 3x3 "
      "raced against a 1x1 over feature-map size, the faster reported at its "
      "best.  Set against the matmul rows, it shows how well this compute unit "
      "handles convolution.",
      TestShape::Heterogeneous, "data type"};
  // Revision 2 (3.0.1): the dense 3x3 at stride 2, where 3.0.0 ran it at
  // stride 1 -- the GPU then read 6.0 TFLOPS against a 5.3 peak (above).
  // The race of the two (4.0.0) needs no revision: a row without `layer` is
  // a key of its own.
  // Revision 3 (4.0.0): a size that was cheap to run and build no longer ends
  // the climb (LadderPlateau, include/common/ml_ladder.h), so a row whose
  // peak lies past two flat sizes now reaches it.
  testSpec.revision = 3;
  auto test = currentDeviceScope->beginTest(testSpec);

  for (const DType &dt : kDTypes)
  {
    if (xpupeak::cancelRequested())
      break;
    logger::EmitOptions o;
    o.description = dt.note;
    o.dims = {{xpupeak::Dim::Dtype, dt.type}};
    const std::string row = xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});

    // A unit whose answer for this precision, written as a 1x1 convolution,
    // is wrong has no convolution rate worth publishing (wrongAnswer,
    // numeric_error.cpp): the 1x1 shape's operator, and the nearest there is
    // to the 3x3's, whose own kernel goes unchecked.
    const CoremlWeight format = dt.dtype == CML_FP32 ? CoremlWeight::Fp32 : CoremlWeight::Fp16;
    const std::string wrongConv = wrongAnswer(dev, format, false, /*conv1x1=*/true);
    if (!wrongConv.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", dev.displayName.c_str(), row.c_str(), wrongConv.c_str());
      test.skip(row, ResultStatus::Error, wrongConv, o);
      continue;
    }
    // Nor has fp16 on a CPU with no arithmetic in it (unprovenAnswer,
    // proof.cpp), whichever shape would win.
    if (const std::string lacks = unprovenAnswer(dev, format, false, /*conv1x1=*/true); !lacks.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", dev.displayName.c_str(), row.c_str(), lacks.c_str());
      test.skip(row, ResultStatus::Unsupported, lacks, o);
      continue;
    }
    // The type each shape adds fp16 products up in, which the row is named
    // for (proof.cpp): asked of the shape itself, the 3x3 included.
    const xpupeak::TotalProof *total[2] = {};
    if (dt.type == xpupeak::DType::Fp16)
      for (int f = 0; f < 2; f++)
        total[f] = &convRunningTotal(dev, kShapes[f].kernel, kShapes[f].stride);

    const uint64_t elemBytes = coremlElemBytes(dt.dtype, 1);
    // The two shapes climb side by side, one size at a time, and a size at
    // which both did work drops a clear loser.  Only a clear loser: the two
    // are different programs, whose margin moves with the map, so a tie at
    // one size says nothing about the next (FormRace::dropTrailing).
    xpupeak::FormRace race;
    ConvLane lanes[2];
    std::string rowWrong;   // a non-finite read-back, which withholds the row

    for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done() && rowWrong.empty(); sp *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      double rate[2] = {0.0, 0.0};
      bool workBound[2] = {false, false};

      for (int f = 0; f < 2; f++)
      {
        const bool second = f == 1;
        if (!race.runs(second) || xpupeak::cancelRequested())
          continue;
        const Shape &v = kShapes[f];
        ConvLane &ln = lanes[f];
        const std::string tagText = dev.displayName + "/" + row + " " + v.form;
        const char *tag = tagText.c_str();

        // The feature map and the filter are constants (coremlHeldBytes);
        // the scaled copy of the map and the result, a quarter of it at
        // stride 2, are activations.
        const uint64_t map = (uint64_t)kChannels * (uint64_t)sp * (uint64_t)sp * elemBytes;
        const uint64_t filter = (uint64_t)kChannels * (uint64_t)kChannels * (uint64_t)(v.kernel * v.kernel) * elemBytes;
        const uint64_t bytes = coremlHeldBytes(map + filter, map + map / (uint64_t)(v.stride * v.stride));
        const uint64_t budget = maxRungBytes();
        if (bytes > budget)
        {
          XPUPEAK_VLOG("convolution[%s]: %lld needs %llu MB of a %llu MB budget, stopping\n", tag, (long long)sp,
                       (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
          race.drop(second);
          continue;
        }
        if (ln.lastRate > 0.0 && convFlops(v, sp) / ln.lastRate > kMaxIterUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lld would take too long, stopping\n", tag, (long long)sp);
          race.drop(second);
          continue;
        }
        // On a GPU a prediction is also held to what one run may keep the
        // device busy (gpuRunCapUs): a driver resets a GPU held too long.
        if (ln.lastRate > 0.0 && runCapUs > 0.0 && convFlops(v, sp) / ln.lastRate > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lld would keep the GPU busy ~%.2f s a prediction, past "
                       "--max-time-ml-gpu (%.2f s), stopping\n",
                       tag, (long long)sp, convFlops(v, sp) / ln.lastRate / 1.0e6, runCapUs / 1.0e6);
          race.drop(second);
          continue;
        }
        // The compile cap, checked before paying for the build
        // (xpupeak::MlBuild, mlPredictCreateUs); the first size is a first
        // build.
        xpupeak::MlBuild build({"convolution", row + " " + v.form, std::to_string(sp),
                                xpupeak::mlConvSize(row + " " + v.form, (double)kChannels, (double)sp, (double)v.kernel,
                                                    (double)v.stride)},
                               xpupeak::MlBuildPlan::doubling(ln.prevCreateUs, ln.prevPrevCreateUs,
                                                              /*confirming=*/ln.plateau.flat > 0,
                                                              xpupeak::kMlMaxCreateUs));
        if (build.refused())
        {
          // Before any size, the refusal is all this shape has to say.
          if (ln.rungs == 0)
            ln.fail(build.reason(), build.status());
          race.drop(second);
          continue;
        }

        std::string err;
        const CoremlProgram prog = coremlConvModel(spec, kChannels, sp, v.kernel, v.stride, dt.dtype);
        std::unique_ptr<CoremlSession> s;
        build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
        if (!s)
        {
          XPUPEAK_VLOG("convolution[%s]: %lld create failed: %s\n", tag, (long long)sp, err.c_str());
          ln.fail(err);
          race.drop(second);
          continue;
        }
        const double createUs = build.us();
        if (!s->onDevice())
        {
          const std::string why = coremlOffDeviceReason(dev, *s);
          XPUPEAK_VLOG("convolution[%s]: %lld %s\n", tag, (long long)sp, why.c_str());
          if (ln.rungs == 0)
          {
            ln.fail(why);
            // Too small for the planner is not too big for the unit: a 32x32
            // map stays on the CPU where a 256x256 one goes to the Neural
            // Engine, so the climb goes on.  A shape the unit cannot run at
            // all will not become runnable by growing.
            if (s->offDeviceCapable())
              continue;
          }
          else
            ln.offDeviceNote = "; the " + std::string(coremlKindName(dev.kind)) + " declined larger maps";
          race.drop(second);
          continue;
        }
        if (!coremlBindScalar(*s, "s", dt.dtype, err))
        {
          ln.fail(err, ResultStatus::Error);
          race.drop(second);
          continue;
        }
        auto m = coremlMeasure(*s, warmupCount, kSizeBudgetUs, forceIters, specifiedIters);
        std::string wrong;
        if (m.meanUs > 0.0)
        {
          ln.glueNote = coremlGlueNote(*s);
          wrong = coremlNonFiniteReason(*s, "out", dt.dtype,
                                        "on a " + std::to_string(sp) + "x" + std::to_string(sp) +
                                            " feature map as " + v.note);
        }
        s.reset();
        if (m.meanUs <= 0.0)
        {
          // Logged whatever the row says: above a measured size it publishes
          // the sizes below, and this failure would leave no trace.
          XPUPEAK_VLOG("convolution[%s]: %lld run failed: %s\n", tag, (long long)sp, m.error.c_str());
          ln.fail(m.error, m.status);
          race.drop(second);
          continue;
        }
        // A wrong answer from either shape withholds the whole row, as in
        // gemm.cpp.
        if (!wrong.empty())
        {
          XPUPEAK_VLOG("convolution[%s]: %s\n", tag, wrong.c_str());
          rowWrong = wrong;
          break;
        }
        ln.rungs++;
        if (ln.firstUs == 0.0)
          ln.firstUs = m.meanUs;
        workBound[f] = m.meanUs >= kRaceWorkFactor * ln.firstUs;
        const double flops = convFlops(v, sp);
        const double r = flops * 1.0e6 / m.meanUs;
        ln.lastRate = flops / m.meanUs;
        rate[f] = r;
        XPUPEAK_VLOG("convolution[%s]: %lld -> %.3f (%.1f us)\n", tag, (long long)sp, r, m.meanUs);

        if (r > ln.best * kImproveFactor)
        {
          ln.plateau.gained();
          ln.best = r;
          ln.bestSp = sp;
        }
        else
        {
          if (r > ln.best)
          {
            ln.best = r;
            ln.bestSp = sp;
          }
          if (ladderDropEnds(r, ln.best, 4.0 * m.meanUs))
          {
            XPUPEAK_VLOG("convolution[%s]: %lld fell to %.0f%% of the best, and the next size would take ~%.0f s "
                         "a prediction, stopping\n",
                         tag, (long long)sp, 100.0 * r / ln.best, 4.0 * m.meanUs / 1.0e6);
            race.drop(second);
            continue;
          }
          if (ln.plateau.ends(m.meanUs, createUs, kMaxStrikes))
          {
            race.drop(second);
            continue;
          }
        }
        if (m.probeUs > kMaxIterUs)
        {
          race.drop(second);
          continue;
        }
        if (runCapUs > 0.0 && m.probeUs > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lld measured %.2f s a prediction, past --max-time-ml-gpu (%.2f s), "
                       "stopping\n",
                       tag, (long long)sp, m.probeUs / 1.0e6, runCapUs / 1.0e6);
          race.drop(second);
          continue;
        }
        // A compile cliff, or a size that compiled past the cap anyway, is
        // kept and ends the climb.
        const bool cliff = ln.prevCreateUs > 0.0 && createUs > xpupeak::kMlCreateGrowthFloor &&
                           createUs > ln.prevCreateUs * xpupeak::kMlCreateGrowthFactor;
        ln.prevPrevCreateUs = ln.prevCreateUs;
        ln.prevCreateUs = createUs;
        if (cliff || (sp != kMinSpatial && build.overran()))
          race.drop(second);
      }

      if (rate[0] > 0.0 && rate[1] > 0.0 && workBound[0] && workBound[1])
      {
        const bool open[2] = {race.runs(false), race.runs(true)};
        race.dropTrailing(rate);
        for (int f = 0; f < 2; f++)
          if (open[f] && !race.runs(f == 1))
            XPUPEAK_VLOG("convolution[%s/%s]: %s trails %s by %.2fx at %lld, out of the race\n",
                         dev.displayName.c_str(), row.c_str(), kShapes[f].form, kShapes[1 - f].form,
                         rate[1 - f] / rate[f], (long long)sp);
      }
    }

    const int w = lanes[1].best > lanes[0].best ? 1 : 0;
    const ConvLane &win = lanes[w];
    XPUPEAK_VLOG("convolution[%s/%s]: %s best %.3f at %lld, %s best %.3f at %lld\n", dev.displayName.c_str(),
                 row.c_str(), kShapes[0].form, lanes[0].best, (long long)lanes[0].bestSp, kShapes[1].form,
                 lanes[1].best, (long long)lanes[1].bestSp);
    if (rowWrong.empty() && win.best > 0.0)
    {
      o.dims.set({xpupeak::Dim::Form, kShapes[w].form});
      if (total[w])
      {
        o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(*total[w], xpupeak::DType::Fp16)});
        o.description = xpupeak::totalClause(*total[w], "fp16") + ".";
      }
      o.description += "  Fastest as " + std::string(kShapes[w].note) + ", at a " + std::to_string(win.bestSp) +
                       "x" + std::to_string(win.bestSp) + " feature map" + win.offDeviceNote + win.glueNote + ".";
      xpupeak::markFp32Reduced(
          o.dims, o.description, dt.note,
          answerCheck(dev, format, /*conv1x1=*/true).layout[0],
          "this compute unit's");
      test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
                (float)win.best, o);
    }
    else
    {
      // The reason a row gives is a non-finite read-back's, else a run's
      // failure over a refusal, else the first shape's.
      std::string why = rowWrong;
      ResultStatus status = ResultStatus::Error;
      if (why.empty())
      {
        const ConvLane &l = (lanes[1].errStatus == ResultStatus::Error &&
                             lanes[0].errStatus != ResultStatus::Error) || lanes[0].firstErr.empty()
                                ? lanes[1]
                                : lanes[0];
        why = l.firstErr;
        status = l.errStatus;
      }
      test.skip(row, status, why.empty() ? "no size could be measured" : why, o);
    }
  }

  test.end();
  return 0;
}

#endif // ENABLE_COREML
