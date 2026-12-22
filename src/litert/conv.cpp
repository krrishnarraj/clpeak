#ifdef ENABLE_LITERT

// litert-conv: 2-D convolution peak through LiteRT.
//
// Mobile accelerators were built for convolution before they were asked to
// do anything else -- every NPU's headline TOPS figure is an int8
// convolution -- and the gap between this and litert-gemm is an
// architectural number in its own right.  One row per format, fp32, fp16
// and full-integer int8, at a fixed 256 channels: a 3x3 at stride 2 raced
// against a 1x1 (arithmetically a matmul per pixel) at every feature-map
// size, each swept until its rate stops improving, the faster reported and
// named in `form`.  The recipe is the ONNX and Core ML backends'
// (src/onnx/conv.cpp, whose kShapes says why the 3x3's stride is 2: at 1,
// the GPU accelerator runs it as `convolution_winograd_3x3`, about a quarter
// of the multiplies counted), so the rows divide row for row; the int8 row
// is this backend's own, because TFLite is where int8 convolution ships, and
// is there only for a shape whose answer is exact int8 arithmetic
// (proof.cpp).

#include <common/form_race.h>
#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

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

// A row's forms race only on feature maps large enough to be work, not
// dispatch: a size settles a race once every form timed there took this many
// times as long a pass as at its first size.  A GPU's 8-bit kernels are used
// for large layers only, and on an M1 Pro both forms of every int8 row tied
// at 64 by 64, where a pass is the cost of asking.  The shapes need it too:
// where a pass is the cost of asking, the 3x3 -- 2.25 times the arithmetic
// of a 1x1 on the same map -- reads 2.25 times the rate.
constexpr double kRaceWorkFactor = 8.0;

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

// A spelling of the row's work: the shape, its `form` word, and what the
// row's description calls it.  A depthwise 3x3 is not raced: it reads two
// orders of magnitude under the dense shapes (src/onnx/conv.cpp), never the
// peak.
struct Shape
{
  int64_t kernel;
  int64_t stride;
  const char *form;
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

const Shape kShapes[2] = {
    {3, 2, "conv3x3s2", "the stride-2 3x3"},
    {1, 1, "conv1x1", "the 1x1"},
};
constexpr size_t kShapeCount = 2;

double convFlops(const Shape &v, int64_t spatial)
{
  const double out = (double)(spatial / v.stride);   // the output's side
  return 2.0 * (double)kChannels * out * out * (double)kChannels * (double)(v.kernel * v.kernel);
}

// One form's climb over feature-map sizes: a shape, through one of the
// GPU's choices.
struct ConvLane
{
  double best = 0.0;
  int64_t bestSp = 0;
  double firstUs = 0.0;   // the mean pass at its first size: what asking costs
  std::string firstErr, kernel;
  ResultStatus errStatus = ResultStatus::Unsupported;
  double lastRate = 0.0, prevCreateUs = 0.0;
  int rungs = 0;
  LadderPlateau plateau;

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

int LitertPeak::runConv(const LitertRuntime &rt, const litert_device_info_t &dev, benchmark_config_t &cfg)
{
  // The longest one pass may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(dev.deviceType, cfg);

  logger::TestSpec testSpec{"flops",
      "2-D convolution rate on this accelerator at 256 channels: a stride-2 3x3 "
      "raced against a 1x1 over feature-map size, the faster reported at its "
      "best.  Set against the matmul rows, it shows how well this accelerator "
      "handles convolution.  A format whose answer is not the arithmetic it is "
      "named for reports unsupported.",
      TestShape::Heterogeneous, "format"};
  // Revision 2 (3.0.1): the dense 3x3 at stride 2, where 3.0.0 ran it at
  // stride 1 and the GPU read 12.8 TFLOPS of Winograd on a 5.3 TFLOPS M1 Pro
  // (src/onnx/conv.cpp, kShapes).  The race of the two shapes (4.0.0) needs
  // no revision: a row without `layer` is a key of its own.
  // Revision 3 (4.0.0): a size that was cheap to run and build no longer ends
  // the climb (LadderPlateau, include/common/ml_ladder.h).  Counting it read
  // the CPU's rows up to 18% low in some runs and not in others.
  testSpec.revision = 3;
  auto test = currentDeviceScope->beginTest(testSpec);

  for (const Format &fmt : kFormats)
  {
    if (xpupeak::cancelRequested())
      break;
    const LitertPlan plan = litertPlanFor(fmt.f, dev.accel);
    logger::EmitOptions o;
    o.description = fmt.note;
    o.dims = litertFormatDims(fmt.f, plan);
    const std::string row = xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});
    if (plan.integerOps)
      o.unit = "ops";
    if (!plan.applies)
    {
      test.skip(row, ResultStatus::Unsupported, plan.whyNot, o);
      continue;
    }

    // The GPU's choices a row races: on a GPU with 8-bit kernels for the
    // format, with them disallowed and allowed, and on one with two graph
    // pipelines each through both (gemm.cpp has why).  Each is checked once,
    // as the same product written as a 1x1 convolution -- the 1x1 shape's own
    // graph, and for the 3x3 the nearest one there is -- in the inputs and
    // outputs it answers right with.  A choice whose answer is wrong leaves
    // the race in both shapes.
    std::vector<LitertForm> gpuForms;
    std::vector<std::string> wrong;
    {
      std::vector<LitertForm> asked;
      for (int k = 0; k <= (plan.gpuInt8KernelChoice ? 1 : 0); k++)
        asked.push_back(LitertForm{true, k == 1, false});
      for (const LitertForm &a : litertWithPipelines(std::move(asked), plan))
      {
        LitertForm form = resolveIo(rt, dev, fmt.f, a);
        wrong.push_back(wrongAnswer(rt, dev, fmt.f, form));
        form.conv1x1 = false;
        gpuForms.push_back(form);
      }
    }
    const size_t ng = gpuForms.size();

    // The race is over every shape through every GPU choice: form f is shape
    // f / ng through choice f % ng, the shapes' order outermost, so within a
    // shape the first choice listed keeps a tie (gemm.cpp).  The GPU's
    // choices settle within a shape by MultiFormRace's rule; across the
    // shapes only a clear loser drops, since two programs' margin moves with
    // the map and a tie at one size says nothing about the next
    // (FormRace::dropTrailing).
    const size_t nf = kShapeCount * ng;
    xpupeak::MultiFormRace race(nf);
    std::vector<ConvLane> lanes(nf);
    auto shapeOf = [&](size_t f) -> const Shape & { return kShapes[f / ng]; };
    auto gpuWords = [&](size_t f) { return ng > 1 ? litertGpuFormWords(plan, gpuForms[f % ng]) : std::string(); };
    auto what = [&](size_t f) { return " " + std::string(shapeOf(f).form) + gpuWords(f); };
    // A form's graph as the checks and the probes spell it: the 1x1 as the
    // matmul's, which it is.
    auto checked = [&](size_t f) {
      LitertForm form = gpuForms[f % ng];
      form.conv1x1 = shapeOf(f).kernel == 1;
      return form;
    };
    // What the row is named for is asked of each shape itself (unprovenAnswer,
    // proof.cpp), since one kernel may be integer and the other not: an RTX
    // 5060 runs the 1x1 through LiteRT's 8-bit kernels exactly, and the 3x3 in
    // float.  A shape that is not the format's arithmetic leaves the race.
    std::vector<std::string> unproven(nf);
    size_t out = 0, told = nf;   // `told`: the first form that answers right
    for (size_t f = 0; f < nf; f++)
    {
      if (wrong[f % ng].empty())
      {
        unproven[f] = unprovenAnswer(rt, dev, fmt.f, checked(f), shapeOf(f).kernel, shapeOf(f).stride);
        told = std::min(told, f);
      }
      const std::string &why = wrong[f % ng].empty() ? unproven[f] : wrong[f % ng];
      if (why.empty())
        continue;
      XPUPEAK_VLOG("convolution[%s/%s]:%s: %s\n", dev.displayName.c_str(), row.c_str(), what(f).c_str(),
                   why.c_str());
      race.drop(f);
      out++;
    }
    if (out == nf)
    {
      test.skip(row, told == nf ? ResultStatus::Error : ResultStatus::Unsupported,
                told == nf ? wrong[0] : unproven[told], o);
      continue;
    }
    bool rowWrong = false;   // a non-finite read-back, which withholds the row

    for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done() && !rowWrong; sp *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      std::vector<double> rate(nf, 0.0), createUsAt(nf, 0.0);
      std::vector<bool> workBound(nf, false);

      for (size_t f = 0; f < nf; f++)
      {
        if (!race.runs(f) || xpupeak::cancelRequested())
          continue;
        ConvLane &ln = lanes[f];
        const Shape &v = shapeOf(f);
        const LitertForm &gf = gpuForms[f % ng];
        const LitertPlan fp = litertFormPlan(plan, gf);
        const std::string form = what(f);
        // The feature map and the filter are constants (litertHeldBytes);
        // the scaled copy of the map and the result, a quarter of it at
        // stride 2, are activations.
        LitertHeld held;
        held.grid = (uint64_t)kChannels * (uint64_t)sp * (uint64_t)sp;
        held.weights = (uint64_t)(kChannels * kChannels * v.kernel * v.kernel);
        held.weightBytes = litertElemBytes(plan.weight, (int64_t)held.weights);
        held.activations = held.grid + held.grid / (uint64_t)(v.stride * v.stride);
        const uint64_t bytes = litertHeldBytes(plan, dev.accel, held), budget = maxRungBytes(dev.accel);
        if (bytes > budget)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s needs %llu MB of a %llu MB budget, stopping\n",
                       dev.displayName.c_str(), row.c_str(), (long long)sp, form.c_str(),
                       (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
          race.drop(f);
          continue;
        }
        if (ln.lastRate > 0.0 && convFlops(v, sp) / ln.lastRate > kMaxIterUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s would take too long, stopping\n", dev.displayName.c_str(),
                       row.c_str(), (long long)sp, form.c_str());
          race.drop(f);
          continue;
        }
        // On a GPU a pass is also held to what one run may keep the device
        // busy (gpuRunCapUs): a driver resets a GPU held too long.
        if (ln.lastRate > 0.0 && runCapUs > 0.0 && convFlops(v, sp) / ln.lastRate > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s would keep the GPU busy ~%.2f s a pass, past "
                       "--max-time-ml-gpu (%.2f s), stopping\n",
                       dev.displayName.c_str(), row.c_str(), (long long)sp, form.c_str(),
                       convFlops(v, sp) / ln.lastRate / 1.0e6, runCapUs / 1.0e6);
          race.drop(f);
          continue;
        }
        // A doubled map compiles in up to four times the time -- above
        // what every session here costs whatever its graph
        // (litertCreateFloorUs), which on a MediaTek APU is 15 s and alone
        // would end the climb after its first size.
        // Checked before paying for the build (xpupeak::MlBuild); the
        // first size is a first build.
        const double floorUs = std::min(litertCreateFloorUs(dev.accel), ln.prevCreateUs);
        const xpupeak::MlBuildPlan buildPlan = xpupeak::MlBuildPlan::predicted(
            ln.prevCreateUs > 0.0 ? floorUs + (ln.prevCreateUs - floorUs) * 4.0 : 0.0, xpupeak::kMlMaxCreateUs);
        const std::string key = std::to_string(sp) + form;
        const xpupeak::MlGraphSize size =
            xpupeak::mlConvSize(row + form, (double)kChannels, (double)sp, (double)v.kernel, (double)v.stride);
        xpupeak::MlBuild build({"convolution", row, key, size}, buildPlan);
        if (build.refused())
        {
          // Before any size, the refusal is all this shape has to say.
          if (ln.rungs == 0)
            ln.fail(build.reason(), build.status());
          race.drop(f);
          continue;
        }

        if (ln.rungs == 0 && ln.kernel.empty())
          ln.kernel = litertProfiledKernel(
              rt, dev, [&] { return litertConvModel(fp, kChannels, sp, v.kernel, v.stride); },
              litertConfigFor(fp, gf, true), fp, {"convolution", row, key + " profiled", size}, buildPlan);

        std::string err;
        auto model = litertConvModel(fp, kChannels, sp, v.kernel, v.stride);
        std::unique_ptr<LitertSession> s;
        build.run([&] {
          return (s = LitertSession::create(rt, dev, std::move(model), litertConfigFor(fp, gf), err)) != nullptr;
        });
        if (!s)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s create failed: %s\n", dev.displayName.c_str(), row.c_str(),
                       (long long)sp, form.c_str(), err.c_str());
          ln.fail(err);
          race.drop(f);
          continue;
        }
        const double createUs = s->createUs;   // the race's build cost (readyUs)
        const double bu = build.us();          // the cliff's, and the next size's plan
        if (!s->onDevice())
        {
          ln.fail(s->offDevice());
          race.drop(f);
          continue;
        }
        if (!litertBindScalar(*s, fp, err))
        {
          ln.fail(err, ResultStatus::Error);
          race.drop(f);
          continue;
        }
        auto m = litertMeasure(*s, warmupCount, kSizeBudgetUs, forceIters, specifiedIters);
        const double readyUs = createUs + s->firstRunUs;   // the race's build cost, as in gemm.cpp
        const std::string nonFinite =
            (m.meanUs > 0.0) ? litertNonFiniteReason(*s, litertIoType(fp),
                                                     "on a " + std::to_string(sp) + "x" + std::to_string(sp) +
                                                         " feature map as " + v.note + gpuWords(f))
                             : std::string();
        s.reset();
        if (m.meanUs <= 0.0)
        {
          // Logged whatever the row says: above a measured size it
          // publishes the sizes below, and this failure would leave no
          // trace.
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s run failed: %s\n", dev.displayName.c_str(), row.c_str(),
                       (long long)sp, form.c_str(), m.error.c_str());
          const ResultStatus st = runFailure(rt, dev, fmt.f, checked(f), m.status, m.error);
          ln.fail(m.error, st);
          race.drop(f);
          continue;
        }
        // A wrong answer from any form withholds the whole row, as in
        // gemm.cpp.
        if (!nonFinite.empty())
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %s\n", dev.displayName.c_str(), row.c_str(), nonFinite.c_str());
          for (ConvLane &l : lanes)
          {
            l.best = 0.0;
            l.firstErr = nonFinite;
            l.errStatus = ResultStatus::Error;
          }
          rowWrong = true;
          break;
        }
        ln.rungs++;
        if (ln.firstUs == 0.0)
          ln.firstUs = m.meanUs;
        workBound[f] = m.meanUs >= kRaceWorkFactor * ln.firstUs;
        const double flops = convFlops(v, sp);
        const double r = flops * 1.0e6 / m.meanUs;
        ln.lastRate = flops / m.meanUs;
        XPUPEAK_VLOG("convolution[%s/%s]: %lld%s -> %.3f (%.1f us)\n", dev.displayName.c_str(), row.c_str(),
                     (long long)sp, form.c_str(), r, m.meanUs);
        rate[f] = r;
        createUsAt[f] = readyUs;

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
            XPUPEAK_VLOG("convolution[%s/%s]: %lld%s fell to %.0f%% of the best, and the next size would "
                         "take ~%.0f s a pass, stopping\n",
                         dev.displayName.c_str(), row.c_str(), (long long)sp, form.c_str(), 100.0 * r / ln.best,
                         4.0 * m.meanUs / 1.0e6);
            race.drop(f);
          }
          else if (ln.plateau.ends(m.meanUs, bu, kMaxStrikes))
            race.drop(f);
        }
        if (race.runs(f) && m.probeUs > kMaxIterUs)
          race.drop(f);
        else if (race.runs(f) && runCapUs > 0.0 && m.probeUs > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lld%s measured %.2f s a pass, past --max-time-ml-gpu (%.2f s), "
                       "stopping\n",
                       dev.displayName.c_str(), row.c_str(), (long long)sp, form.c_str(), m.probeUs / 1.0e6,
                       runCapUs / 1.0e6);
          race.drop(f);
        }
        else if (race.runs(f) && ln.prevCreateUs > 0.0 && bu > xpupeak::kMlCreateGrowthFloor &&
                 bu > ln.prevCreateUs * xpupeak::kMlCreateGrowthFactor)
          race.drop(f);
        else if (race.runs(f) && sp != kMinSpatial && build.overran())
          race.drop(f);
        ln.prevCreateUs = bu;
      }
      if (rowWrong)
        break;

      // Whether every form timed at this size among those `in` takes did
      // work, and how many there were.
      auto timedWork = [&](auto in, size_t &timed) {
        bool work = true;
        timed = 0;
        for (size_t f = 0; f < nf; f++)
          if (in(f) && rate[f] > 0.0)
          {
            timed++;
            work = work && workBound[f];
          }
        return work;
      };
      // Within a shape, the GPU's choices settle as gemm's do.
      for (size_t sh = 0; sh < kShapeCount && ng > 1; sh++)
      {
        size_t timed = 0;
        if (!timedWork([&](size_t f) { return f / ng == sh; }, timed) || timed < 2)
          continue;
        std::vector<double> mine(nf, 0.0);
        for (size_t f = sh * ng; f < (sh + 1) * ng; f++)
          mine[f] = rate[f];
        race.settle(mine, createUsAt);
      }
      // Across the shapes, a form that trails the fastest by
      // kFormRaceBehind drops out; a tie stays open.
      size_t timed = 0, shapesTimed = 0;
      for (size_t sh = 0; sh < kShapeCount; sh++)
      {
        size_t t = 0;
        timedWork([&](size_t f) { return f / ng == sh; }, t);
        shapesTimed += t > 0;
      }
      if (shapesTimed == kShapeCount && timedWork([](size_t) { return true; }, timed))
      {
        size_t lead = 0;
        for (size_t f = 1; f < nf; f++)
          if (rate[f] > rate[lead])
            lead = f;
        for (size_t f = 0; f < nf; f++)
          if (race.runs(f) && rate[f] > 0.0 && rate[lead] >= rate[f] * xpupeak::kFormRaceBehind)
          {
            XPUPEAK_VLOG("convolution[%s/%s]:%s trails%s by %.2fx at %lld, out of the race\n",
                         dev.displayName.c_str(), row.c_str(), what(f).c_str(), what(lead).c_str(),
                         rate[lead] / rate[f], (long long)sp);
            race.drop(f);
          }
      }
    }

    size_t w = 0;
    for (size_t f = 1; f < nf; f++)
      if (lanes[f].best > lanes[w].best)
        w = f;
    for (size_t f = 0; f < nf; f++)
      XPUPEAK_VLOG("convolution[%s/%s]:%s best %.3f at %lld\n", dev.displayName.c_str(), row.c_str(),
                   what(f).c_str(), lanes[f].best, (long long)lanes[f].bestSp);
    const ConvLane &win = lanes[w];
    if (win.best > 0.0)
    {
      // The row names its winning shape in `form`, a GPU's choices in its
      // words (gpuWords), and the arithmetic that shape's answer shows.
      o.dims.set({xpupeak::Dim::Form, shapeOf(w).form});
      o.description =
          plan.integerOps
              ? "int8 activations and per-channel int8 weights; the answer is exact int8 arithmetic."
              : litertNameTotal(fmt.f,
                                runningTotal(rt, dev, fmt.f, checked(w), shapeOf(w).kernel, shapeOf(w).stride),
                                o.dims, fmt.note);
      o.description += "  Fastest as " + std::string(shapeOf(w).note) + ", at a " + std::to_string(win.bestSp) +
                       "x" + std::to_string(win.bestSp) + " feature map" + gpuWords(w);
      if (!win.kernel.empty())
        o.description += ", as `" + win.kernel + "`";
      if (gpuForms[w % ng].floatIo)
        o.description += ", with float inputs and outputs";
      o.description += ".";
      xpupeak::markFp32Reduced(o.dims, o.description, fmt.note, answerCheck(rt, dev, fmt.f, gpuForms[w % ng]),
                               "this accelerator's");
      test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
                (float)win.best, o);
    }
    else
    {
      const ConvLane *l = nullptr;
      for (const ConvLane &ln : lanes)
        if (!ln.firstErr.empty() && (!l || (ln.errStatus == ResultStatus::Error && l->errStatus != ResultStatus::Error)))
          l = &ln;
      std::string why = l ? l->firstErr : std::string();
      ResultStatus status = l ? l->errStatus : ResultStatus::Unsupported;
      for (size_t g = 0; g < ng && why.empty(); g++)
        if (!wrong[g].empty())
        {
          why = wrong[g];
          status = ResultStatus::Error;
        }
      test.skip(row, status, why.empty() ? "no size could be measured" : why, o);
    }
  }

  test.end();
  return 0;
}

#endif // ENABLE_LITERT
