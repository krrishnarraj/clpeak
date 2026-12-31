#ifndef XPUPEAK_ML_LADDER_H
#define XPUPEAK_ML_LADDER_H

// How the ML runtimes bound a rung: the numbers the ONNX Runtime, Core ML and
// LiteRT backends share, with a rung's warm-up and probe, the best of a climb
// and when it ends.
//
// Session creation -- writing, compiling and loading a model -- is capped, not
// budgeted.  On a CPU or a GPU it is milliseconds of packing and shader
// compilation; on an NPU it is a vendor compiler run, an axis apart from what a
// run costs: on QNN's HTP a single 8192-cube matmul compiles for 16-71 s while
// running in milliseconds.  The build guard (ml_build.h) checks the cap before
// a build, from what the earlier sizes predict (mlPredictCreateUs), and after
// it.

#include <common/benchmark_enums.h>
#include <common/calibration.h>

#include <cstdint>
#include <string>

namespace xpupeak
{

// Ceiling on the iteration count of a timed batch, for every throughput test in
// these backends.  It is not a time budget, which each test has of its own: it
// is the point past which more samples stop buying anything.  It binds only
// where a run takes under a 500th of the budget.  At the sizes that win a
// convolution row on an M1 Pro, 1.3 to 2.7 ms a run, 500 runs read within 1.2%
// of about two seconds.
//
// Where a short rung does not repeat, the cap is not why.  LiteRT's CPU
// accelerator leaves its threads where the system puts them, and the rate of a
// map that fits the caches follows where they land: on a Threadripper PRO
// 3955WX it spreads as widely over two seconds as over 500 runs.  Nor can a
// size be timed again once the ladder has passed it: after a 512x512 map
// LiteRT's WebGPU accelerator ran the 256x256 one on an RTX 5060 at an eighth
// of its rate.
//
// The dispatch-latency tests each pass a far larger cap of their own: there the
// per-submission overhead *is* the measurement.
constexpr unsigned int kMlMaxIters = 500;

// The gemm ladder's compile cap, in all three: the ladder is the same
// sixteen-layer chain everywhere, and TensorRT's best NVFP4 reading (240
// TFLOPS on an RTX 5060) needed a compile allowance of three minutes to be
// reached at all.  A chain compiles sixteen layers' weights, so the 30 s of
// Core ML's and LiteRT's other ladders (kMlMaxCreateUs) would end it a size
// or two early on a slow compiler.  ONNX Runtime caps every graph at this
// one (kOnnxMaxCreateUs, src/onnx/onnx_peak.h).
constexpr double kMlMaxChainCreateUs = 240.0e6;

// Core ML's and LiteRT's caps on their other graphs: 30 s for the conv and
// resident-bandwidth ladders (and LiteRT's transfer graphs), 60 s for the
// fixed-geometry block, whose longest context legitimately needs the better
// part of a minute on the Neural Engine's compiler.  A create that grew more
// than kMlCreateGrowthFactor since the previous rung, once past
// kMlCreateGrowthFloor, is a compile cliff and ends a conv ladder before the
// next model is even built.
constexpr double kMlMaxCreateUs = 30.0e6;
constexpr double kMlMaxBlockCreateUs = 60.0e6;
constexpr double kMlCreateGrowthFactor = 6.0;

// A growth ratio means something only once the compile it ends with is this
// long: ONNX Runtime's CPU EP went from 0.1 s to 0.7 s simply serializing a
// larger model, and extrapolating that 7x would have cut a ladder short.
constexpr double kMlCreateGrowthFloor = 2.0e6;

// The next doubling's session creation, predicted from the last two.  Doubling
// a dimension is 4x the weights and up to 8x the work, and a compiler's time
// lands anywhere in that range and past it.  Once the latest compile is past
// kMlCreateGrowthFloor, the growth already seen is carried forward: at least
// 4x, and at most 16x so one noisy pair cannot predict a runaway.  Before that,
// 4x.
//
// `confirming` marks the size after one that failed to gain (a plateau strike)
// and squares the growth.  That is where compiles ran away: QNN's HTP grew
// chains 7.3x and then 49x, to 1262 s, which unsquared was predicted under the
// cap.  While the ladder still climbs nothing is squared: TensorRT's best NVFP4
// size on an RTX 5060 (6.1, 20.4, then 92 s) would have been predicted within
// 5% of the cap.
inline double mlPredictCreateUs(double prevUs, double prevPrevUs, bool confirming)
{
  double growth = 4.0;
  if (prevPrevUs > 0.0 && prevUs > kMlCreateGrowthFloor)
  {
    growth = prevUs / prevPrevUs;
    if (confirming)
      growth *= growth;
    growth = growth < 4.0 ? 4.0 : (growth > 16.0 ? 16.0 : growth);
  }
  return prevUs * growth;
}

// A build whose graph grows only in its rows -- the activations, never the
// weights -- predicted from a build of the same graph `rowsFactor` times
// shorter, in step with the rows: ONNX Runtime's tall gemm rungs, and the
// transformer block's 512-token prompt from its 64-token one.  It errs toward
// building: QNN's HTP took 10.3x as long for 8x the rows.
inline double mlPredictRowsCreateUs(double prevUs, double rowsFactor)
{
  return prevUs * rowsFactor;
}

} // namespace xpupeak

// A gemm or convolution ladder's budget for one size's timed runs.  A ladder
// measures several, so it is less than a single-size test would use.
constexpr unsigned int kLadderSizeBudgetUs = 2000000;

// The longest one pass of a size's work may be predicted to take, from the rate
// of the size before; a size that measures longer ends the ladder outright.  So
// a slow device stops early, and faster hardware climbs further under the same
// bound.
//
// A pass is one convolution, or one multiply of a gemm chain and not its run of
// sixteen.  Bounding their sum stops ONNX Runtime's CPU provider on a Zen 2
// Threadripper at 2048, whose kernels are fastest at 8192: int4_weight reads
// 0.79 TFLOPS so, and 1.37 held to one multiply, at the price of iterations of
// up to half a minute.  What one run may hold a GPU for is bounded apart
// (gpuRunCapUs).
constexpr double kLadderMaxPassUs = 2.0e6;

// A run this long is its own warm-up.  A rung warms its graph before the probe
// that sizes the timed batch: one run for the runtime's lazy compilation, then
// --warmup more for clocks and caches.  At the top of a ladder one run is
// seconds of unbroken load, where a clock ramp takes milliseconds, and more of
// them heat a phone until the reading falls: a Galaxy S24's CPU takes 28 s per
// run of a 4096-wide fp32 chain.
constexpr double kSelfWarmingRunUs = 1.0e6;

// Warm a graph and return its probe: one timed run, in microseconds, <= 0 if
// a run failed.  `run(n)` runs the graph n times and returns the mean per
// run, <= 0 on failure.  The first run is never timed: runtimes compile on
// it.  When it lasted kSelfWarmingRunUs the probe follows at once, and a
// probe that lasts as long stands -- the warm-up would only have repeated
// it.  A shorter probe says the first run was mostly compilation, and the
// warm-up goes ahead with the probe counted as one of its runs.
template <class RunN>
double warmAndProbe(RunN &&run, unsigned int warmup)
{
  const double first = run(1);
  if (first <= 0.0)
    return first;
  if (first >= kSelfWarmingRunUs)
  {
    const double probe = run(1);
    if (probe <= 0.0 || probe >= kSelfWarmingRunUs || warmup == 0)
      return probe;
    warmup--;
  }
  if (warmup > 0 && run(warmup) <= 0.0)
    return -1.0;
  return run(1);
}

// When an ML runtime's ladder stops climbing at a size that fell: below
// kLadderDropShare of the row's best, with one run of the next size predicted
// at kLadderDropRunUs or more.  A dip the next size recovers from is ordinary
// (kLadderStrikes), so where that size is cheap it keeps its chance.  Where one
// run of it is seconds of every core, as on a phone, it is heat spent on a
// falling ladder: on a Galaxy S24's CPU two such sizes, predicted at over 12 s
// a run, read 0.32x and 0.40x of their rows' best.
constexpr double kLadderDropShare = 0.90;
constexpr double kLadderDropRunUs = 8.0e6;

inline bool ladderDropEnds(double rate, double best, double nextRunUs)
{
  return rate < best * kLadderDropShare && nextRunUs >= kLadderDropRunUs;
}

// What a size has to beat the best so far by to count as a gain, on Core ML's
// and LiteRT's ladders.  ONNX Runtime's ask for 1.10 (kOnnxPlateauGain,
// src/onnx/onnx_peak.h): how far a row climbs, and so what it reads, follows
// from this, so neither takes the other's.
constexpr double kLadderGain = 1.03;

// How many sizes in a row without one end a climb, on all three.  The grace of
// one is not optional: a size that lands badly and the next that recovers is
// ordinary -- QNN's unsigned int8 matmul read 3.98, 3.66, 13.2 TOPS across
// 2048..8192 -- and a ladder stopped at the first flat step reports a third of
// the device.
constexpr int kLadderStrikes = 2;

// When an ML runtime's ladder stops climbing at sizes that do not gain: after
// `strikes` of them in a row, not counting one that was cheap -- run in under
// kLadderShortRunUs and built in under kMlCreateGrowthFloor.  A flat size is
// weak evidence of a peak: XNNPACK's int8 3x3 convolution on a Threadripper PRO
// 3955WX read 1.29, 1.22 and 1.32 TOPS over its first three maps, then 1.50,
// 1.56 and 1.60.
//
// The line is a cost, not a noise level, so it is the same on every device.
// The next size runs four (convolution) or eight times (gemm) as long as this
// one, and is run four times before its timed batch: from a size under 100 ms
// that is about what the batch itself takes.  Never draw it where one machine's
// readings settle: 5 ms was enough for three test machines, and the same sweeps
// replayed 2.5x slower read low again at 10 ms.
constexpr double kLadderShortRunUs = 100.0e3;

// One form's sizes in a row without a gain.
struct LadderPlateau
{
  int flat = 0;    // every one of them
  int counted = 0; // those that were not cheap

  void gained() { flat = counted = 0; }

  // Whether the climb ends at this size, which did not gain.  One that took
  // long to build ends it whatever the sizes before it cost: on QNN's HTP the
  // next build has taken 18 to 67 times as long again (mlPredictCreateUs).
  bool ends(double runUs, double buildUs, int strikes)
  {
    const bool slowBuild = buildUs >= xpupeak::kMlCreateGrowthFloor;
    flat++;
    if (slowBuild || runUs >= kLadderShortRunUs)
      counted++;
    return counted >= strikes || (slowBuild && flat >= strikes);
  }
};

// What a size that ran means for its climb: it goes on, or it ends, at a size
// that fell where the next would cost seconds (ladderDropEnds) or at one too
// many without a gain (LadderPlateau).
enum class LadderStep { GoesOn, Fell, Flat };

// The best of one climb so far.
struct LadderPeak
{
  double best = 0.0;      // the rate, 0 before any
  int64_t bestSize = 0;   // the size it was read at
  LadderPlateau plateau;

  // Takes a size that ran at `rate`.  `gain` is what counts as one
  // (kLadderGain, kOnnxPlateauGain), `runUs` one run of this size and
  // `nextRunUs` of the next, `buildUs` what this one took to build.
  LadderStep take(int64_t size, double rate, double gain, double runUs, double nextRunUs, double buildUs)
  {
    const bool gained = rate > best * gain;
    if (rate > best)
    {
      best = rate;
      bestSize = size;
    }
    if (gained)
    {
      plateau.gained();
      return LadderStep::GoesOn;
    }
    if (ladderDropEnds(rate, best, nextRunUs))
      return LadderStep::Fell;
    return plateau.ends(runUs, buildUs, kLadderStrikes) ? LadderStep::Flat : LadderStep::GoesOn;
  }
};

// Why a ladder, or one form's climb in a race, has no reading: the first
// reason it met, at the smallest size that did not run.
struct LadderFailure
{
  std::string firstErr;
  ResultStatus errStatus = ResultStatus::Unsupported;

  void fail(const std::string &why, ResultStatus status = ResultStatus::Unsupported)
  {
    if (firstErr.empty())
    {
      firstErr = why;
      errStatus = status;
    }
  }
};

// The one a row gives whose forms all have none: a run's failure over a
// refusal, else the first form's.  Empty where no form said why.
template <class Lanes>
LadderFailure ladderFailure(const Lanes &lanes)
{
  const LadderFailure *said = nullptr;
  for (const LadderFailure &l : lanes)
    if (!l.firstErr.empty() &&
        (!said || (l.errStatus == ResultStatus::Error && said->errStatus != ResultStatus::Error)))
      said = &l;
  return said ? *said : LadderFailure();
}

// The longest one run of an ML runtime's graph -- an ONNX Runtime Run, a LiteRT
// invoke, a Core ML prediction -- may be predicted to take on a device of
// `type`, in microseconds, or 0 where nothing bounds it.  A runtime can hand a
// GPU a whole graph as one submission, and a driver resets a GPU one submission
// holds too long: ONNX Runtime's WebGPU provider gives a Galaxy S24's Adreno
// 750 a 4096-wide fp32 chain as 7.4 s of work, and the device is reset 2.8 s
// in.  The bound is --max-time-ml-gpu (DEFAULT_ML_GPU_TARGET_TIME_US), which
// the ML backends carry in cfg.targetTimeUs -- nothing else there reads it.
// Only on a GPU: those watchdogs guard a device that also drives a display, and
// an NPU drives none.
inline double gpuRunCapUs(DeviceType type, const benchmark_config_t &cfg)
{
  return type == DeviceType::Gpu ? (double)cfg.targetTimeUs : 0.0;
}

// Whether an ML runtime's matmul ladder on a device of `type` times a scout --
// a chain an eighth of its first size's work (kScoutDim, ml_gemm.h) -- before
// that size.  The scout's rate predicts the first size for the caps on one run
// and one multiply: on a mid-range phone's CPU LiteRT's int16x8 runs a
// 1024-wide chain at 38 s a run, five times for one reading without a scout.
// Not on an NPU, where a scout is one more compile and no format has come near
// the caps at the first size.
inline bool mlLadderScouts(DeviceType type)
{
  return type != DeviceType::Accelerator && type != DeviceType::Npu;
}

#endif // XPUPEAK_ML_LADDER_H
