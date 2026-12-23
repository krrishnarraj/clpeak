#ifndef XPUPEAK_ML_LADDER_H
#define XPUPEAK_ML_LADDER_H

// How the ML runtimes bound a rung: the cap on a timed batch's iterations,
// the caps on building a session, and the prediction of the next size's
// build -- the numbers the ONNX Runtime, Core ML and LiteRT backends share --
// with a rung's time budget and the cap on one pass of its work, the warm-up
// before its probe (warmAndProbe), when a falling ladder stops
// (ladderDropEnds) and one that no longer gains (LadderPlateau), the best of a
// climb and whether it goes on (LadderPeak), the reason a form gives for
// having no reading (LadderFailure), the cap on one run on a GPU
// (gpuRunCapUs) and whether a matmul ladder times a scout first
// (mlLadderScouts).
//
// Session creation -- writing, compiling and loading a model -- is capped,
// not budgeted.  On a CPU or a GPU it is milliseconds of packing and shader
// compilation; on an NPU it is a vendor compiler run, an axis apart from the
// per-iteration gates: on QNN's HTP a single 8192-cube matmul compiles for
// 16-71 s while running in milliseconds.  A ladder skips a size whose
// compile the earlier sizes predict past its cap (mlPredictCreateUs), and
// stops after a size whose compile went past it anyway -- keeping that
// size's reading.  The first size is predicted from the ladder's scout
// where it has one, and is otherwise a first build, whose time seeds the
// prediction.  Both checks are the build guard's (ml_build.h), which also
// predicts any size from an overrun of a graph it covers on the same
// device, another format's or another test's.

#include <common/benchmark_enums.h>
#include <common/calibration.h>

#include <cstdint>
#include <string>

namespace xpupeak
{

// Ceiling on the iteration count of a timed batch, for every throughput test
// in these backends.  It is not a time budget -- each test keeps its own of
// those -- it is the point past which more samples stop buying anything.
//
// Without it the budget alone sizes the batch, and at the small end of a
// sweep that runs away: a 1x1 convolution over a 32x32 feature map takes
// 166 us on an M1 Pro's Neural Engine, so a 2 s budget asks for twelve
// thousand repetitions of it.  The mean stopped moving after a few hundred,
// and the extra eleven thousand are the difference between measuring the
// device and waiting for it.  The effect grows with the hardware: the faster
// the provider, the more of the ladder lands in this regime, so an RTX 5060
// under TensorRT spends more of its run here than a phone does.
//
// It binds only where a run takes under a 500th of the budget; slow rungs
// never reach it and are governed by the budget.  At the capped sizes that
// win a convolution row on an M1 Pro -- on its Neural Engine, GPU and CPU, at
// 1.3 to 2.7 ms a run -- 500 runs read within 1.2% of about two seconds.
//
// Where a short rung does not repeat, the cap is not why.  LiteRT's CPU
// accelerator leaves its threads where the system puts them, and on a
// Threadripper PRO 3955WX the rate of a map that fits the caches follows how
// many of the sixteen cores they land on.  In 39 sessions the fp32 3x3 over a
// 32x32 map read 0.68-1.15 TFLOPS for 500 runs and 0.72-1.21 for two seconds,
// where the 512x512 map reads 1.10-1.15, and one run in three published the
// small map.  Its high readings are no noise to filter out: with each thread
// held to a CPU of its own the same program's row reads 1.54-1.61, at the
// 128x128 map.  Nor can a size be timed again once the ladder has passed it:
// after a 512x512 map LiteRT's WebGPU accelerator ran the 256x256 one on an
// RTX 5060 at an eighth of its rate.
//
// The dispatch-latency tests are the deliberate exception: there the
// per-submission overhead *is* the measurement, one submission is
// microseconds, and each passes its own far larger cap.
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

// The next doubling's session creation, predicted from the last two.
// Doubling a dimension is 4x the weights and up to 8x the work, and a
// compiler's time lands anywhere in that range and past it.  Once the latest
// compile is past kMlCreateGrowthFloor, the growth already seen is carried
// forward -- at least 4x, bounded at 16x so one noisy pair cannot predict a
// runaway; before that, 4x.  No steeper while the ladder is still climbing:
// TensorRT's NVFP4 multiply on an RTX 5060 compiled in 6.1, 20.4 and then
// 92 s for its best reading (238 TFLOPS at 32768), and squaring the 3.3x
// step before it would have predicted that size within 5% of the cap.
//
// `confirming` marks the size after one that failed to gain (a plateau
// strike) -- the size that decides whether the plateau is real -- and squares
// the growth instead.  That is where compiles ran away.  QNN's HTP grew chains
// 7.3x and then 49x (to 1262 s), 11.8x and then 67x, 5.3x and then 32x, and
// 3.65x and then 18x, each time on the size after one that had not gained.
// All four were predicted under the cap unsquared, for over an hour of
// compiles in one run and no better reading.  The sizes that did beat a flat
// step, on QNN, TensorRT, CUDA and CPU providers alike, gained 0-7%, and the
// square predicted none of them past 71 s.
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
// shorter: in step with the rows, as a run would be.  It is the rule for
// ONNX Runtime's tall gemm rungs (each doubles the rows of the one before,
// the first does the best square rung's work) and for the transformer
// block's 512-token prompt, eight times its 64-token build.  Where it has
// been measured it is the low side of the truth: QNN's HTP built the fp16
// block's 64-token prompt in 3.3 s and its 512-token prompt in 33.9, 10.3x
// for 8x the rows -- a prediction that errs toward building.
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
// a slow device stops early instead of spending minutes on one size, and the
// bound scales itself: hardware fast enough to make a bigger size cheap is
// exactly the hardware that should try it.
//
// A pass is one convolution, or one multiply of a gemm chain and not its run.
// A run holds sixteen, and bounding their sum stopped slow devices four times
// narrower than one multiply would have: ONNX Runtime's CPU provider on a Zen 2
// Threadripper, whose kernels are fastest at 8192, stopped at 2048 and read
// int4_weight 0.79 TFLOPS against the single multiply's 1.18.  Held to one
// multiply it climbs to 4096-8192 and reads 1.37, int8 1.80 TOPS against 1.47
// -- at the price of iterations of up to half a minute there.  What one run may
// hold a GPU for is bounded apart (gpuRunCapUs).
constexpr double kLadderMaxPassUs = 2.0e6;

// A run this long is its own warm-up.  An ML runtime's rung warms its graph
// before the probe that sizes the timed batch: one run for the runtime's
// lazy compilation, then --warmup more for clocks and caches.  At the top of
// a ladder one run is seconds of unbroken load -- a Galaxy S24's CPU takes
// 28 s per run of a 4096-wide fp32 chain, and four such runs for one reading
// heat the phone until the reading falls -- where a clock ramp takes
// milliseconds.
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
// kLadderDropShare of the row's best, with one run of the next size
// predicted at kLadderDropRunUs or more.  A ladder grants one size without
// gain past the best, because a dip the next size recovers from is
// ordinary -- QNN's int8 matmul reads 3.98, 3.66, 13.2 TOPS across
// 2048..8192; Core ML's CPU depthwise convolution 28, 19, 35.  Where the
// next size is cheap it keeps that chance.  Where one run of it is seconds
// of every core, as on a phone, it is heat spent on a falling ladder: on a
// Galaxy S24's CPU two such sizes, predicted at 12.6 and 12.8 s a run, read
// 0.32x and 0.40x of their rows' best.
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
// 2048..8192, and ONNX Runtime's CPU EP 1.01, 1.02, 1.27, 1.49 across
// 1024..8192 -- and a ladder stopped at the first flat step reports a third of
// the device.
constexpr int kLadderStrikes = 2;

// When an ML runtime's ladder stops climbing at sizes that do not gain:
// after `strikes` of them in a row, not counting one that was cheap -- run in
// under kLadderShortRunUs and built in under kMlCreateGrowthFloor.  A flat
// size is weak evidence of a peak: XNNPACK's int8 3x3 convolution on a
// Threadripper PRO 3955WX read 1.29, 1.22 and 1.32 TOPS over its first three
// maps, then 1.50, 1.56 and 1.60, and two flat sizes ended that row 10-18%
// low in four sweeps of eight.  Where the next size is cheap, climbing on
// costs less than being wrong.
//
// The line is a cost, not a noise level, so it is the same on every device.
// The next size runs four (convolution) or eight times (gemm) as long as this
// one, and is run four times before its timed batch: from a size under 100 ms
// that is at most 1.6 or 3.2 s, about what the batch itself takes.  The line
// must not be drawn where one machine's readings settle.  Full sweeps of an
// M1 Pro, the 3955WX and an RTX 5060 have no reading more than 3% low from a
// 5 ms line up, but the same sweeps replayed 2.5x slower have them again at
// 10 ms; at 100 ms they have none from 20x faster to 40x slower.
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

// The longest one run of an ML runtime's graph -- an ONNX Runtime Run, a
// LiteRT invoke, a Core ML prediction -- may be predicted to take on a device
// of `type`, in microseconds, or 0 where nothing bounds it.  A runtime can
// hand a GPU a whole graph as one submission, and a driver resets a GPU one
// submission holds too long: ONNX Runtime's WebGPU provider submits every
// sixteen dispatches, so a 4096-wide fp32 chain goes to a Galaxy S24's
// Adreno 750 as 7.4 s of work and the device is reset 2.8 s in.  On a GPU
// the bound is --max-time-ml-gpu (DEFAULT_ML_GPU_TARGET_TIME_US), which the
// ML backends carry in cfg.targetTimeUs -- nothing else there reads it.
// Only on a GPU: those watchdogs guard a device that also drives a display,
// and an NPU drives none.
inline double gpuRunCapUs(DeviceType type, const benchmark_config_t &cfg)
{
  return type == DeviceType::Gpu ? (double)cfg.targetTimeUs : 0.0;
}

// Whether an ML runtime's matmul ladder on a device of `type` times a scout
// -- a chain an eighth of its first size's work -- before that size.  The
// scout's rate predicts the first size for the caps on one run and one
// multiply, and a row too slow for the first size starts at the scout's
// instead: on a mid-range phone's CPU LiteRT's int16x8 runs a 1024-wide
// chain at 38 s a run, five times for one reading without a scout.  Not on
// an NPU, where a scout is one more compile and no format has come near the
// caps at the first size.
inline bool mlLadderScouts(DeviceType type)
{
  return type != DeviceType::Accelerator && type != DeviceType::Npu;
}

#endif // XPUPEAK_ML_LADDER_H
