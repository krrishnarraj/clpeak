#ifndef XPUPEAK_ML_LADDER_H
#define XPUPEAK_ML_LADDER_H

// How the ML runtimes bound a rung: the cap on a timed batch's iterations,
// the caps on building a session, and the prediction of the next size's
// build -- the numbers the ONNX Runtime, Core ML and LiteRT backends share.
//
// Session creation -- writing, compiling and loading a model -- is capped,
// not budgeted.  On a CPU or a GPU it is milliseconds of packing and shader
// compilation; on an NPU it is a vendor compiler run, an axis apart from the
// per-iteration gates: on QNN's HTP a single 8192-cube matmul compiles for
// 16-71 s while running in milliseconds.  A ladder skips a size whose
// compile the earlier sizes predict past its cap (mlPredictCreateUs), and
// stops after a size whose compile went past it anyway -- keeping that
// size's reading.  The first size is always built: its time seeds the
// prediction.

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
// 500 leaves the search's own tolerance (3%) far above the sampling noise at
// every rung measured, and it binds only where a rung is already fast enough
// for the count to be meaningless.  Slow rungs never reach it and are
// governed by the time budget exactly as before.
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
// one (kOnnxMaxCreateUs, include/onnx/onnx_peak.h).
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

} // namespace xpupeak

#endif // XPUPEAK_ML_LADDER_H
