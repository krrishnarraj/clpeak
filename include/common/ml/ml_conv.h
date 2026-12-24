#ifndef XPUPEAK_ML_CONV_H
#define XPUPEAK_ML_CONV_H

// The 2-D convolution test of the ONNX Runtime, Core ML and LiteRT backends:
// the two shapes a row races, what they count and hold, and one shape's climb
// over feature-map sizes (namespace ml_conv).  One copy, so the rows divide.
// What each backend keeps is how it runs a size, and the most a size may hold
// (its maxRungBytes()), which the copies its runtime makes decide.
//
// Worth measuring beside gemm because neural accelerators were built for
// convolution first: the gap between the two says what a device's hardware was
// shaped for.  The shapes race because neither wins everywhere: through Core ML
// the Neural Engine reads 4.66 TFLOPS as the 1x1 against 4.24 as the 3x3, and
// the CPU 1.32 against 2.00.

#include <common/form_race.h>
#include <common/logger.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_ladder.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace xpupeak
{
namespace ml_conv
{

// Channel count is fixed and the feature map grows, so every row keeps the
// same weights and only the work per weight changes.  256 channels is wide
// enough to fill an accelerator's array and narrow enough that the 3x3 weights
// stay a couple of megabytes.
constexpr int64_t kChannels = 256;
constexpr int64_t kMinSpatial = 32;

// No size limit in effect: the sweep stops when the rate stops improving, when
// one run would take too long, or when the feature map stops fitting, so a
// faster device climbs further without the number changing meaning.
constexpr int64_t kMaxSpatial = 4096;

// A row's forms race only on feature maps large enough to be work, not
// dispatch: a size may drop a form once each took this many times as long a run
// there as at its first size (Climb::doesWork).  At 32 by 32 a run is the cost
// of asking -- some 0.6 ms on the Neural Engine, against tens of microseconds
// of arithmetic -- so both shapes take about the same time, and the 3x3, which
// counts 2.25 times the arithmetic of a 1x1 on the same map, reads 2.25 times
// the rate.  A GPU's 8-bit kernels need it too: they are used for large layers
// only.
constexpr double kRaceWorkFactor = 8.0;

// A spelling of the row's work: the shape, its `form` word, and what the row's
// description calls it.
struct Shape
{
  int64_t kernel;
  int64_t stride;
  const char *form;
  const char *note;
};

// The dense 3x3 runs at stride 2 because a FLOPS row has to count arithmetic
// the device did.  At stride 1 a runtime may run a 3x3 as Winograd, which does
// a fraction of the multiplies a direct count assumes, and neither Core ML nor
// ONNX Runtime says which algorithm ran: on an M1 Pro, whose GPU peaks at 5.3
// TFLOPS, LiteRT's GPU read 12.6 that way.  The Winograd and FFT kernels
// runtimes ship need a stride of 1, so at stride 2 the direct count is what
// ran.  It costs the units built around stride 1 -- the Neural Engine reads 4.2
// here and 9.4 at stride 1 -- but that figure no runtime can show to be direct
// arithmetic either.
//
// A depthwise 3x3 is not raced: it reads far under the dense shapes (ONNX
// Runtime's CUDA provider's fp16: 234 GFLOPS against 16.8 TFLOPS), so it is
// never the peak.  The first listed is the race's first form.
constexpr Shape kShapes[] = {
    {3, 2, "conv3x3s2", "the stride-2 3x3"},
    {1, 1, "conv1x1", "the 1x1"},
};
constexpr size_t kShapeCount = 2;

// Multiplies and adds of one run.
inline double convFlops(const Shape &v, int64_t spatial)
{
  const double out = (double)(spatial / v.stride);   // the output's side
  return 2.0 * (double)kChannels * out * out * (double)kChannels * (double)(v.kernel * v.kernel);
}

// What one size's graph holds, in elements.  The feature map and the filter are
// constants; the scaled copy of the map and the result, a quarter of it at
// stride 2, are activations.  A runtime's own copies of them are its backend's
// to count (its *HeldBytes helper).
struct Elements
{
  uint64_t map = 0, filter = 0, activations = 0;
};
inline Elements elementsOf(const Shape &v, int64_t spatial)
{
  Elements n;
  n.map = (uint64_t)kChannels * (uint64_t)spatial * (uint64_t)spatial;
  n.filter = (uint64_t)kChannels * (uint64_t)kChannels * (uint64_t)(v.kernel * v.kernel);
  n.activations = n.map + n.map / (uint64_t)(v.stride * v.stride);
  return n;
}

// One size's graph, for the build guard's overrun rule (MlGraphSize).  `arith`
// is the row's id with the form's words after it.
inline MlGraphSize graphSize(const std::string &arith, const Shape &v, int64_t spatial)
{
  return mlConvSize(arith, (double)kChannels, (double)spatial, (double)v.kernel, (double)v.stride);
}

// One form's climb over feature-map sizes: its best and the map's side there
// (LadderPeak), or why it has none.
struct Climb : LadderPeak, LadderFailure
{
  double firstUs = 0.0;       // the mean run at its first size: what asking costs
  double lastRate = 0.0;      // flops per microsecond, which predicts the next size
  double prevCreateUs = 0.0;
  int rungs = 0;

  // Counts a size that ran, at `us` a run, and says whether it was work rather
  // than the cost of asking (kRaceWorkFactor).
  bool doesWork(double us)
  {
    rungs++;
    if (firstUs == 0.0)
      firstUs = us;
    return us >= kRaceWorkFactor * firstUs;
  }
};

// Drops the shape that clearly lost at a size where both did work, for a row
// whose forms are the two shapes alone.  Only a clear loser: the two are
// different programs, whose margin moves with the map, so a tie at one size
// says nothing about the next (FormRace::dropTrailing).  `who` and `at` are the
// log line's row and size.
inline void dropTrailingShape(FormRace &race, const double rate[2], const bool workBound[2], const std::string &who,
                              const std::string &at)
{
  if (!(rate[0] > 0.0 && rate[1] > 0.0 && workBound[0] && workBound[1]))
    return;
  const bool open[2] = {race.runs(false), race.runs(true)};
  race.dropTrailing(rate);
  for (int f = 0; f < 2; f++)
    if (open[f] && !race.runs(f == 1))
      XPUPEAK_VLOG("convolution[%s]: %s trails %s by %.2fx at %s, out of the race\n", who.c_str(), kShapes[f].form,
                   kShapes[1 - f].form, rate[1 - f] / rate[f], at.c_str());
}

// ── The rows ───────────────────────────────────────────────────────────────

// The test.  `unit` is what runs it ("this provider"), `closing` what the
// backend adds, "  " before it, and `axis` its word for what tells the rows
// apart.
inline logger::TestSpec convSpec(const std::string &unit, const std::string &closing, const char *axis)
{
  return {"flops",
          "2-D convolution rate on " + unit +
              " at 256 channels: a stride-2 3x3 raced against a 1x1 over feature-map size, the faster reported at "
              "its best.  Set against the matmul rows, it shows how well " +
              unit + " handles convolution." + closing,
          TestShape::Heterogeneous, axis};
}

// "512x512".
inline std::string mapSize(int64_t spatial)
{
  const std::string side = std::to_string(spatial);
  return side + "x" + side;
}

// "512x512 feature map".
inline std::string mapWords(int64_t spatial)
{
  return mapSize(spatial) + " feature map";
}

// Where a run's answer was read, for a non-finite one's reason.
inline std::string whereRead(const Shape &v, int64_t spatial)
{
  return "on a " + mapWords(spatial) + " as " + v.note;
}

// A row's sentence on which shape won and where it peaked, up to what the
// backend adds to it.
inline std::string fastestAs(const Shape &v, int64_t spatial)
{
  return "  Fastest as " + std::string(v.note) + ", at a " + mapWords(spatial);
}

} // namespace ml_conv
} // namespace xpupeak

#endif // XPUPEAK_ML_CONV_H
