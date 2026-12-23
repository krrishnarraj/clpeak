#ifndef XPUPEAK_ML_GEMM_H
#define XPUPEAK_ML_GEMM_H

// The chain the ONNX Runtime, Core ML and LiteRT backends' gemm rows time, and
// the ladder it climbs (namespace ml_gemm): one copy, so the rows divide.
// What the scout says of the first size, what predicts a size's run and its
// build, and whether a compiler folded the chain away are here too.  What a
// ladder stops at is ml_ladder.h's.

#include <common/host_resources.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_ladder.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace xpupeak
{
namespace ml_gemm
{

// The ladder doubles the layer width from kMinDim until the rate plateaus, and
// the peak is reported along with the width that produced it.
//
// Reporting a peak rather than "the rate at 4096" is what keeps this number
// comparable over time.  A fixed size has to be raised as hardware grows --
// today's largest rung will one day be too small to saturate anything -- and
// the moment it is raised, every result recorded before becomes a different
// measurement wearing the same name.  An extending search has no such horizon:
// faster hardware simply climbs further, and "the best this device can do at
// any size" means the same thing in ten years as it does now.
//
// Nor is the size chosen from a timing probe.  A probe is unstable -- the size
// comes out of a cube root and is then bucketed, so a couple of percent of
// timing noise can push the estimate across a bucket edge and change the
// answer: on an M1 Pro it made the fp16 row alternate between 5.8 and 6.2
// TFLOPS depending on nothing else.  And no single size is right anyway: fp32
// there peaks at 4096 while fp16 peaks at 2048, because different engines serve
// them.
constexpr int64_t kMinDim = 1024;
constexpr int64_t kMaxDim = 32768;

// Layers per chain.  Sixteen spreads what a dispatch costs besides its
// multiplies thin -- the reduction and the submission were 3% of a 4096-wide
// int8 chain on QNN's HTP, where they and the live pass were 48% of one
// multiply -- while a 4096-wide fp16 chain still fits the protobuf ceiling of
// an ONNX model and compiles in under a minute there.
constexpr int kChainLayers = 16;

// Width of the seed the runtime scalar scales and the chain starts from: wide
// enough for every matrix unit's tile, and 1/64 of a 4096-wide layer.
constexpr int64_t kSeedWidth = 64;

// A first rung has no rate to be predicted from, and a 1024-wide chain is 34
// GFLOP: past 1.5 s on a GPU slower than 23 GFLOPS.  So a chain this wide, an
// eighth of the work, is timed first (mlLadderScouts) and stands in for the
// rung before.  It is no rung itself: the row neither publishes it nor counts
// it toward the plateau.  A form it says is too slow for kMinDim climbs from
// kScoutDim instead.
constexpr int64_t kScoutDim = 512;

// Multiplies and adds of one run of a chain of `layers` layers `dim` wide.
inline double chainOps(int64_t dim, int layers)
{
  return 2.0 * (double)dim * (double)dim * (double)dim * layers;
}

// ── A size's run, predicted from the size before ───────────────────────────

// Which bound one run of a chain passes, at `us` a run: what a GPU may be held
// for (`capUs`, gpuRunCapUs), or what one of its multiplies may take
// (kLadderMaxPassUs).
enum class RunPast { Neither, GpuCap, PassCap };
inline RunPast runPast(double us, int layers, double capUs)
{
  if (capUs > 0.0 && us > capUs)
    return RunPast::GpuCap;
  return us / layers > kLadderMaxPassUs ? RunPast::PassCap : RunPast::Neither;
}

// The width a form climbs from once its scout ran at `rate` operations a
// microsecond: kScoutDim where that says kMinDim is too slow.
inline int64_t firstDimAfterScout(double rate, int layers, double capUs)
{
  return runPast(chainOps(kMinDim, layers) / rate, layers, capUs) == RunPast::Neither ? kMinDim : kScoutDim;
}

// Why a form has no size at all, where its scout's rate puts even the first,
// `dim`, past a bound.  `scout` and `size` are what the backend calls the two
// chains, and `per` its word for a run ("a run", "a prediction").
inline std::string noSizeReason(int64_t dim, const std::string &scout, const std::string &size, double us,
                                RunPast past, const char *per)
{
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.1f", us / 1.0e6);
  const std::string about = " about " + std::string(buf) + " s " + per + ", ";
  return (dim == kScoutDim ? scout + " took" + about
                           : "at the rate " + scout + " ran, " + size + " would take" + about) +
         (past == RunPast::GpuCap ? "longer than --max-time-ml-gpu lets one run hold a GPU -- a driver may "
                                    "reset a GPU held longer -- "
                                  : "longer than one multiply may take, ") +
         "so no size was measured";
}

// ── A size's build ─────────────────────────────────────────────────────────

// What one form's builds took, which predict its next.
struct ChainBuilds
{
  double scoutUs = 0.0;   // 0 where no scout was built
  double prevUs = 0.0, prevPrevUs = 0.0;

  void built(double us)
  {
    prevPrevUs = prevUs;
    prevUs = us;
  }

  // The compile cap, checked before paying for the build (MlBuild): each size
  // is predicted from the last two (mlPredictCreateUs; `confirming` after a
  // size that did not gain), the first from the scout's, one doubling narrower
  // or the same width, and with neither it is a first build.
  MlBuildPlan plan(int64_t dim, bool confirming) const
  {
    if (prevUs > 0.0)
      return MlBuildPlan::doubling(prevUs, prevPrevUs, confirming, kMlMaxChainCreateUs);
    return MlBuildPlan::predicted(dim == kScoutDim ? scoutUs : mlPredictCreateUs(scoutUs, 0.0, false),
                                  kMlMaxChainCreateUs);
  }
};

// ── A chain folded away ────────────────────────────────────────────────────

// A rung has to do at least this much work, as a share of what the runtime
// charges to accept the submission, before it counts as having computed
// anything: a compiler that folds a multiply of constants leaves a graph that
// takes no longer than an empty one.  The two populations are far apart: across
// an RTX 5060 on DirectML, CUDA and TensorRT under three ONNX Runtimes, the
// most dispatch-bound *real* rung is Windows TensorRT's nvfp4 at 1024, which
// does 43% of its submission cost, while every folded rung measured does under
// 4% or comes out negative.  0.15 sits in that gap with room on both sides --
// room the threshold needs, because the charge is estimated from a tiny multiply
// whose graph carries a small reduction, which slightly overstates it.
constexpr double kFoldWorkFloor = 0.15;

// Whether a ladder's timings are those of multiplies, or of a graph a compiler
// folded them out of, which leaves a dispatch and a reduction over D elements:
// its time barely moves while the work grows 8x.  QNN read ~170 us at both 1024
// and 2048.
struct FoldCheck
{
  double firstUs = 0.0, lastUs = 0.0;
  int64_t firstDim = 0, lastDim = 0;
  double prevUs = 0.0;   // the last size that passed
  int64_t prevDim = 0;

  // Takes a size's mean run.  Two questions, and the first needs only one
  // rung.  A rung whose work disappears into the cost of submitting it
  // computed nothing: DirectML spent 153.6 us on a 1024-cube it charges 156 us
  // merely to accept.  Catching it here rather than by comparing rungs is what
  // lets a provider whose compile budget affords a single size still be
  // judged.  And then: did the work grow with the size?  Eight times the
  // arithmetic has to cost at least twice the time however much the rate
  // improves -- a folded graph's residue is the reduction, which grows with D
  // rather than D cubed.
  //
  // Both are asked of the *work*: the time left once `chargeUs` is taken off,
  // what the runtime charges per submission, 0 where it is not known.  Raw
  // times will not do.  Windows TensorRT charges 114 us to accept anything, so
  // its nvfp4 rungs read 163.5 and 325.9 us: 1.99x, a hair under the 2x a raw
  // test demands, and the row was refused as folded on a card that measures 215
  // TFLOPS there.  Net of dispatch those rungs are 49.5 and 211.9 us -- 4.3x
  // for 8x the work, exactly the climb of a provider approaching its peak.  A
  // rate test is worse still for the same reason.
  enum class Says { Multiplied, ComputedNothing, WorkFlat };
  Says take(int64_t dim, double us, double chargeUs)
  {
    if (firstUs == 0.0)
    {
      firstUs = us;
      firstDim = dim;
    }
    lastUs = us;
    lastDim = dim;
    const double work = us - chargeUs, prevWork = prevUs - chargeUs;
    if (chargeUs > 0.0 && work < kFoldWorkFloor * chargeUs)
      return Says::ComputedNothing;
    if (prevUs > 0.0 && dim == prevDim * 2 && prevWork > 0.0 && work < prevWork * 2.0)
      return Says::WorkFlat;
    prevUs = us;
    prevDim = dim;
    return Says::Multiplied;
  }

  // The backstop, over the whole ladder: real work grows with the cube of the
  // size -- 64x across a 1024-to-8192 ladder -- so anything close to flat means
  // nothing was computed.  The tolerance has to clear what a legitimately
  // improving rate does to the time: TensorRT's int8 improves 9.4x between 1024
  // and 16384, so its time grows 433x where the work grew 4096x, and a factor
  // of 8 once threw away a correct 124 TOPS reading.  A rate improving 64x
  // across one ladder has never been observed.
  bool ladderFlat() const
  {
    double expectedGrowth = 1.0;
    for (int64_t d = firstDim; d > 0 && d < lastDim; d *= 2)
      expectedGrowth *= 8.0; // each doubling is 8x work
    return firstUs > 0.0 && lastDim > firstDim && lastUs < firstUs * expectedGrowth / 64.0;
  }
};

// ── What a size may hold ───────────────────────────────────────────────────

// Everything a rung holds at once -- the operands and every layer's output, by
// the backend's *HeldBytes helper -- capped at a quarter of physical memory (a
// fixed ceiling would be a crash on a phone and a needless limit on a
// workstation) and at 8 GB, which still admits the 8192-wide integer and 4-bit
// chains CPUs peak at and an 8192-wide fp16 one, for a GPU that runs it inside
// --max-time-ml-gpu.  On a Threadripper's CPU provider the 4096-wide fp32
// chain, 1 GB of weights, peaked 3.2 GB above them, and a count of the operands
// alone admitted it on the 15.8 GB phone the same rung through LiteRT had
// killed.
inline uint64_t maxRungBytes() { return memoryBudget(8ull << 30); }

} // namespace ml_gemm
} // namespace xpupeak

#endif // XPUPEAK_ML_GEMM_H
