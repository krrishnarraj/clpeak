#ifndef XPUPEAK_ML_GEMM_H
#define XPUPEAK_ML_GEMM_H

// The chain the ONNX Runtime, Core ML and LiteRT backends' gemm rows time, and
// the ladder it climbs (namespace ml_gemm): one copy, so the rows divide.
// What a ladder stops at is ml_ladder.h's.

#include <common/host_resources.h>

#include <cstdint>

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
