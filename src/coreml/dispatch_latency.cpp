#ifdef ENABLE_COREML

// kernel-launch-latency through Core ML: what it costs to hand this compute
// unit one prediction and wait for its answer.  What is measured, and why two
// workloads race for it, is include/common/ml/ml_launch.h.
//
// There is a complication the ONNX and LiteRT backends' versions of this test
// do not have: Core ML's planner will not send trivial work to an
// accelerator.  A 64-element multiply, a 256-cube matmul, an 8 MB
// matrix-vector product are all kept on the CPU under a cpuAndNeuralEngine
// configuration, and the compute plan says so.  So each workload climbs a
// ladder of sizes to the *smallest* the planner actually sends to this unit,
// and the two ladders' results race -- on the Neural Engine the smallest
// multiply it takes moves 8 MB each way, which a matmul the planner sends at
// 256 cubed can beat.  The row names the size it ran at.  On the CPU the
// ladders end at their first rung.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/ml/ml_launch.h>

#include <cstdio>
#include <memory>
#include <random>
#include <string>

namespace
{

// Elementwise sizes: 64 values up to 4M (8 MB of fp16), as [rows, 4096]
// once they are wide enough -- the Neural Engine's compiler refuses a
// single four-million-wide row outright, while an 8 MB [1024, 4096] tensor
// is the smallest elementwise model the planner sends it.
const int64_t kTrivialWidths[] = {64, 4096, 262144, 4194304};
constexpr int64_t kTrivialCols = 4096;
// Square matmuls with a live input, 33 MFLOP up to 2 GFLOP.
const int64_t kMatMulDims[] = {256, 512, 1024};

// Time one prediction of `prog`, with `inName` an fp16 input of rows x cols.
// A model the planner keeps off this unit comes back Unsupported with the
// planner's reason.
xpupeak::MlLaunchForm timeGraph(const coreml_device_info_t &dev, const CoremlProgram &prog, const char *inName,
                                int64_t rows, int64_t cols, unsigned warmup, bool forceIters, unsigned forced)
{
  xpupeak::MlLaunchForm t;
  std::string err;
  // A trivial graph: a first build, never capped.
  xpupeak::MlBuild build({"kernel-launch-latency", inName, std::to_string(rows) + "x" + std::to_string(cols)},
                         xpupeak::MlBuildPlan::first(0.0));
  std::unique_ptr<CoremlSession> s;
  build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!s)
  {
    t.error = err;
    t.status = ResultStatus::Unsupported;
    return t;
  }
  t.createUs = s->compileUs + s->loadUs;   // the plan is this backend's own bookkeeping
  if (!s->onDevice())
  {
    t.error = coremlOffDeviceReason(dev, *s);
    t.status = ResultStatus::Unsupported;
    return t;
  }
  void *x = s->bindInput(inName, CML_FP16, {rows, cols}, (size_t)rows * cols * 2, err);
  if (!x)
  {
    t.error = err;
    t.status = ResultStatus::Error;
    return t;
  }
  {
    const uint16_t half = xpupeak::floatToHalf(0.5f);
    uint16_t *p = static_cast<uint16_t *>(x);
    for (int64_t i = 0; i < rows * cols; i++)
      p[i] = half;
  }
  if (s->timeRuns(1 + warmup, err) < 0.0)
  {
    t.error = err;
    t.status = ResultStatus::Error;
    return t;
  }
  // Five runs, where every other test probes with one: this is the one
  // measurement that *is* the per-submission overhead, and five of them
  // cost nothing.
  const double probe = s->timeRuns(5, err);
  if (probe <= 0.0)
  {
    t.error = err;
    t.status = ResultStatus::Error;
    return t;
  }
  const unsigned iters = pickIters(probe, 500000u, forceIters ? forced : 0, 200000u);
  t.perRunUs = s->timeRuns(iters, err);
  if (t.perRunUs <= 0.0)
  {
    t.error = err;
    t.status = ResultStatus::Error;
  }
  return t;
}

std::string mbOrValues(int64_t width)
{
  if (width >= (1 << 20))
    return std::to_string(width >> 19) + " MB of";
  return std::to_string(width);
}

} // namespace

int CoreMLPeak::runDispatchLatency(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  (void)cfg;
  const int spec = coremlSpecVersion();
  // Salted per process, so that Core ML's cache of compiled programs cannot
  // hand back a previous run's work and make the build time the race's tie
  // rule weighs a cache hit.
  const uint32_t salt = (uint32_t)std::random_device{}();

  // Each form climbs to the smallest size the planner sends this unit.
  xpupeak::MlLaunchForm timed[2];
  int64_t size[2] = {0, 0};
  for (int64_t w : kTrivialWidths)
  {
    if (xpupeak::cancelRequested())
      break;
    const int64_t rows = w > kTrivialCols ? w / kTrivialCols : 1;
    const int64_t cols = w > kTrivialCols ? kTrivialCols : w;
    const xpupeak::MlLaunchForm t = timeGraph(dev, coremlTrivialModel(spec, rows, cols, salt), "x", rows, cols,
                                              warmupCount, forceIters, specifiedIters);
    size[0] = w;
    timed[0] = t;
    if (t.perRunUs > 0.0 || t.status != ResultStatus::Unsupported)
      break;
    XPUPEAK_VLOG("kernel-launch-latency[%s]: %lld-wide multiply: %s\n", dev.displayName.c_str(), (long long)w,
                 t.error.c_str());
  }
  for (int64_t d : kMatMulDims)
  {
    if (xpupeak::cancelRequested())
      break;
    const xpupeak::MlLaunchForm t = timeGraph(dev, coremlSmallMatMulModel(spec, d), "x", d, d, warmupCount,
                                              forceIters, specifiedIters);
    size[1] = d;
    timed[1] = t;
    if (t.perRunUs > 0.0 || t.status != ResultStatus::Unsupported)
      break;
    XPUPEAK_VLOG("kernel-launch-latency[%s]: %lld-cube matmul: %s\n", dev.displayName.c_str(), (long long)d,
                 t.error.c_str());
  }

  auto test = currentDeviceScope->beginTest(
      {"s",
       "The fixed cost of handing this compute unit one prediction and waiting "
       "for its answer: the shorter of an elementwise multiply and a small "
       "matmul, each at the smallest size Core ML will send this unit, which "
       "the row names.  It is why a chip rated at tens of TOPS can still lose "
       "to the host on small work.",
       TestShape::Heterogeneous, "operation"});

  // Each form as the row words it: what it ran, then what its time holds.
  char gflop[32];
  std::snprintf(gflop, sizeof gflop, "%.2f", 2.0 * (double)size[1] * (double)size[1] * (double)size[1] / 1.0e9);
  const std::string what[2] = {"an elementwise multiply over " + mbOrValues(size[0]) + " values",
                               "a " + std::to_string(size[1]) + "-cube fp16 matmul with a live input (" + gflop +
                                   " GFLOP)"};
  const char *const holds[2] = {size[0] <= kTrivialWidths[0] ? ", so nearly all of it is the cost of asking"
                                                             : "; it includes moving that data in and out",
                                size[1] <= kMatMulDims[0]
                                    ? ", so it is still mostly overhead"
                                    : "; beyond its arithmetic, the time is submission and the input copy"};
  const char *const largest[2] = {"elementwise model up to 8 MB", "matmul up to 1024-cube"};
  const char *const name[2] = {"elementwise multiply", "matmul"};
  for (int f = 0; f < 2; f++)
  {
    timed[f].won = what[f] + ", the smallest the planner sends this unit" + holds[f];
    timed[f].won[0] = 'A';
    timed[f].lost = ".  The faster form here; " + what[f];
    timed[f].absent = timed[f].status == ResultStatus::Unsupported
                          ? ".  No " + std::string(largest[f]) + " was sent to this unit."
                          : ".  The " + std::string(name[f]) + " did not run here.";
  }
  timed[1].problemSize = size[1];   // the matmul's ladder sweeps for it, so the row says which
  xpupeak::mlLaunchRow(test, timed,
                       "no elementwise model up to 8 MB was sent to this unit: " + timed[0].error +
                           "; no matrix multiply up to 1024-cube was: " + timed[1].error,
                       "The shorter of an elementwise multiply and a small fp16 matmul, at the "
                       "smallest size the planner sends this unit.",
                       dev.displayName.c_str());
  return 0;
}

#endif // ENABLE_COREML
