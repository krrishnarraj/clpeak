#ifdef ENABLE_LITERT

// kernel-launch-latency through LiteRT: what it costs to hand this
// accelerator one piece of work and wait for its answer.  What is measured,
// and why two workloads race for it, is include/common/ml/ml_launch.h.

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml/ml_launch.h>

#include <string>
#include <utility>

namespace
{

constexpr int64_t kTrivialWidth = 64;    // smallest graph worth expressing
constexpr int64_t kSmallMatMul = 256;    // 34 MFLOP: arithmetic is negligible
constexpr unsigned int kBudgetUs = 500000;
constexpr unsigned int kMaxIters = 20000;

xpupeak::MlLaunchForm measure(const LitertRuntime &rt, const litert_device_info_t &dev, const LitertPlan &plan,
                              xpupeak_tflite::TfliteBytes &&model, const std::string &input, unsigned warmup,
                              bool forceIters, unsigned forced)
{
  xpupeak::MlLaunchForm r;
  std::string err;
  // A trivial graph: a first build, never capped.
  xpupeak::MlBuild build({"kernel-launch-latency", input, "trivial"}, xpupeak::MlBuildPlan::first(0.0));
  std::unique_ptr<LitertSession> s;
  build.run(
      [&] { return (s = LitertSession::create(rt, dev, std::move(model), litertConfigFor(plan), err)) != nullptr; });
  if (!s)
  {
    r.error = err;
    r.status = ResultStatus::Unsupported;
    return r;
  }
  r.createUs = s->createUs;
  if (!s->onDevice())
  {
    r.error = s->offDevice();
    r.status = ResultStatus::Unsupported;
    return r;
  }
  if (!s->writeInput(0, input.data(), input.size(), err))
  {
    r.error = err;
    r.status = ResultStatus::Error;
    return r;
  }
  // Waited for one at a time: the toll is per piece of work handed over
  // and taken back, not per submission into a queue.
  auto m = litertMeasure(*s, warmup, kBudgetUs, forceIters, forced, kMaxIters, true);
  if (m.meanUs <= 0.0)
  {
    r.error = m.error;
    r.status = m.status;
    return r;
  }
  r.perRunUs = m.meanUs;
  return r;
}

} // namespace

int LitertPeak::runDispatchLatency(const LitertRuntime &rt, const litert_device_info_t &dev,
                                   benchmark_config_t &cfg)
{
  (void)cfg;
  const LitertPlan plan = litertPlanFor(LitertFormat::Fp32, dev.accel);

  auto test = currentDeviceScope->beginTest(
      {"s",
       "The fixed cost of handing this accelerator one piece of work whose "
       "arithmetic is negligible and waiting for its answer: the shorter of a "
       "one-operator graph and a small matmul.  It is why a chip rated at tens "
       "of TOPS can still lose to the host on small work.",
       TestShape::Heterogeneous, "operation"});

  xpupeak::MlLaunchForm timed[2];
  {
    std::string trivialIn;
    for (int64_t i = 0; i < kTrivialWidth; i++)
      trivialIn += litertScalarBytes(plan.act, 0.5f);
    timed[0] = measure(rt, dev, plan, litertTrivialModel(plan, kTrivialWidth), trivialIn, warmupCount,
                       forceIters, specifiedIters);
  }
  if (!xpupeak::cancelRequested())
  {
    const std::string scalar = litertScalarBytes(plan.act, 1.0009765625f);
    timed[1] = measure(rt, dev, plan, litertMatMulModel(plan, kSmallMatMul, kSmallMatMul, kSmallMatMul),
                       scalar, warmupCount, forceIters, specifiedIters);
  }
  timed[0].won = "One elementwise multiply over 64 values, the smallest graph there is: its whole "
                 "time is per-inference overhead";
  timed[0].lost = "; one elementwise multiply over 64 values";
  timed[1].won = "A 256-cubed matmul with resident operands, 34 MFLOP: its time is a real kernel's "
                 "setup, not arithmetic";
  timed[1].lost = "; a 256-cubed matmul with resident operands";
  for (xpupeak::MlLaunchForm &t : timed)
    t.absent = t.lost + " did not run here.";
  xpupeak::mlLaunchRow(test, timed, xpupeak::mlLaunchReason(timed),
                       "The shorter of a one-operator graph and a small matmul, submitted and "
                       "waited for.",
                       dev.displayName.c_str());
  return 0;
}

#endif // ENABLE_LITERT
