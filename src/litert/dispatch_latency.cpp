#ifdef ENABLE_LITERT

// kernel-launch-latency through LiteRT: what it costs to hand this
// accelerator one piece of work and wait for its answer.
//
// An accelerator is reached through a runtime, a driver and on an NPU an
// ahead-of-time compiled graph, and every one of those layers charges a
// toll per submission.  That toll is why a device advertising tens of TOPS
// can still lose to a CPU on small work, and it is invisible in every
// throughput row in this backend.  It is one reading, `{op: roundtrip}`:
// submit, and wait for the result, which is what the native GPU backends'
// round trip times, so the two share a key.
//
// Two workloads stand for "one piece of work", and they race
// (xpupeak::FormRace): the smallest graph that can be expressed at all, a
// multiply over 64 values, and a 256-cube matmul -- 34 MFLOP, which any
// accelerator here finishes in well under a millisecond, so its time too is
// overhead rather than arithmetic.  Neither is always the shorter: an
// accelerator can take a matmul down a tuned kernel and an elementwise
// operator down a generic one.  The row is the shorter, and `form` names it.

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/form_race.h>
#include <common/reading_id.h>
#include <common/units.h>

#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr int64_t kTrivialWidth = 64;    // smallest graph worth expressing
constexpr int64_t kSmallMatMul = 256;    // 34 MFLOP: arithmetic is negligible
constexpr unsigned int kBudgetUs = 500000;
constexpr unsigned int kMaxIters = 20000;

struct Run
{
  double perRunUs = -1.0;
  double createUs = 0.0;   // the race's tie rule weighs it
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

Run measure(const LitertRuntime &rt, const litert_device_info_t &dev, const LitertPlan &plan,
            xpupeak_tflite::TfliteBytes &&model, const std::string &input, unsigned warmup,
            bool forceIters, unsigned forced)
{
  Run r;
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

std::string duration(double us)
{
  const ScaledValue v = formatScaledValue(us * 1e-6, unitInfo("s"));
  return v.text + " " + v.unit;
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

  using xpupeak::Dim;
  namespace dim = xpupeak::dim;
  const Dims dims{{Dim::Op, dim::Op::Roundtrip}};
  const std::string id = xpupeak::readingId(dims, {Dim::Op});

  // The two forms, in the race's order: a tie keeps the first.
  Run timed[2];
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
  // A race cut short has no winner: file nothing, so a resumed run measures
  // the test again.
  if (xpupeak::cancelRequested())
  {
    test.end();
    return 0;
  }

  // What each form is, as the row's description says it, and its `form`.
  const char *const what[2] = {"one elementwise multiply over 64 values",
                               "a 256-cubed matmul with resident operands"};
  const char *const formName[2] = {"trivial_op", "small_matmul"};
  for (int f = 0; f < 2; f++)
    if (timed[f].perRunUs <= 0.0)
      XPUPEAK_VLOG("kernel-launch-latency[%s]: %s: %s\n", dev.displayName.c_str(), formName[f],
                   timed[f].error.c_str());

  const bool ran[2] = {timed[0].perRunUs > 0.0, timed[1].perRunUs > 0.0};
  if (!ran[0] && !ran[1])
  {
    const bool error = timed[0].status == ResultStatus::Error ||
                       timed[1].status == ResultStatus::Error;
    std::string reason = timed[0].error;
    if (timed[1].error != timed[0].error)
      reason = std::string(formName[0]) + ": " + timed[0].error + "; " + formName[1] + ": " +
               timed[1].error;
    test.skip(id, error ? ResultStatus::Error : ResultStatus::Unsupported, reason,
              "The shorter of a one-operator graph and a small matmul, submitted and "
              "waited for.",
              dims);
    test.end();
    return 0;
  }

  int win = ran[0] ? 0 : 1;
  if (ran[0] && ran[1])
  {
    const double rate[2] = {1.0 / timed[0].perRunUs, 1.0 / timed[1].perRunUs};
    const double buildUs[2] = {timed[0].createUs, timed[1].createUs};
    win = xpupeak::FormRace::pick(rate, buildUs) ? 1 : 0;
  }
  const int other = 1 - win;

  std::string note = win == 0
      ? "One elementwise multiply over 64 values, the smallest graph there is: its whole "
        "time is per-inference overhead"
      : "A 256-cubed matmul with resident operands, 34 MFLOP: its time is a real kernel's "
        "setup, not arithmetic";
  if (ran[other])
    note += std::string("; ") + what[other] + " read " + duration(timed[other].perRunUs) + ".";
  else
    note += std::string("; ") + what[other] + " did not run here.";

  Dims d = dims;
  d.set({Dim::Form, formName[win]});
  test.emit(id, (float)(timed[win].perRunUs * 1e-6), note.c_str(), d);

  test.end();
  return 0;
}

#endif // ENABLE_LITERT
