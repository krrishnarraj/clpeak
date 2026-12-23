#ifdef ENABLE_COREML

// kernel-launch-latency through Core ML: what it costs to hand this compute
// unit one prediction and wait for its answer.
//
// A Core ML prediction goes through the framework, a driver and -- on the
// Neural Engine -- a request to a coprocessor, and every layer charges a
// toll per submission.  That toll is why a chip advertising tens of TOPS
// can lose to the CPU on small work, and no throughput row can show it.  It
// is one reading, `{op: roundtrip}`: submit, and wait for the result, which
// is what the native GPU backends' round trip times, so the two share a key.
//
// Two workloads stand for "one prediction", an elementwise multiply and a
// small matmul, and the shorter is the row, with `form` naming it.  There is
// a complication the ONNX backend's version of this test does not have:
// Core ML's planner will not send trivial work to an accelerator.  A
// 64-element multiply, a 256-cube matmul, an 8 MB matrix-vector product are
// all kept on the CPU under a cpuAndNeuralEngine configuration, and the
// compute plan says so.  So each workload climbs a ladder of sizes to the
// *smallest* the planner actually sends to this unit, and the two ladders'
// results race (xpupeak::FormRace) -- on the Neural Engine the smallest
// multiply it takes moves 8 MB each way, which a matmul the planner sends
// at 256 cubed can beat.  The row names the size it ran at.  On the CPU the
// ladders end at their first rung.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/form_race.h>
#include <common/reading_id.h>
#include <common/units.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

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

struct Timed
{
  double perRunUs = -1.0;
  double createUs = -1.0;   // the race's tie rule weighs it
  int64_t size = 0;
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

// Time one prediction of `prog`, with `inName` an fp16 input of rows x cols.
// A model the planner keeps off this unit comes back Unsupported with the
// planner's reason.
Timed timeGraph(const coreml_device_info_t &dev, const CoremlProgram &prog, const char *inName,
                int64_t rows, int64_t cols, unsigned warmup, bool forceIters, unsigned forced)
{
  Timed t;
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

std::string duration(double us)
{
  const ScaledValue v = formatScaledValue(us * 1e-6, unitInfo("s"));
  return v.text + " " + v.unit;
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

  // The two forms, in the race's order: a tie keeps the first.  Each climbs
  // to the smallest size the planner sends this unit.
  Timed timed[2];
  for (int64_t w : kTrivialWidths)
  {
    if (xpupeak::cancelRequested())
      break;
    const int64_t rows = w > kTrivialCols ? w / kTrivialCols : 1;
    const int64_t cols = w > kTrivialCols ? kTrivialCols : w;
    Timed t = timeGraph(dev, coremlTrivialModel(spec, rows, cols, salt), "x", rows, cols, warmupCount,
                        forceIters, specifiedIters);
    t.size = w;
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
    Timed t = timeGraph(dev, coremlSmallMatMulModel(spec, d), "x", d, d, warmupCount, forceIters,
                        specifiedIters);
    t.size = d;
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

  // A race cut short has no winner: file nothing, so a resumed run measures
  // the test again.
  if (xpupeak::cancelRequested())
  {
    test.end();
    return 0;
  }

  using xpupeak::Dim;
  namespace dim = xpupeak::dim;
  const Dims dims{{Dim::Op, dim::Op::Roundtrip}};
  const std::string id = xpupeak::readingId(dims, {Dim::Op});
  const char *const formName[2] = {"trivial_op", "small_matmul"};

  const bool ran[2] = {timed[0].perRunUs > 0.0, timed[1].perRunUs > 0.0};
  if (!ran[0] && !ran[1])
  {
    const bool error = timed[0].status == ResultStatus::Error ||
                       timed[1].status == ResultStatus::Error;
    test.skip(id, error ? ResultStatus::Error : ResultStatus::Unsupported,
              "no elementwise model up to 8 MB was sent to this unit: " + timed[0].error +
                  "; no matrix multiply up to 1024-cube was: " + timed[1].error,
              "The shorter of an elementwise multiply and a small fp16 matmul, at the "
              "smallest size the planner sends this unit.",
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

  // What each form ran, as the row's description says it.
  auto what = [&](int f) {
    if (f == 0)
      return "an elementwise multiply over " + mbOrValues(timed[0].size) + " values";
    const double gflop = 2.0 * (double)timed[1].size * (double)timed[1].size * (double)timed[1].size / 1.0e9;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", gflop);
    return "a " + std::to_string(timed[1].size) + "-cube fp16 matmul with a live input (" + buf + " GFLOP)";
  };

  std::string note = what(win) + ", the smallest the planner sends this unit";
  note[0] = 'A';   // "an elementwise ...", "a 256-cube ..."
  if (win == 0)
    note += timed[0].size <= kTrivialWidths[0] ? ", so nearly all of it is the cost of asking"
                                               : "; it includes moving that data in and out";
  else
    note += timed[1].size <= kMatMulDims[0] ? ", so it is still mostly overhead"
                                            : "; beyond its arithmetic, the time is submission and the input copy";
  if (ran[other])
    note += ".  The faster form here; " + what(other) + " read " + duration(timed[other].perRunUs) + ".";
  else
  {
    XPUPEAK_VLOG("kernel-launch-latency[%s]: %s: %s\n", dev.displayName.c_str(), formName[other],
                 timed[other].error.c_str());
    if (timed[other].status == ResultStatus::Unsupported)
      note += ".  No " + std::string(other == 0 ? "elementwise model up to 8 MB" : "matmul up to 1024-cube") +
              " was sent to this unit.";
    else
      note += std::string(".  The ") + (other == 0 ? "elementwise multiply" : "matmul") + " did not run here.";
  }

  Dims d = dims;
  d.set({Dim::Form, formName[win]});
  // A size the matmul's ladder sweeps for, so the row says which.
  if (win == 1)
    d.set({Dim::ProblemSize, timed[1].size});
  test.emit(id, (float)(timed[win].perRunUs * 1e-6), note.c_str(), d);

  test.end();
  return 0;
}

#endif // ENABLE_COREML
