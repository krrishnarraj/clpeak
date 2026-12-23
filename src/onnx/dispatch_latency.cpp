#ifdef ENABLE_ONNX

// kernel-launch-latency through ONNX Runtime: what it costs to hand this
// execution provider one piece of work and wait for its answer.
//
// NPUs are reached through a runtime, a driver and often an ahead-of-time
// compiled graph, and every one of those layers charges a toll per
// submission.  That toll is why a device advertising tens of TOPS can still
// lose to a CPU on small work, and it is invisible in every throughput row
// in this backend.  It is one reading, `{op: roundtrip}`: submit, and wait
// for the result, which is what the native GPU backends' round trip times,
// so the two share a key.
//
// Two workloads stand for "one piece of work", and they race
// (xpupeak::FormRace): the smallest graph that can be expressed at all, a
// multiply over 64 values, and a 256-cube matmul -- 34 MFLOP, which any
// accelerator here finishes in well under a millisecond, so its time too is
// overhead rather than arithmetic.  Neither is always the shorter: a
// provider can take a matmul down a tuned path and an elementwise node down
// a generic one.  The row is the shorter, and `form` names it.

#include "onnx_peak.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/form_race.h>
#include <common/reading_id.h>
#include <common/units.h>

#include <chrono>
#include <cstring>
#include <vector>

namespace
{

constexpr int64_t kTrivialWidth = 64;    // smallest graph worth expressing
constexpr int64_t kSmallMatMul  = 256;   // 34 MFLOP: arithmetic is negligible

double nowUs()
{
  return std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The one-node elementwise graph lives in onnx_model as onnxTrivialMulModel
// (shared with the viability probe, which compiles the cheapest possible
// session rather than a matmul).  Y = X * K over [1, width] fp16; K is a
// full-size constant rather than a scalar on purpose -- see there.

// In whichever width the provider streams faster (onnxStreamDtype): the
// arithmetic is meant to be negligible, and on a provider without native
// fp16 kernels a fp16 matmul is not -- ONNX Runtime's CPU EP took 1.1 ms for
// this graph in fp16 on a Threadripper, twenty times its fp32 time, all of it
// arithmetic rather than the overhead the row is named for.
std::string smallMatMulModel(int64_t d, int dtype)
{
  std::string w((size_t)onnxElemBytes(dtype, d * d), '\0');
  float *f = reinterpret_cast<float *>(&w[0]);
  uint16_t *h = reinterpret_cast<uint16_t *>(&w[0]);
  uint32_t s = 0x243f6a88u;
  for (int64_t i = 0; i < d * d; i++)
  {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const float v = (float)(s >> 8) / 16777216.0f - 0.5f;
    if (dtype == ONNX_DT_FLOAT)
      f[i] = v;
    else
      h[i] = xpupeak::floatToHalf(v);
  }
  return onnxMatMulModel(d, d, d, dtype, w);
}

struct Timed
{
  double perRunUs = -1.0;
  double createUs = -1.0;   // the race's tie rule weighs it
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

Timed timeGraph(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                const std::string &model,
                const char *inName, const char *outName,
                int64_t rows, int64_t cols, int dtype,
                unsigned int warmup, bool forceIters, unsigned int forced)
{
  Timed t;

  // A trivial graph: a first build, never capped.
  OnnxSessionResult ses;
  xpupeak::MlBuild build({"kernel-launch-latency", inName,
                          std::to_string(rows) + "x" + std::to_string(cols)},
                         xpupeak::MlBuildPlan::first(0.0));
  build.run([&] {
    ses = onnxCreateSession(rt, ep, model);
    return ses.session != nullptr;
  });
  t.createUs = build.us();
  if (!ses.session)
  {
    t.error  = ses.error;
    t.status = onnxFailureStatus(ses.error);
    t.createUs = -1.0;
    return t;
  }

  const size_t es = (size_t)onnxElemBytes(dtype, 1);
  std::vector<uint8_t> in((size_t)rows * cols * es, 0);
  std::vector<uint8_t> out((size_t)rows * cols * es, 0);
  {
    const std::string half = onnxFloatScalar(0.5f, dtype);
    for (int64_t i = 0; i < rows * cols; i++)
      std::memcpy(&in[(size_t)i * es], half.data(), es);
  }

  OrtMemoryInfo *mi = nullptr;
  OrtValue *inVal = nullptr, *outVal = nullptr;
  OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                              OrtMemTypeDefault, &mi);
  const int64_t shape[2] = {rows, cols};
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, in.data(), in.size(), shape, 2,
        (ONNXTensorElementDataType)dtype, &inVal);
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, out.data(), out.size(), shape, 2,
        (ONNXTensorElementDataType)dtype, &outVal);
  if (mi) rt.api->ReleaseMemoryInfo(mi);

  auto run = [&](unsigned int n) -> double {
    const char *ins[]  = {inName};
    const char *outs[] = {outName};
    const double a = nowUs();
    for (unsigned int i = 0; i < n; i++)
    {
      OrtStatus *rs = rt.api->Run(ses.session, nullptr, ins,
                                  (const OrtValue *const *)&inVal, 1,
                                  outs, 1, &outVal);
      if (rs)
      {
        t.error = onnxStatusText(rt, rs);
        return -1.0;
      }
    }
    return (nowUs() - a) / (double)n;
  };

  if (!st && run(1 + warmup) > 0.0)
  {
    // Five runs, where every other test here probes with one: this is the
    // one measurement that *is* the per-submission overhead, a submission
    // costs microseconds, and five of them cost nothing.  Probing with one
    // would buy no time and size the batch off a single noisy sample.
    double probe = run(5);
    if (probe > 0.0)
    {
      // A trivial graph runs in microseconds, so the batch has to be large
      // or the clock itself becomes the measurement.
      unsigned int iters = pickIters(probe, 500000u, forceIters ? forced : 0,
                                     200000u);
      t.perRunUs = run(iters);
    }
  }
  if (st)
    t.error = onnxStatusText(rt, st);
  // Timed across a device loss, a form is no reading: a lost device's runs
  // can return success having done nothing, and the shortest time wins the
  // race (gemm.cpp says why).
  if (t.perRunUs > 0.0 && ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
  {
    t.perRunUs = -1.0;
    t.error = "the device was lost while this workload was timed";
  }
  if (t.perRunUs <= 0.0)
    t.status = ResultStatus::Error;

  if (inVal)  rt.api->ReleaseValue(inVal);
  if (outVal) rt.api->ReleaseValue(outVal);
  rt.api->ReleaseSession(ses.session);
  return t;
}

std::string duration(double us)
{
  const ScaledValue v = formatScaledValue(us * 1e-6, unitInfo("s"));
  return v.text + " " + v.unit;
}

} // namespace

int OnnxPeak::runDispatchLatency(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                 benchmark_config_t &cfg)
{
  (void)cfg;

  logger::TestSpec spec{"s",
      "The fixed cost of handing this provider one piece of work whose "
      "arithmetic is negligible and waiting for its answer: the shorter of a "
      "one-node graph and a small matmul.  It is why a chip rated at tens of "
      "TOPS can still lose to the host on small work.",
      TestShape::Heterogeneous, "operation"};
  // Revision 2 (4.0.0): on a CPU provider the thread that calls the runtime
  // takes the core its pool leaves it (onnx_threads.h).  On a Threadripper
  // PRO 3955WX that took small_matmul from 41-43 to 35-36 us.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  using xpupeak::Dim;
  namespace dim = xpupeak::dim;
  const Dims dims{{Dim::Op, dim::Op::Roundtrip}};
  const std::string id = xpupeak::readingId(dims, {Dim::Op});

  // The two forms, in the race's order: a tie keeps the first.
  Timed timed[2];
  timed[0] = timeGraph(rt, ep, onnxTrivialMulModel(kTrivialWidth), "X", "Y",
                       1, kTrivialWidth, ONNX_DT_FLOAT16, warmupCount,
                       forceIters, specifiedIters);
  int mmDtype = onnxStreamDtype(rt, ep);
  auto timeMatMul = [&](int dtype) {
    return timeGraph(rt, ep, smallMatMulModel(kSmallMatMul, dtype), "A", "C",
                     kSmallMatMul, kSmallMatMul, dtype, warmupCount,
                     forceIters, specifiedIters);
  };
  if (!xpupeak::cancelRequested())
    timed[1] = timeMatMul(mmDtype);
  // The streaming width is a preference, not a verdict: where neither width
  // gave the probe a reading it keeps fp16, and oneDNN's provider, which has
  // no fp16 kernels and whose fp32 product the probe's floor swallowed on a
  // Threadripper, refused the fp16 matmul.  A refused width tries the other.
  if (timed[1].perRunUs <= 0.0 && timed[1].status == ResultStatus::Unsupported &&
      !xpupeak::cancelRequested())
  {
    const int otherDtype = mmDtype == ONNX_DT_FLOAT ? ONNX_DT_FLOAT16 : ONNX_DT_FLOAT;
    Timed t = timeMatMul(otherDtype);
    if (t.perRunUs > 0.0)
    {
      XPUPEAK_VLOG("kernel-launch-latency[%s]: small_matmul in %s: %s\n", ep.displayName.c_str(),
                   mmDtype == ONNX_DT_FLOAT ? "fp32" : "fp16", timed[1].error.c_str());
      timed[1] = t;
      mmDtype = otherDtype;
    }
  }
  const char *mmWidth = mmDtype == ONNX_DT_FLOAT ? "fp32" : "fp16";
  // A race cut short has no winner: file nothing, so a resumed run measures
  // the test again.
  if (xpupeak::cancelRequested())
  {
    test.end();
    return 0;
  }

  // What each form is, as the row's description says it, and its `form`.
  const std::string what[2] = {
      "one multiply over 64 fp16 values",
      std::string("a 256-cubed ") + mmWidth + " matmul",
  };
  const char *const formName[2] = {"trivial_op", "small_matmul"};
  for (int f = 0; f < 2; f++)
    if (timed[f].perRunUs <= 0.0)
      XPUPEAK_VLOG("kernel-launch-latency[%s]: %s: %s\n", ep.displayName.c_str(),
                   formName[f], timed[f].error.c_str());

  const bool ran[2] = {timed[0].perRunUs > 0.0, timed[1].perRunUs > 0.0};
  if (!ran[0] && !ran[1])
  {
    const bool error = timed[0].status == ResultStatus::Error ||
                       timed[1].status == ResultStatus::Error;
    std::string reason = timed[0].error;
    if (timed[1].error != timed[0].error)
      reason = std::string(formName[0]) + ": " + timed[0].error + "; " + formName[1] +
               ": " + timed[1].error;
    test.skip(id, error ? ResultStatus::Error : ResultStatus::Unsupported, reason,
              "The shorter of a one-node graph and a small matmul, submitted and "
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
      ? "One multiply over 64 fp16 values, so nearly all of it is the cost of asking"
      : std::string("A 256-cubed ") + mmWidth +
            " matmul, 34 million operations, still mostly overhead on an accelerator";
  if (ran[other])
    note += "; " + what[other] + " read " + duration(timed[other].perRunUs) + ".";
  else
    note += "; " + what[other] + " did not run here.";

  Dims d = dims;
  d.set({Dim::Form, formName[win]});
  test.emit(id, (float)(timed[win].perRunUs * 1e-6), note.c_str(), d);

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
