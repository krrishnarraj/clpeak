#ifdef ENABLE_LITERT

// global-memory-bandwidth through LiteRT: the rate this accelerator reads a
// resident weight out of main memory.
//
// One matrix-vector product, y = x * W, against a resident fp16 weight --
// the operation generating a token performs and the one every runtime tunes
// hardest.  W is a model constant, so it sits wherever the accelerator keeps
// weights after the model compiles (XNNPACK's packed copy, the GPU's
// buffer); the vector is one row, so nothing large comes back; at two
// operations per weight the arithmetic cannot be the limit.  What is timed
// and what is reported is the rule the three ML backends share
// (include/common/ml/ml_stream.h): the weight doubles from 64 MB, each rung
// times one whole invoke, and the reading is the slope of time over bytes
// once two marginal rates agree.  The cost of an invoke cancels in the
// difference: a floor graph subtracted from 8 MB on the WebGPU accelerator
// had left a 13.5 TB/s "rate".

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml/ml_stream.h>

#include <cstdint>
#include <string>
#include <vector>

namespace
{

// The spellings raced (ml_stream.h): the product as a FULLY_CONNECTED, and
// as a 1x1 CONV_2D over one position -- the same multiply-accumulates in the
// operator NPU compilers were first built for, as gemm's race has it.  A tie
// keeps the first listed, the decode shape.
struct Form
{
  bool conv1x1;
  const char *name;   // the row's `form`
};
const Form kForms[] = {
    {false, "fp16 matmul"},
    {true, "fp16 conv1x1"},
};

// Build the product over `bytes` of weights in `form`, prove where it runs,
// and time one invoke.
xpupeak::MlStreamTiming timeRung(const LitertRuntime &rt, const litert_device_info_t &dev,
                                 const LitertPlan &plan, uint64_t bytes, const Form &form,
                                 unsigned warmup, bool forceIters, unsigned forced,
                                 const xpupeak::MlBuildPlan &buildPlan)
{
  xpupeak::MlStreamTiming t;
  xpupeak::MlBuild build({"memory-bandwidth", form.name, xpupeak::mlStreamBytesText(bytes),
                          xpupeak::mlStreamSize(form.conv1x1 ? "fp16 conv1x1" : "fp16", (double)(bytes / 2))},
                         buildPlan);
  if (xpupeak::mlStreamRefused(build, t))
    return t;
  int64_t K = 0, N = 0;
  xpupeak::mlStreamRungShape(bytes, 2, K, N);
  std::string err;
  auto model = form.conv1x1 ? litertPlainMatMulModel(plan, 1, K, N, nullptr, 0x243f6a88u, true)
                            : litertGemvModel(plan, K, N, 0x243f6a88u);
  std::unique_ptr<LitertSession> s;
  build.run(
      [&] { return (s = LitertSession::create(rt, dev, std::move(model), litertConfigFor(plan), err)) != nullptr; });
  if (!s)
  {
    t.reason = err.empty() ? std::string("LiteRT declined the model") : err;
    return t;
  }
  t.buildUs = s->createUs;
  if (build.overran())
    t.overran = build.reason();
  if (!s->onDevice())
  {
    t.reason = s->offDevice();
    return t;
  }
  // The vector is 0.5 throughout; the result is not read.
  std::string x;
  for (int64_t i = 0; i < K; i++)
    x += litertScalarBytes(plan.act, 0.5f);
  if (!s->writeInput(0, x.data(), x.size(), err))
  {
    t.status = ResultStatus::Error;
    t.reason = err;
    return t;
  }
  const LitertMeasurement m = litertMeasure(*s, warmup, xpupeak::kMlStreamRungBudgetUs, forceIters, forced);
  if (m.meanUs <= 0.0)
  {
    t.status = m.status;
    t.reason = m.error;
    return t;
  }
  t.us = m.meanUs;
  return t;
}

} // namespace

int LitertPeak::runMemoryBandwidth(const LitertRuntime &rt, const litert_device_info_t &dev,
                                   benchmark_config_t &cfg)
{
  // fp16 weights on every accelerator: a half-typed graph off the GPU, and
  // on it an fp32 graph whose fp16 constants its fp16 policy holds as half.
  const LitertPlan plan = litertPlanFor(LitertFormat::Fp16, dev.accel);

  auto test = currentDeviceScope->beginTest(xpupeak::mlStreamSpec("LiteRT", "fp16 weight"));

  std::vector<std::string> names;
  for (const Form &f : kForms)
    names.push_back(f.name);

  // Each rung's build is bounded as a gemm chain's is: the weights are as
  // large, and an NPU compiler's time grows with them.
  xpupeak::mlStreamRow(
      test, names, {xpupeak::kMlMaxChainCreateUs, gpuRunCapUs(dev.deviceType, cfg)},
      [&](uint64_t bytes, size_t f, const xpupeak::MlBuildPlan &buildPlan) {
        return timeRung(rt, dev, plan, bytes, kForms[f], warmupCount, forceIters, specifiedIters, buildPlan);
      },
      [&](uint64_t bytes, size_t) {
        int64_t K = 0, N = 0;
        xpupeak::mlStreamRungShape(bytes, 2, K, N);
        LitertHeld graph;
        graph.weights = (uint64_t)(N * K);
        graph.weightBytes = litertWeightBytes(plan, N, K);
        return xpupeak::mlStreamOverBudget("a model", litertHeldBytes(plan, dev.accel, graph));
      },
      dev.displayName.c_str());
  return 0;
}

#endif // ENABLE_LITERT
