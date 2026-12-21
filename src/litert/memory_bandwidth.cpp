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
// (include/common/ml_stream.h): the weight doubles from 64 MB, each rung
// times one whole invoke, and the reading is the slope of time over bytes
// once two marginal rates agree.  The cost of an invoke cancels in the
// difference: a floor graph subtracted from 8 MB on the WebGPU accelerator
// had left a 13.5 TB/s "rate".

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_session.h"

#include <common/ml_stream.h>
#include <common/reading_id.h>

#include <cstdint>
#include <string>
#include <vector>

using xpupeak::Dim; namespace dim = xpupeak::dim;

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

// The budget one rung's timed batch is sized against: the mean of a
// second's invokes, or the probe alone when one takes that long.
constexpr unsigned int kRungBudgetUs = 1000000;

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
  const LitertMeasurement m = litertMeasure(*s, warmup, kRungBudgetUs, forceIters, forced);
  if (m.meanUs <= 0.0)
  {
    t.status = m.status;
    t.reason = m.error;
    return t;
  }
  t.us = m.meanUs;
  return t;
}

// The memory gate's ceiling, for a host whose memory cannot be read: the
// 4 GB top rung as the most a held session could need.  Anywhere memory is
// known, memoryBudget()'s quarter of it is the bound.
constexpr uint64_t kBudgetCeiling = 16ull << 30;

} // namespace

int LitertPeak::runMemoryBandwidth(const LitertRuntime &rt, const litert_device_info_t &dev,
                                   benchmark_config_t &cfg)
{
  // fp16 weights on every accelerator: a half-typed graph off the GPU, and
  // on it an fp32 graph whose fp16 constants its fp16 policy holds as half.
  const LitertPlan plan = litertPlanFor(LitertFormat::Fp16, dev.accel);

  logger::TestSpec spec{"bps",
                        "Main-memory read rate through LiteRT: a matrix-vector product against "
                        "a resident fp16 weight, the shape of generating a token, timed as the "
                        "weight doubles until time over bytes is a straight line.",
                        TestShape::Heterogeneous, "operation"};
  spec.dims = {{Dim::Op, dim::Op::Read}};
  // Revision 2 (4.0.0): every rung has one reduction depth
  // (mlStreamRungShape(), ml_stream.h), where a square weight grew deeper
  // with the rungs and a runtime that threads by depth changed kernels on
  // the way up.  Core ML's CPU unit on an M1 Pro read one core's 44-51 GB/s,
  // four cores' 90 GB/s or no plateau, run to run; the GPU and the Neural
  // Engine read what they did.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  std::vector<std::string> names;
  for (const Form &f : kForms)
    names.push_back(f.name);

  // Each rung's build is bounded as a gemm chain's is: the weights are as
  // large, and an NPU compiler's time grows with them.
  const xpupeak::MlStreamBounds bounds{xpupeak::kMlMaxChainCreateUs, gpuRunCapUs(dev.deviceType, cfg)};
  const uint64_t budget = xpupeak::memoryBudget(kBudgetCeiling);
  const xpupeak::MlStreamResult r = xpupeak::mlStreamPlateau(
      names, bounds,
      [&](uint64_t bytes, size_t f, const xpupeak::MlBuildPlan &buildPlan) {
        return timeRung(rt, dev, plan, bytes, kForms[f], warmupCount, forceIters, specifiedIters, buildPlan);
      },
      [&](uint64_t bytes, size_t) {
        // The vectors are nothing beside the weight.
        int64_t K = 0, N = 0;
        xpupeak::mlStreamRungShape(bytes, 2, K, N);
        LitertHeld graph;
        graph.weights = (uint64_t)(N * K);
        graph.weightBytes = litertWeightBytes(plan, N, K);
        const uint64_t held = litertHeldBytes(plan, dev.accel, graph);
        if (held <= budget)
          return std::string();
        return "a model would hold " + std::to_string(held >> 20) + " MB of a " +
               std::to_string(budget >> 20) + " MB memory budget";
      },
      dev.displayName.c_str());

  const Dims dims{{Dim::Op, dim::Op::Read}};
  const std::string id = xpupeak::readingId(dims, {Dim::Op});
  if (r.cancelled)
    ;
  else if (r.measured)
  {
    Dims d = dims;
    d.set({Dim::Form, kForms[r.form].name});
    test.emit(id, (float)r.bps, xpupeak::mlStreamNote(r).c_str(), d);
  }
  else
    test.skip(id, r.status, r.reason,
              "Main-memory read rate of a resident weight through a matrix-vector product.", dims);

  test.end();
  return 0;
}

#endif // ENABLE_LITERT
