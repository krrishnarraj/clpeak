#ifdef ENABLE_COREML

// global-memory-bandwidth through Core ML: the rate this compute unit reads
// a resident weight out of main memory.
//
// One matrix-vector product, y = x * W, against a resident fp16 weight --
// the operation generating a token performs and the one every runtime tunes
// hardest.  W is a model constant, so it sits wherever Core ML keeps weights
// after the model loads; the vector is one row, so nothing large comes back;
// at two operations per weight the arithmetic cannot be the limit.  What is
// timed and what is reported is the rule the three ML backends share
// (include/common/ml_stream.h): the weight doubles from 64 MB, each rung
// times one whole prediction, and the reading is the slope of time over
// bytes once two marginal rates agree.  A prediction's own cost -- the
// Neural Engine's launch rows read 0.6-0.8 ms -- cancels in the difference,
// on whichever unit it was paid, where a floor graph small enough to cost
// nothing else is one the planner keeps off the Neural Engine.
//
// Under cpuAndGPU the planner has given the GPU no matrix-vector product at
// any size (M1 Pro) -- nor the fp16 block's decode, whose projections are
// the same shape -- so there the matmul forms report its refusal: a Core ML
// app decoding fp16 weights on a Mac GPU decodes on the CPU.  The 1x1
// convolution is the same product in the operator the units were first
// built for, and it races the matmul's two layouts.

#include "coreml_peak.h"
#include "coreml_bench.h"
#include "coreml_model.h"
#include "coreml_session.h"

#include <common/ml_stream.h>
#include <common/reading_id.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using xpupeak::Dim; namespace dim = xpupeak::dim;

namespace
{

// The spellings raced (ml_stream.h): the matmul with its weight in either
// order a model can store it (CoremlLayoutRace has why neither wins
// everywhere), and the 1x1 convolution, whose weight has one order.  A tie
// keeps the first listed unless a later one built twice as fast, so [out, in]
// comes first: every Core ML compiler on an M1 Pro rearranges an [in, out]
// weight into it before anything runs -- the Neural Engine's some ten times
// slower to build, the GPU's and the CPU's on the CPU, at a cost that grows
// far faster than the weight -- and then runs the [out, in] program at its
// rate.  From 2 GB the [in, out] build is a compile cliff, which ends its
// ladder there (kMlStreamCreateGrowthMax, ml_stream.h has the timings), where
// its 4 GB build would not return in an hour; a tie that kept it ended the
// row at 2 GB with no plateau.
struct Form
{
  bool conv1x1;
  bool transposed;    // matmul only: W stored [N, K], read with transpose_y
  const char *name;   // the row's `form`
};
const Form kForms[] = {
    {false, true, "fp16 matmul [out, in]"},
    {false, false, "fp16 matmul [in, out]"},
    {true, false, "fp16 conv1x1"},
};

// The [K, N] weight of `bytes` of fp16: as square as a power of two allows,
// the wider side the output -- 64 MB is 4096 x 8192, 128 MB 8192 x 8192 --
// so every rung keeps the vectors under 0.1% of the bytes.
void rungShape(uint64_t bytes, int64_t &K, int64_t &N)
{
  const uint64_t elems = bytes / 2;
  int log2 = 0;
  while ((1ull << (log2 + 1)) <= elems)
    log2++;
  K = (int64_t)1 << (log2 / 2);
  N = (int64_t)(elems / (uint64_t)K);
}

// y = x * W over x [1, K] and a resident fp16 W, in `form`.  The weights are
// uniform over +/-sqrt(3/K), so the result keeps the vector's magnitude and
// a K-deep fp16 dot product never saturates.
CoremlProgram gemvModel(int64_t K, int64_t N, const Form &form)
{
  CoremlProgram p(coremlSpecNeeded(CoremlWeight::Fp16));
  p.reserveWeights(coremlElemBytes(CML_FP16, K * N));
  const float lim = std::sqrt(3.0f / (float)K);
  if (form.conv1x1)
  {
    // The product as a 1x1 convolution over one position: x [1, K, 1, 1],
    // W [N, K, 1, 1].  `pad` is required whatever `pad_type` says.
    p.input("x", CML_FP16, {1, K, 1, 1});
    p.constTensor("W", CML_FP16, {N, K, 1, 1}, coremlFillFloats(CML_FP16, K * N, 0x243f6a88u, 2.0f * lim));
    p.op("conv",
         {{"x", "x"}, {"weight", "W"},
          {"strides", p.constInts("strides", {1, 1})},
          {"pad_type", p.constString("pad_type", "valid")},
          {"pad", p.constInts("pad", {0, 0, 0, 0})},
          {"dilations", p.constInts("dilations", {1, 1})},
          {"groups", p.constInt("groups", 1)}},
         {"y", CML_FP16, {1, N, 1, 1}});
    p.output("y", CML_FP16, {1, N, 1, 1});
    return p;
  }
  p.input("x", CML_FP16, {1, K});
  p.constTensor("W", CML_FP16, form.transposed ? CoremlDims{N, K} : CoremlDims{K, N},
                coremlFillFloats(CML_FP16, K * N, 0x243f6a88u, 2.0f * lim));
  p.op("matmul",
       {{"x", "x"}, {"y", "W"}, {"transpose_x", p.constBool("tx", false)},
        {"transpose_y", p.constBool("ty", form.transposed)}},
       {"y", CML_FP16, {1, N}});
  p.output("y", CML_FP16, {1, N});
  return p;
}

// The budget one rung's timed batch is sized against: the mean of a
// second's predictions, or the probe alone when one takes that long.
constexpr unsigned int kRungBudgetUs = 1000000;

// Build the product over `bytes` of weights in `form`, prove where it runs,
// and time one prediction.
xpupeak::MlStreamTiming timeRung(const coreml_device_info_t &dev, uint64_t bytes, const Form &form,
                                 unsigned warmup, bool forceIters, unsigned forced,
                                 const xpupeak::MlBuildPlan &plan)
{
  xpupeak::MlStreamTiming t;
  xpupeak::MlBuild build({"memory-bandwidth", form.name, xpupeak::mlStreamBytesText(bytes),
                          xpupeak::mlStreamSize(form.conv1x1 ? std::string("fp16 conv1x1")
                                                                : std::string("fp16 ") + coremlLayoutName(form.transposed),
                                                 (double)(bytes / 2))},
                         plan);
  if (xpupeak::mlStreamRefused(build, t))
    return t;
  int64_t K = 0, N = 0;
  rungShape(bytes, K, N);
  std::string err;
  const CoremlProgram prog = gemvModel(K, N, form);
  std::unique_ptr<CoremlSession> s;
  build.run([&] { return (s = CoremlSession::create(dev, prog, err)) != nullptr; });
  if (!s)
  {
    t.reason = err.empty() ? std::string("Core ML declined the model") : err;
    return t;
  }
  t.buildUs = coremlCreateUs(*s);
  if (build.overran())
    t.overran = build.reason();
  if (!s->onDevice())
  {
    t.reason = coremlOffDeviceReason(dev, *s);
    return t;
  }
  const std::vector<int64_t> xDims = form.conv1x1 ? std::vector<int64_t>{1, K, 1, 1}
                                                  : std::vector<int64_t>{1, K};
  void *x = s->bindInput("x", CML_FP16, xDims, (size_t)K * 2, err);
  if (!x)
  {
    t.status = ResultStatus::Error;
    t.reason = err;
    return t;
  }
  const uint16_t half = xpupeak::floatToHalf(0.5f);
  for (int64_t i = 0; i < K; i++)
    static_cast<uint16_t *>(x)[i] = half;
  const CoremlMeasurement m = coremlMeasure(*s, warmup, kRungBudgetUs, forceIters, forced);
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

int CoreMLPeak::runMemoryBandwidth(const coreml_device_info_t &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"bps",
                        "Main-memory read rate through Core ML: a matrix-vector product against "
                        "a resident fp16 weight, the shape of generating a token, timed as the "
                        "weight doubles until time over bytes is a straight line.",
                        TestShape::Heterogeneous, "operation"};
  spec.dims = {{Dim::Op, dim::Op::Read}};
  auto test = currentDeviceScope->beginTest(spec);

  std::vector<std::string> names;
  for (const Form &f : kForms)
    names.push_back(f.name);

  // Each rung's build is bounded as a gemm chain's is: the weights are as
  // large, and on the Neural Engine's compiler a 512 MB product builds in
  // about a minute, so Core ML's 30 s bound for its other graphs would end
  // the ladder before three rungs in a row.
  const xpupeak::MlStreamBounds bounds{xpupeak::kMlMaxChainCreateUs, gpuRunCapUs(dev.deviceType, cfg)};
  const uint64_t budget = xpupeak::memoryBudget(kBudgetCeiling);
  const xpupeak::MlStreamResult r = xpupeak::mlStreamPlateau(
      names, bounds,
      [&](uint64_t bytes, size_t f, const xpupeak::MlBuildPlan &plan) {
        return timeRung(dev, bytes, kForms[f], warmupCount, forceIters, specifiedIters, plan);
      },
      [&](uint64_t bytes, size_t) {
        // The weight is held as any constant is (coremlHeldBytes); the
        // vectors are nothing beside it.
        const uint64_t held = coremlHeldBytes(bytes, 0);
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

#endif // ENABLE_COREML
