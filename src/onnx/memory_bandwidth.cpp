#ifdef ENABLE_ONNX

// global-memory-bandwidth through ONNX Runtime: the rate this provider
// reads a resident weight out of main memory.
//
// The probe is one matrix-vector product, y = x * W, against a weight held
// as an initializer -- the shape of generating a token.  W being a constant
// means it sits wherever the provider keeps weights after session creation,
// so this measures the provider's read path and not the host handing a
// buffer over; the vector is one row, so nothing large comes back; and at
// two operations per weight the arithmetic cannot be the limit.  One product
// per run, deliberately: the Apple Neural Engine refuses a chained program
// (ANEProgramProcessRequestDirect fails) while running the single product.
//
// What is timed and what is reported is the rule the three ML backends share
// (include/common/ml_stream.h): the weight doubles from 64 MB, each rung
// times one whole run, and the reading is the slope of time over bytes once
// two marginal rates agree.  The cost of asking -- an RTX 5060 charges
// ~17 us a submission, half of what 8 MB takes to move -- cancels in the
// difference, so no floor graph is subtracted.
//
// It has to be a matmul rather than something simpler.  An elementwise-plus-
// reduction graph measures the reduction: on an M1 Pro it read ~22 GB/s
// against a machine that does roughly ten times that, because reductions are
// not what any provider optimises.  A GEMV is the operation every provider
// tunes hard.

#include "onnx_peak.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/ml_stream.h>
#include <common/reading_id.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using xpupeak::Dim; namespace dim = xpupeak::dim;

namespace
{

// The spellings raced (ml_stream.h).  The element width is one: a provider
// with no native fp16 kernel for the product converts every fp16 tensor on
// the way in and would report the conversion under this heading -- ONNX
// Runtime's CPU EP read a flat 2 GB/s on a Threadripper whose fp32 decode
// row streams 38.  The operator is the other: a compiler built for
// convolutions can run the product faster as a 1x1 Conv, as gemm's int8
// race finds.  Listed in the order a tie keeps them, the decode shape first.
struct Form
{
  int dtype;
  bool conv1x1;
  const char *name;   // the row's `form`
};
const Form kForms[] = {
    {ONNX_DT_FLOAT16, false, "fp16 matmul"},
    {ONNX_DT_FLOAT16, true, "fp16 conv1x1"},
    {ONNX_DT_FLOAT, false, "fp32 matmul"},
    {ONNX_DT_FLOAT, true, "fp32 conv1x1"},
};

// The [K, N] weight of `bytes` in `dtype`: as square as a power of two
// allows, the wider side the output -- 64 MB of fp16 is 4096 x 8192, 128 MB
// 8192 x 8192 -- so every rung keeps the vectors under 0.1% of the bytes.
void rungShape(uint64_t bytes, int dtype, int64_t &K, int64_t &N)
{
  const uint64_t elems = bytes / (uint64_t)onnxElemBytes(dtype, 1);
  int log2 = 0;
  while ((1ull << (log2 + 1)) <= elems)
    log2++;
  K = (int64_t)1 << (log2 / 2);
  N = (int64_t)(elems / (uint64_t)K);
}

// W's bytes: uniform over +/-sqrt(3/K), so the result keeps the vector's
// magnitude and a K-deep fp16 dot product never saturates.
std::string weightBytes(int64_t K, int64_t N, int dtype)
{
  std::string w((size_t)onnxElemBytes(dtype, K * N), '\0');
  const float lim = std::sqrt(3.0f / (float)K);
  float *f = reinterpret_cast<float *>(&w[0]);
  uint16_t *h = reinterpret_cast<uint16_t *>(&w[0]);
  uint32_t s = 0x243f6a88u;
  for (int64_t i = 0; i < K * N; i++)
  {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const float v = ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f * lim;
    if (dtype == ONNX_DT_FLOAT)
      f[i] = v;
    else
      h[i] = xpupeak::floatToHalf(v);
  }
  return w;
}

// The budget one run is sized against: the mean of a second's runs, or the
// probe alone when one run takes that long.
constexpr unsigned int kRungBudgetUs = 1000000;

// Build the product over `bytes` of weights in `form`, and time one run.
xpupeak::MlStreamTiming timeRung(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                 uint64_t bytes, const Form &form, unsigned int warmup,
                                 bool forceIters, unsigned int forced,
                                 const xpupeak::MlBuildPlan &plan)
{
  xpupeak::MlStreamTiming t;
  const std::string arith = std::string(form.dtype == ONNX_DT_FLOAT ? "fp32" : "fp16") +
                            (form.conv1x1 ? " conv1x1" : "");
  xpupeak::MlBuild build({"memory-bandwidth", form.name, xpupeak::mlStreamBytesText(bytes),
                          xpupeak::mlStreamSize(arith, (double)(bytes / (uint64_t)onnxElemBytes(form.dtype, 1)))},
                         plan);
  if (xpupeak::mlStreamRefused(build, t))
    return t;
  if (onnxDeviceLost())
  {
    t.status = ResultStatus::Error;
    t.reason = "the device was lost";
    return t;
  }
  int64_t K = 0, N = 0;
  rungShape(bytes, form.dtype, K, N);
  const size_t es = (size_t)onnxElemBytes(form.dtype, 1);

  OrtSession *session = nullptr;
  {
    std::string model = onnxMatMulModel(1, K, N, form.dtype, weightBytes(K, N, form.dtype),
                                        form.conv1x1);
    OnnxSessionResult ses;
    build.run([&] {
      ses = onnxCreateSession(rt, ep, model);
      return ses.session != nullptr;
    });
    t.buildUs = build.us();
    if (build.overran())
      t.overran = build.reason();
    if (!ses.session)
    {
      t.reason = ses.error.empty() ? std::string("the provider declined the graph") : ses.error;
      // A refused placement is about size, never the format: Unsupported,
      // which the ladder climbs past below its first timed rung.
      t.status = ses.offDevice ? ResultStatus::Unsupported : onnxFailureStatus(t.reason);
      return t;
    }
    session = ses.session;
  }

  // The vector is 0.5 throughout; the result is not read.
  std::vector<uint8_t> xBuf((size_t)K * es), yBuf((size_t)N * es);
  {
    const std::string half = onnxFloatScalar(0.5f, form.dtype);
    for (int64_t i = 0; i < K; i++)
      std::memcpy(&xBuf[(size_t)i * es], half.data(), es);
  }
  const std::vector<int64_t> inShape = form.conv1x1 ? std::vector<int64_t>{1, K, 1, 1}
                                                    : std::vector<int64_t>{1, K};
  const std::vector<int64_t> outShape = form.conv1x1 ? std::vector<int64_t>{1, N, 1, 1}
                                                     : std::vector<int64_t>{1, N};
  OrtMemoryInfo *mi = nullptr;
  OrtValue *inVal = nullptr, *outVal = nullptr;
  OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &mi);
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(mi, xBuf.data(), xBuf.size(), inShape.data(),
                                                inShape.size(), (ONNXTensorElementDataType)form.dtype,
                                                &inVal);
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(mi, yBuf.data(), yBuf.size(), outShape.data(),
                                                outShape.size(), (ONNXTensorElementDataType)form.dtype,
                                                &outVal);
  if (mi)
    rt.api->ReleaseMemoryInfo(mi);

  std::string runError;
  auto run = [&](unsigned int n) -> double {
    static const char *ins[] = {"A"};
    static const char *outs[] = {"C"};
    const auto a = std::chrono::steady_clock::now();
    for (unsigned int i = 0; i < n; i++)
    {
      OrtStatus *rs = rt.api->Run(session, nullptr, ins, (const OrtValue *const *)&inVal, 1,
                                  outs, 1, &outVal);
      if (rs)
      {
        runError = onnxStatusText(rt, rs);
        return -1.0;
      }
    }
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() /
           (double)n;
  };

  if (st)
    runError = onnxStatusText(rt, st);
  else
  {
    const double probe = warmAndProbe(run, warmup);
    if (probe > 0.0)
    {
      const unsigned int iters = pickIters(probe, kRungBudgetUs, forceIters ? forced : 0,
                                           xpupeak::kMlMaxIters);
      // When the budget affords one run, the probe already is the measurement.
      t.us = (iters > 1) ? run(iters) : probe;
    }
  }
  if (t.us <= 0.0)
  {
    t.status = ResultStatus::Error;
    t.reason = runError.empty() ? std::string("the run failed") : runError;
  }

  if (inVal)
    rt.api->ReleaseValue(inVal);
  if (outVal)
    rt.api->ReleaseValue(outVal);
  rt.api->ReleaseSession(session);
  return t;
}

// The memory gate's ceiling, for a host whose memory cannot be read: the
// 4 GB top rung as the most a held session could need.  Anywhere memory is
// known, memoryBudget()'s quarter of it is the bound.
constexpr uint64_t kBudgetCeiling = 16ull << 30;

} // namespace

int OnnxPeak::runMemoryBandwidth(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                 benchmark_config_t &cfg)
{
  logger::TestSpec spec{"bps",
                        "Main-memory read rate through the provider: a matrix-vector product "
                        "against a resident weight, the shape of generating a token, timed as "
                        "the weight doubles until time over bytes is a straight line.",
                        TestShape::Heterogeneous, "operation"};
  spec.dims = {{Dim::Op, dim::Op::Read}};
  auto test = currentDeviceScope->beginTest(spec);

  // fp32 is no candidate where the provider holds it at half width
  // (onnxFp32Narrowed): there it would win every rung by moving half the
  // bytes it is credited with.
  const bool fp32Narrowed = onnxFp32Narrowed(rt, ep);
  std::vector<Form> forms;
  std::vector<std::string> names;
  for (const Form &f : kForms)
  {
    if (f.dtype == ONNX_DT_FLOAT && fp32Narrowed)
      continue;
    forms.push_back(f);
    names.push_back(f.name);
  }
  if (fp32Narrowed)
    XPUPEAK_VLOG("memory-bandwidth[%s]: fp32 is held at half width here; racing fp16 only\n",
                 ep.providerKey.c_str());

  const xpupeak::MlStreamBounds bounds{kOnnxMaxCreateUs, gpuRunCapUs(ep.deviceType, cfg)};
  const uint64_t budget = xpupeak::memoryBudget(kBudgetCeiling);
  const xpupeak::MlStreamResult r = xpupeak::mlStreamPlateau(
      names, bounds,
      [&](uint64_t bytes, size_t f, const xpupeak::MlBuildPlan &plan) {
        return timeRung(rt, ep, bytes, forms[f], warmupCount, forceIters, specifiedIters, plan);
      },
      [&](uint64_t bytes, size_t) {
        // The weight is held as any constant is (onnxHeldBytes); the
        // vectors are nothing beside it.
        const uint64_t held = onnxHeldBytes(ep, bytes, 0);
        if (held <= budget)
          return std::string();
        return "a session would hold " + std::to_string(held >> 20) + " MB of a " +
               std::to_string(budget >> 20) + " MB memory budget";
      },
      ep.providerKey.c_str());

  const Dims dims{{Dim::Op, dim::Op::Read}};
  const std::string id = xpupeak::readingId(dims, {Dim::Op});
  if (r.cancelled)
    ;
  else if (r.measured)
  {
    Dims d = dims;
    d.set({Dim::Form, forms[r.form].name});
    test.emit(id, (float)r.bps, xpupeak::mlStreamNote(r).c_str(), d);
  }
  else
    test.skip(id, r.status, r.reason,
              "Main-memory read rate of a resident weight through a matrix-vector product.", dims);

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
