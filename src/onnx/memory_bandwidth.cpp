// global-memory-bandwidth through ONNX Runtime: the rate this provider reads a
// resident weight out of main memory.  What is timed and what is reported is
// the rule the three ML backends share (include/common/ml/ml_stream.h).
//
// The probe is one matrix-vector product, y = x * W, against a weight held as
// an initializer, so W sits wherever the provider keeps weights after session
// creation and this measures its read path, not the host handing a buffer over.
// One product per run, deliberately: the Apple Neural Engine refuses a chained
// program (ANEProgramProcessRequestDirect fails) while running the single
// product.
//
// It has to be a matmul rather than something simpler.  An elementwise-plus-
// reduction graph measures the reduction, which no provider optimises: on an M1
// Pro it read ~22 GB/s, about a tenth of what the machine does.

#include "onnx_peak.h"
#include "onnx_model.h"
#include "gemm_setup.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/ml/ml_stream.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace
{

// The spellings raced (ml_stream.h), listed in the order a tie keeps them, the
// decode shape first.  The element width is one: a provider with no native fp16
// kernel for the product converts every fp16 tensor on the way in and would
// report the conversion under this heading -- ONNX Runtime's CPU EP read a flat
// 2 GB/s on a Threadripper whose fp32 decode row streams 38.  The operator is
// the other: a compiler built for convolutions can run the product faster as a
// 1x1 Conv.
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

// W's bytes: uniform over +/-sqrt(3/K), so the result keeps the vector's
// magnitude and a K-deep fp16 dot product never saturates.
std::string weightBytes(int64_t K, int64_t N, int dtype)
{
  std::string w;
  onnxgemm::fillTensor(w, dtype, K * N, 0x243f6a88u, 2.0f * std::sqrt(3.0f / (float)K));
  return w;
}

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
  xpupeak::mlStreamRungShape(bytes, (uint64_t)onnxElemBytes(form.dtype, 1), K, N);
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
  auto run = [&](unsigned int n) {
    return onnxTimeRuns(rt, session, "A", inVal, "C", outVal, n, runError);
  };

  if (st)
    runError = onnxStatusText(rt, st);
  else
  {
    const double probe = warmAndProbe(run, warmup);
    if (probe > 0.0)
    {
      const unsigned int iters = pickIters(probe, xpupeak::kMlStreamRungBudgetUs, forceIters ? forced : 0,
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

} // namespace

int OnnxPeak::runMemoryBandwidth(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                                 benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(xpupeak::mlStreamSpec("the provider", "weight"));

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

  xpupeak::mlStreamRow(
      test, names, {kOnnxMaxCreateUs, gpuRunCapUs(ep.deviceType, cfg)},
      [&](uint64_t bytes, size_t f, const xpupeak::MlBuildPlan &plan) {
        return timeRung(rt, ep, bytes, forms[f], warmupCount, forceIters, specifiedIters, plan);
      },
      [&](uint64_t bytes, size_t) {
        const std::string over = xpupeak::mlStreamOverBudget("a session", onnxHeldBytes(ep, bytes, 0));
        return over.empty() ? onnxDeviceMemoryShortfall(ep, bytes, 0) : over;
      },
      ep.providerKey.c_str());
  return 0;
}
