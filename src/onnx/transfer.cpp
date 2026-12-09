#ifdef ENABLE_ONNX

// onnx-transfer-bw: what it costs to get data to the accelerator and back.
//
// Every other test in this backend is built to keep tensors resident,
// because otherwise a discrete GPU is measured through its PCIe bus rather
// than its arithmetic -- a mistake that cost this backend two rounds of
// wrong numbers before it was caught.  This test measures that cost head-on
// instead of designing around it.
//
// It matters because vendors never quote it and it decides whether
// offloading is worth doing at all: an accelerator that computes ten times
// faster than the host is no help if reaching it costs more than the work
// saved.  On unified-memory devices there is no transfer to speak of and
// these rows read close to memory speed, which is itself the answer.

#include "onnx_peak.h"
#include "onnx_model.h"
#include "onnx_session.h"

#include <common/ml_stream.h>
#include <common/reading_id.h>

#include <common/console_mute.h>

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr int64_t  kMinElems       = 8ll << 20;    // 16 MB of fp16
// Transfer rate saturates early -- a link is a fixed number of bytes per
// second, not something that improves with problem size -- so unlike the
// compute sweeps this ceiling is a safety bound rather than a measurement
// limit.  The improvement rule normally stops well before it.
static uint64_t maxTensorBytes() { return xpupeak::memoryBudget(128ull << 20); }
constexpr unsigned int kSizeBudgetUs = 300000;

struct Run
{
  double us = -1.0;
  std::string error;
  ResultStatus status = ResultStatus::Ok;
};

const char *dirName(OnnxTransfer dir)
{
  return dir == OnnxTransfer::ToDevice ? "h2d" : dir == OnnxTransfer::RoundTrip ? "roundtrip" : "compute-only";
}

// A size's build key in the history (xpupeak::MlBuild).
std::string sizeKey(int64_t elems)
{
  return std::to_string(elems) + " elems";
}

// Each graph is a fixed point, held to the cap before (`plan`) and after
// its build: one that overran is refused.
Run measure(const OrtRuntime &rt, const onnx_ep_info_t &ep,
            OnnxTransfer dir, int64_t elems,
            unsigned int warmup, bool forceIters, unsigned int forced,
            const xpupeak::MlBuildPlan &plan)
{
  Run r;
  const bool bigOut = (dir == OnnxTransfer::RoundTrip);

  OrtSession *session = nullptr;
  {
    xpupeak::MlBuild build({"transfer-bandwidth", dirName(dir), sizeKey(elems),
                            xpupeak::mlTransferSize(std::string("fp16 ") + dirName(dir), (double)elems)},
                           plan);
    if (build.refused())
    {
      r.error = build.reason();
      r.status = build.status();
      return r;
    }
    std::string model = onnxTransferModel(dir, elems);
    OnnxSessionResult ses;
    build.run([&] {
      ses = onnxCreateSession(rt, ep, model);
      return ses.session != nullptr;
    });
    model.clear(); model.shrink_to_fit();
    if (!ses.session)
    {
      r.error  = ses.error;
      r.status = onnxFailureStatus(ses.error);
      return r;
    }
    if (build.overran())
    {
      r.error = build.reason();
      r.status = build.status();
      rt.api->ReleaseSession(ses.session);
      return r;
    }
    session = ses.session;
  }

  // Every graph here takes the whole tensor in; they differ in what comes
  // back.  ToDevice and ComputeOnly gather one row, RoundTrip returns the
  // lot.  The tensor is [rows, kOnnxTransferCols] (onnx_model.h says why).
  const int64_t cols = kOnnxTransferCols;
  const int64_t rows = elems / cols;
  std::vector<uint16_t> inBuf((size_t)elems, xpupeak::floatToHalf(0.5f));
  std::vector<uint16_t> outBuf((size_t)(bigOut ? elems : cols), 0);

  OrtMemoryInfo *mi = nullptr;
  OrtValue *inVal = nullptr, *outVal = nullptr;
  OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                              OrtMemTypeDefault, &mi);
  const int64_t big[2] = {rows, cols};
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, inBuf.data(), inBuf.size() * 2, big, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inVal);
  const int64_t one[2] = {1, cols};
  if (!st)
    st = rt.api->CreateTensorWithDataAsOrtValue(
        mi, outBuf.data(), outBuf.size() * 2, bigOut ? big : one, 2,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &outVal);
  if (mi) rt.api->ReleaseMemoryInfo(mi);

  auto run = [&](unsigned int n) -> double {
    static const char *ins[]  = {"X"};
    static const char *outs[] = {"Y"};
    auto a = std::chrono::steady_clock::now();
    for (unsigned int i = 0; i < n; i++)
    {
      OrtStatus *rs = rt.api->Run(session, nullptr, ins,
                                  (const OrtValue *const *)&inVal, 1,
                                  outs, 1, &outVal);
      if (rs)
      {
        r.error = onnxStatusText(rt, rs);
        return -1.0;
      }
    }
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - a).count() / (double)n;
  };

  // Some providers compile lazily on the first run and complain to the
  // console when they cannot -- the ANE refuses this graph shape out loud.
  // The status still tells us what happened.
  double warmed = 0.0;
  {
    xpupeak::ScopedConsoleMute mute;
    warmed = run(1 + warmup);
  }
  if (!st && warmed > 0.0)
  {
    double probe = run(1);
    if (probe > 0.0)
    {
      unsigned int iters = pickIters(probe, kSizeBudgetUs,
                                     forceIters ? forced : 0,
                                     xpupeak::kMlMaxIters);
      // The probe was one whole copy; when the budget affords only one, it
      // already is the measurement.
      r.us = (iters > 1) ? run(iters) : probe;
    }
  }
  if (st)
    r.error = onnxStatusText(rt, st);
  if (r.us <= 0.0 && r.status == ResultStatus::Ok)
    r.status = ResultStatus::Error;
  if (r.us <= 0.0)
    XPUPEAK_VLOG("transfer-bandwidth[%s/%s]: run failed: %s\n", ep.providerKey.c_str(),
                 (dir == OnnxTransfer::ToDevice) ? "h2d"
                 : (dir == OnnxTransfer::RoundTrip) ? "roundtrip" : "compute-only",
                 r.error.empty() ? "no error text" : r.error.c_str());

  if (inVal)  rt.api->ReleaseValue(inVal);
  if (outVal) rt.api->ReleaseValue(outVal);
  rt.api->ReleaseSession(session);
  return r;
}

} // namespace

int OnnxPeak::runTransferBandwidth(const OrtRuntime &rt,
                                   const onnx_ep_info_t &ep,
                                   benchmark_config_t &cfg)
{
  (void)cfg;

  auto test = currentDeviceScope->beginTest(
      {"bps",
       "How fast data reaches this provider and comes back -- the copy every "
       "other test avoids by keeping tensors resident.  A device that shares "
       "memory with the host makes no real transfer and says so.",
       TestShape::Heterogeneous, "direction"});

  // ---- Trip out ----------------------------------------------------------
  //
  // Every rung is run and the largest is reported, rather than the best.  A
  // provider may hand small tensors over by pointer and only copy the big
  // ones -- Core ML does exactly that, costing nothing up to 64 MB and then
  // copying at 19 GB/s -- so the peak across sizes can be a number for a
  // transfer that never happened.  The largest size is the one that is
  // certainly real, and it is also where any fixed overhead has been
  // amortised away.
  double  lastBps = 0.0;
  // The smallest rung is kept separately: the round trip is measured there
  // and the two have to be compared at one size.
  double  firstUs = 0.0;
  int64_t firstElems = 0;
  double  lastUs = 0.0;
  int64_t lastElems = 0;
  std::string firstErr;
  ResultStatus errStatus = ResultStatus::Unsupported;

  for (int64_t elems = kMinElems;; elems *= 2)
  {
    if (xpupeak::cancelRequested())
      break;
    if ((uint64_t)elems * 2ull > maxTensorBytes())
      break;

    // Each size's build is predicted from the last two (a doubled tensor,
    // mlStreamPredictCreateUs), the first is a first build.
    const xpupeak::MlBuildHistory *h = xpupeak::mlBuildHistory();
    const xpupeak::MlBuildRecord *prev = h ? h->latestBuilt("transfer-bandwidth", "h2d", sizeKey(elems / 2)) : nullptr;
    const xpupeak::MlBuildRecord *prevPrev =
        h ? h->latestBuilt("transfer-bandwidth", "h2d", sizeKey(elems / 4)) : nullptr;
    Run r = measure(rt, ep, OnnxTransfer::ToDevice, elems, warmupCount,
                    forceIters, specifiedIters,
                    xpupeak::MlBuildPlan::predicted(
                        prev ? xpupeak::mlStreamPredictCreateUs(prev->buildUs, prevPrev ? prevPrev->buildUs : 0.0)
                             : 0.0,
                        kOnnxMaxCreateUs));
    if (r.us <= 0.0)
    {
      if (firstErr.empty())
      {
        firstErr  = r.error.empty() ? "run failed" : r.error;
        errStatus = r.status;
      }
      break;
    }

    if (firstElems == 0) { firstUs = r.us; firstElems = elems; }
    lastUs = r.us; lastElems = elems;

    const double bps = (double)elems * 2.0 / (r.us * 1.0e-6);
    XPUPEAK_VLOG("transfer-bandwidth[%s/h2d]: %lld MB -> %.1f GB/s\n",
                 ep.providerKey.c_str(), (long long)((elems * 2) >> 20), bps);
    lastBps = bps;
  }

  // Does a transfer happen at all?  A provider that shares memory with the
  // host hands its input over by pointer, so the time does not grow with the
  // tensor -- the CPU EP returns the same microsecond for 16 MB and 128 MB,
  // which divided out to an absurd 133 TB/s.  Checking that the time scales
  // with the size settles it without naming a bandwidth any real link would
  // have to stay under, which would need revising as links get faster.
  // The test is that the time grew, not that it grew in proportion: a
  // transfer amortises its fixed cost as it gets bigger, so an eightfold
  // tensor can take only three times as long.  TensorRT does exactly that --
  // 3437 us for 16 MB against 11169 us for 128 MB -- and demanding
  // proportionality declared its perfectly real copy to be no copy at all.
  // Where nothing is copied the time does not move at all: 4 us at both.
  bool transfers = true;
  if (lastElems > firstElems && firstUs > 0.0)
  {
    transfers = (lastUs > firstUs * 2.0);
    if (!transfers)
      XPUPEAK_VLOG("transfer-bandwidth[%s]: %.0f us at %lld MB and %.0f us at "
                   "%lld MB -- time barely moved, nothing is copied\n",
                   ep.providerKey.c_str(), firstUs,
                   (long long)((firstElems * 2) >> 20), lastUs,
                   (long long)((lastElems * 2) >> 20));
  }

  using xpupeak::Dim;
  namespace dim = xpupeak::dim;
  const Dims h2dDims{{Dim::Direction, dim::Direction::H2d}};
  const std::string h2dId = xpupeak::readingId(h2dDims, {Dim::Direction});
  const Dims rtDims{{Dim::Direction, dim::Direction::Roundtrip}};
  const std::string rtId = xpupeak::readingId(rtDims, {Dim::Direction});
  const Dims d2hDims{{Dim::Direction, dim::Direction::D2h}};
  const std::string d2hId = xpupeak::readingId(d2hDims, {Dim::Direction});

  const std::string h2dNote =
      "Host to device: a tensor in, one row of it back.  Reported at the "
      "largest size" +
      (lastElems > 0 ? " (" + std::to_string((lastElems * 2) >> 20) + " MB)" : std::string()) +
      ", since some providers pass small tensors by pointer.";
  const char *sharedNote =
      "this provider shares memory with the host -- the tensor is handed over "
      "by pointer and no copy takes place";

  if (lastBps > 0.0 && transfers)
    test.emit(h2dId, (float)lastBps, h2dNote.c_str(), h2dDims);
  else if (lastBps > 0.0)
    test.skip(h2dId, ResultStatus::Unsupported, sharedNote, h2dNote, h2dDims);
  else
    test.skip(h2dId, errStatus, firstErr.empty() ? "unsupported" : firstErr,
              h2dNote, h2dDims);

  // ---- Round trip: one measurement, at the smallest rung.
  //
  // Not swept, and deliberately at the small end.  A link saturates rather
  // than improving with size, so a sweep buys nothing -- and the compilation
  // this graph provokes does not scale gently: the ANE compiles a 16 MB
  // elementwise graph in seconds and a 64 MB one in more than ten minutes.
  //
  // Attempted even when no trip-out size was usable.  The two graphs are
  // placed differently by a runtime that decides per operation: Core ML
  // keeps the trip-out's gather on the CPU under the Neural Engine
  // configuration, which refuses that row, while the round trip's
  // elementwise pass over 16 MB is exactly the smallest thing its planner
  // sends to the Neural Engine.
  const int64_t rtElems = (firstElems > 0) ? firstElems : kMinElems;
  const std::string rtSize = std::to_string((rtElems * 2) >> 20) + " MB";
  // Includes the elementwise pass, which dominates on hardware slow at that
  // (onnx-activation); measured small where h2d is reported large, so the
  // two rows are not one subtraction apart.
  const std::string rtNote =
      "The whole cost of offloading a trivial operation: a tensor out, one "
      "elementwise pass, the result back, at " + rtSize + ".";
  double roundUs = 0.0;
  if ((uint64_t)rtElems * 2ull <= maxTensorBytes() && !xpupeak::cancelRequested())
  {
    // The same tensor's trip out predicts the round trip's build.
    Run r = measure(rt, ep, OnnxTransfer::RoundTrip, rtElems, warmupCount,
                    forceIters, specifiedIters,
                    xpupeak::mlPlanFrom("transfer-bandwidth", "h2d", sizeKey(rtElems), 1.0,
                                        kOnnxMaxCreateUs));
    if (r.us > 0.0)
    {
      roundUs = r.us;
      const double bps = 2.0 * (double)rtElems * 2.0 / (r.us * 1.0e-6);
      XPUPEAK_VLOG("transfer-bandwidth[%s/roundtrip]: %lld MB -> %.1f GB/s\n",
                   ep.providerKey.c_str(),
                   (long long)((rtElems * 2) >> 20), bps);
      test.emit(rtId, (float)bps, rtNote.c_str(), rtDims);
    }
    else
    {
      test.skip(rtId, r.status,
                r.error.empty() ? "run failed" : r.error, rtNote, rtDims);
    }
  }
  else
  {
    test.skip(rtId, ResultStatus::Error, "no usable size", rtNote, rtDims);
  }

  // ---- Trip back, by difference ------------------------------------------
  //
  // Against a graph that does everything the round trip does except ship the
  // result back, not against the trip out.  Subtracting the trip out would
  // leave the elementwise pass in the answer, and that pass is not always
  // cheap: the ANE applies a pointwise operation at about a seventh of the
  // rate it reads memory (see onnx-activation).
  const std::string d2hNote =
      "Device to host: the round trip less the same graph keeping its result "
      "on the device, at " + rtSize + ".";

  if (!transfers)
  {
    test.skip(d2hId, ResultStatus::Unsupported, sharedNote, d2hNote, d2hDims);
  }
  else
  {
    double computeUs = 0.0;
    Run compute;
    if (roundUs > 0.0 && !xpupeak::cancelRequested())
    {
      compute = measure(rt, ep, OnnxTransfer::ComputeOnly, rtElems,
                        warmupCount, forceIters, specifiedIters,
                        xpupeak::mlPlanFrom("transfer-bandwidth", "roundtrip", sizeKey(rtElems), 1.0,
                                            kOnnxMaxCreateUs));
      if (compute.us > 0.0)
        computeUs = compute.us;
      XPUPEAK_VLOG("transfer-bandwidth[%s/compute-only]: %.0f us vs round trip "
                   "%.0f us\n", ep.providerKey.c_str(), compute.us, roundUs);
    }

    if (computeUs > 0.0 && roundUs > computeUs)
      test.emit(d2hId,
                (float)((double)rtElems * 2.0 /
                        ((roundUs - computeUs) * 1.0e-6)),
                d2hNote.c_str(), d2hDims);
    else if (roundUs <= 0.0)
      test.skip(d2hId, ResultStatus::Error,
                "the round trip it is derived from could not be measured",
                d2hNote, d2hDims);
    else if (computeUs <= 0.0)
      // The graph that keeps the result on the device could not be run --
      // on the CoreML provider because Core ML costs the one-row gather at
      // half the plan and places it on the CPU, which is itself the return
      // journey: the round trip cannot be separated into its halves there.
      test.skip(d2hId, compute.status,
                "the graph that keeps its result on the device could not be measured, so "
                "the return trip cannot be separated from the round trip: " +
                    (compute.error.empty() ? std::string("run failed") : compute.error),
                d2hNote, d2hDims);
    else
      test.skip(d2hId, ResultStatus::Error,
                "returning the result cost no more than keeping it on device",
                d2hNote, d2hDims);
  }

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
