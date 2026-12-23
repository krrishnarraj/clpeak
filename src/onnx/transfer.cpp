#ifdef ENABLE_ONNX

// transfer-bandwidth through ONNX Runtime: what it costs to get data to the
// accelerator and back.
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

#include <common/console_mute.h>
#include <common/ml/ml_transfer.h>

#include <cstring>
#include <string>
#include <vector>

namespace
{

constexpr unsigned int kSizeBudgetUs = 300000;

using Run = xpupeak::MlTransferRun;

const char *dirName(OnnxTransfer dir)
{
  return dir == OnnxTransfer::ToDevice ? "h2d" : dir == OnnxTransfer::RoundTrip ? "roundtrip" : "compute-only";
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
    xpupeak::MlBuild build({"transfer-bandwidth", dirName(dir), xpupeak::mlTransferKey(elems),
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

  auto run = [&](unsigned int n) {
    return onnxTimeRuns(rt, session, "X", inVal, "Y", outVal, n, r.error);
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
    XPUPEAK_VLOG("transfer-bandwidth[%s/%s]: run failed: %s\n", ep.providerKey.c_str(), dirName(dir),
                 r.error.empty() ? "no error text" : r.error.c_str());

  if (inVal)  rt.api->ReleaseValue(inVal);
  if (outVal) rt.api->ReleaseValue(outVal);
  rt.api->ReleaseSession(session);
  return r;
}

// The rows on one provider.  Each trip leaves behind what the next needs: the
// size the trip out was timed at, and the round trip's time.
struct Trips
{
  OnnxPeak &peak;
  const OrtRuntime &rt;
  const onnx_ep_info_t &ep;
  logger::TestScope &test;

  int64_t firstElems = 0;   // the smallest tensor the trip out ran, or 0
  bool transfers = true;    // whether anything is copied at all
  double roundUs = 0.0;     // the round trip, 0 where it could not be measured

  void tripOut();
  void roundTrip();
  void tripBack();

  Run time(OnnxTransfer dir, int64_t elems, const xpupeak::MlBuildPlan &plan)
  {
    return measure(rt, ep, dir, elems, peak.warmupCount, peak.forceIters, peak.specifiedIters, plan);
  }
  // The tensor the round trip and the trip back are measured with.
  int64_t roundElems() const { return firstElems > 0 ? firstElems : xpupeak::kMlTransferMinElems; }
  std::string roundSize() const { return std::to_string((roundElems() * 2) >> 20) + " MB"; }
};

const char *const kSharedNote =
    "this provider shares memory with the host -- the tensor is handed over "
    "by pointer and no copy takes place";

// Every rung is run and the largest is reported, rather than the best.  A
// provider may hand small tensors over by pointer and only copy the big
// ones -- Core ML does exactly that, costing nothing up to 64 MB and then
// copying at 19 GB/s -- so the peak across sizes can be a number for a
// transfer that never happened.  The largest size is the one that is
// certainly real, and it is also where any fixed overhead has been
// amortised away.
void Trips::tripOut()
{
  double  lastBps = 0.0;
  // The smallest rung is kept separately: the round trip is measured there
  // and the two have to be compared at one size.
  double  firstUs = 0.0;
  double  lastUs = 0.0;
  int64_t lastElems = 0;
  std::string firstErr;
  ResultStatus errStatus = ResultStatus::Unsupported;

  for (int64_t elems = xpupeak::kMlTransferMinElems;; elems *= 2)
  {
    if (xpupeak::cancelRequested())
      break;
    if ((uint64_t)elems * 2ull > xpupeak::mlTransferMaxBytes())
      break;

    Run r = time(OnnxTransfer::ToDevice, elems, xpupeak::mlTransferPlan(elems, kOnnxMaxCreateUs));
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
                 ep.providerKey.c_str(), (long long)((elems * 2) >> 20), bps / 1.0e9);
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

  const xpupeak::MlTransferRow h2d(xpupeak::dim::Direction::H2d);
  const std::string note =
      "Host to device: a tensor in, one row of it back.  Reported at the "
      "largest size" +
      (lastElems > 0 ? " (" + std::to_string((lastElems * 2) >> 20) + " MB)" : std::string()) +
      ", since some providers pass small tensors by pointer.";
  if (lastBps > 0.0 && transfers)
    test.emit(h2d.id, (float)lastBps, note.c_str(), h2d.dims);
  else if (lastBps > 0.0)
    test.skip(h2d.id, ResultStatus::Unsupported, kSharedNote, note, h2d.dims);
  else
    test.skip(h2d.id, errStatus, firstErr.empty() ? "unsupported" : firstErr,
              note, h2d.dims);
}

// One measurement, at the smallest rung.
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
void Trips::roundTrip()
{
  const xpupeak::MlTransferRow roundtrip(xpupeak::dim::Direction::Roundtrip);
  // Includes the elementwise pass, which dominates on hardware slow at that;
  // measured small where h2d is reported large, so the two rows are not one
  // subtraction apart.
  const std::string note =
      "The whole cost of offloading a trivial operation: a tensor out, one "
      "elementwise pass, the result back, at " + roundSize() + ".";
  const int64_t elems = roundElems();
  if ((uint64_t)elems * 2ull > xpupeak::mlTransferMaxBytes() || xpupeak::cancelRequested())
  {
    test.skip(roundtrip.id, ResultStatus::Error, "no usable size", note, roundtrip.dims);
    return;
  }
  // The same tensor's trip out predicts the round trip's build.
  Run r = time(OnnxTransfer::RoundTrip, elems,
               xpupeak::mlPlanFrom("transfer-bandwidth", "h2d", xpupeak::mlTransferKey(elems), 1.0,
                                   kOnnxMaxCreateUs));
  if (r.us <= 0.0)
  {
    test.skip(roundtrip.id, r.status,
              r.error.empty() ? "run failed" : r.error, note, roundtrip.dims);
    return;
  }
  roundUs = r.us;
  const double bps = 2.0 * (double)elems * 2.0 / (r.us * 1.0e-6);
  XPUPEAK_VLOG("transfer-bandwidth[%s/roundtrip]: %lld MB -> %.1f GB/s\n",
               ep.providerKey.c_str(),
               (long long)((elems * 2) >> 20), bps / 1.0e9);
  test.emit(roundtrip.id, (float)bps, note.c_str(), roundtrip.dims);
}

// By difference, against a graph that does everything the round trip does
// except ship the result back, not against the trip out.  Subtracting the
// trip out would leave the elementwise pass in the answer, and that pass is
// not always cheap: the ANE applies a pointwise operation at about a seventh
// of the rate it reads memory.
void Trips::tripBack()
{
  const xpupeak::MlTransferRow d2h(xpupeak::dim::Direction::D2h);
  const std::string note =
      "Device to host: the round trip less the same graph keeping its result "
      "on the device, at " + roundSize() + ".";
  if (!transfers)
  {
    test.skip(d2h.id, ResultStatus::Unsupported, kSharedNote, note, d2h.dims);
    return;
  }

  const int64_t elems = roundElems();
  Run compute;
  if (roundUs > 0.0 && !xpupeak::cancelRequested())
  {
    compute = time(OnnxTransfer::ComputeOnly, elems,
                   xpupeak::mlPlanFrom("transfer-bandwidth", "roundtrip", xpupeak::mlTransferKey(elems), 1.0,
                                       kOnnxMaxCreateUs));
    XPUPEAK_VLOG("transfer-bandwidth[%s/compute-only]: %.0f us vs round trip "
                 "%.0f us\n", ep.providerKey.c_str(), compute.us, roundUs);
  }

  if (compute.us > 0.0 && roundUs > compute.us)
    test.emit(d2h.id,
              (float)((double)elems * 2.0 /
                      ((roundUs - compute.us) * 1.0e-6)),
              note.c_str(), d2h.dims);
  else if (roundUs <= 0.0)
    test.skip(d2h.id, ResultStatus::Error,
              "the round trip it is derived from could not be measured",
              note, d2h.dims);
  else if (compute.us <= 0.0)
    // The graph that keeps the result on the device could not be run --
    // on the CoreML provider because Core ML costs the one-row gather at
    // half the plan and places it on the CPU, which is itself the return
    // journey: the round trip cannot be separated into its halves there.
    test.skip(d2h.id, compute.status,
              "the graph that keeps its result on the device could not be measured, so "
              "the return trip cannot be separated from the round trip: " +
                  (compute.error.empty() ? std::string("run failed") : compute.error),
              note, d2h.dims);
  else
    test.skip(d2h.id, ResultStatus::Error,
              "returning the result cost no more than keeping it on device",
              note, d2h.dims);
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
  Trips trips{*this, rt, ep, test};
  trips.tripOut();
  trips.roundTrip();
  trips.tripBack();
  test.end();
  return 0;
}

#endif // ENABLE_ONNX
