#ifndef XPUPEAK_ML_BUILD_H
#define XPUPEAK_ML_BUILD_H

// The one way the ML runtimes build a session: ONNX Runtime, Core ML and
// LiteRT alike, every rung, fixed point, scout and probe.
//
// Building -- writing, compiling and loading a model -- is capped, not
// budgeted (ml_ladder.h says why), and on an NPU it cannot be stopped once
// it starts: QNN's compiler ran one transformer-block prompt for 2716 s and
// only then returned to be told it was past its cap.  So the cap is checked
// twice, before and after:
//
//   before  every build states what predicts it (MlBuildPlan::predicted) or
//           declares that nothing can (MlBuildPlan::first) -- there is no
//           third way to make a plan -- and one predicted past its cap is
//           refused unbuilt, with the same status and words in all three
//           backends
//   after   the build is timed, and one that went past its cap anyway is
//           marked `overran`: a ladder keeps that size's reading and stops,
//           a fixed point is refused
//
// Every build, refused or made, is recorded in the device's history
// (MlBuildHistory), which lives for one device's run and which later rules
// read: what a build cost, what it was predicted at, whether it overran.
//
// A build happens only inside MlBuild::run(): each backend's single session
// constructor -- onnxCreateSession(), CoremlSession::create(),
// LitertSession::create() -- asks mlBuildUnguarded() first and refuses to
// build without a guard, so a new call site cannot skip the plan.

#include <common/diagnostics.h>
#include <common/ml_ladder.h>
#include <common/run_document.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace xpupeak
{

// What a build is expected to cost and what it may cost, in microseconds.
// A cap of 0 is none: the build is recorded and never refused.
class MlBuildPlan
{
public:
  // A build an earlier one predicts at `us`, refused unbuilt past `capUs`.
  // A prediction of nothing (us <= 0) predicts nothing, and the build is
  // made as a first one -- the history shows it unpredicted.
  static MlBuildPlan predicted(double us, double capUs)
  {
    return MlBuildPlan(us > 0.0 ? us : 0.0, capUs);
  }

  // A build nothing measured on this device can predict.  It is always made,
  // and held to `capUs` only once it is done.
  static MlBuildPlan first(double capUs) { return MlBuildPlan(0.0, capUs); }

  // The next size of a doubling ladder, from its last two builds
  // (mlPredictCreateUs; `confirming` after a size that did not gain), or a
  // first build when the ladder has built nothing yet.
  static MlBuildPlan doubling(double prevUs, double prevPrevUs, bool confirming, double capUs)
  {
    return prevUs > 0.0 ? predicted(mlPredictCreateUs(prevUs, prevPrevUs, confirming), capUs)
                        : first(capUs);
  }

  bool isFirst() const { return predictedUs_ <= 0.0; }
  double predictedUs() const { return predictedUs_; }
  double capUs() const { return capUs_; }

private:
  MlBuildPlan(double us, double capUs) : predictedUs_(us), capUs_(capUs) {}
  double predictedUs_;
  double capUs_;
};

// What a build is: the test, as its log lines name it ("gemm",
// "convolution", "transformer-block", "global-memory-bandwidth",
// "transfer-bandwidth", ...); the format and spelling ("fp16", "fp16
// conv1x1"); and the size or shape ("2048^3 x16", "prefill_s512", "64 MB").
struct MlBuildSite
{
  std::string test;
  std::string form;
  std::string key;
};

// One build, as the history keeps it.
struct MlBuildRecord
{
  MlBuildSite site;
  double buildUs = 0.0;      // measured; 0 when refused
  double predictedUs = 0.0;  // 0 for a first build
  double capUs = 0.0;        // 0 for none
  bool refused = false;      // predicted past the cap, never built
  bool overran = false;      // built, past the cap
  bool ok = false;           // a session came back
};

// One device's builds, in the order they were made.  Queryable: the rules
// that read it ask by test, form and key, or by any predicate over the
// records.
class MlBuildHistory
{
public:
  explicit MlBuildHistory(std::string device) : device_(std::move(device)) {}

  const std::string &device() const { return device_; }
  const std::vector<MlBuildRecord> &records() const { return records_; }
  void add(MlBuildRecord r) { records_.push_back(std::move(r)); }

  // The latest record `pred` accepts, or null.
  template <class Pred>
  const MlBuildRecord *latest(Pred &&pred) const
  {
    for (auto it = records_.rbegin(); it != records_.rend(); ++it)
      if (pred(*it))
        return &*it;
    return nullptr;
  }

  // The latest build of this site that gave a session, or null.
  const MlBuildRecord *latestBuilt(const std::string &test, const std::string &form,
                                   const std::string &key) const
  {
    return latest([&](const MlBuildRecord &r) {
      return r.ok && r.buildUs > 0.0 && r.site.test == test && r.site.form == form &&
             r.site.key == key;
    });
  }

  // Microseconds spent building for `test`, every build counted, made or
  // failed; empty `test` counts the whole device.
  double buildUs(const std::string &test = std::string()) const
  {
    double us = 0.0;
    for (const MlBuildRecord &r : records_)
      if (test.empty() || r.site.test == test)
        us += r.buildUs;
    return us;
  }

private:
  std::string device_;
  std::vector<MlBuildRecord> records_;
};

namespace ml_build_detail
{
inline thread_local MlBuildHistory *tHistory = nullptr;
inline thread_local int tDepth = 0;   // builds in progress on this thread

// "2.41 s" below ten seconds, "308 s" above.
inline std::string seconds(double us)
{
  char buf[32];
  std::snprintf(buf, sizeof(buf), us < 10.0e6 ? "%.2f s" : "%.0f s", us * 1.0e-6);
  return buf;
}
} // namespace ml_build_detail

// The device whose builds are recorded, for as long as this lives: one per
// device run, around every test of it.  `device` is how its log lines name
// it ("CPUExecutionProvider", "Neural Engine").  Outside one (a listing's
// probes) builds are still guarded, and not recorded.
class MlBuildDevice
{
public:
  explicit MlBuildDevice(std::string device)
      : history_(std::move(device)), prev_(ml_build_detail::tHistory)
  {
    ml_build_detail::tHistory = &history_;
  }
  ~MlBuildDevice() { ml_build_detail::tHistory = prev_; }
  MlBuildDevice(const MlBuildDevice &) = delete;
  MlBuildDevice &operator=(const MlBuildDevice &) = delete;

  MlBuildHistory &history() { return history_; }

private:
  MlBuildHistory history_;
  MlBuildHistory *prev_;
};

// The current device's history, or null outside a device run.
inline MlBuildHistory *mlBuildHistory()
{
  return ml_build_detail::tHistory;
}

// A fixed point's plan from a related build this device already made: the
// latest of `test`/`form`/`fromKey` that gave a session, scaled by `factor`,
// or a first build when there is none.
inline MlBuildPlan mlPlanFrom(const std::string &test, const std::string &form,
                              const std::string &fromKey, double factor, double capUs)
{
  const MlBuildHistory *h = mlBuildHistory();
  const MlBuildRecord *r = h ? h->latestBuilt(test, form, fromKey) : nullptr;
  return r ? MlBuildPlan::predicted(r->buildUs * factor, capUs) : MlBuildPlan::first(capUs);
}

// Empty inside MlBuild::run(), else why a session constructor refuses.
inline std::string mlBuildUnguarded()
{
  if (ml_build_detail::tDepth > 0)
    return std::string();
  return "a session was built outside the ML build guard (include/common/ml_build.h)";
}

// One guarded build.  Constructed with its site and plan, it decides at once
// whether the build may be made; run() makes it.
//
//   MlBuild b({"gemm", label, "2048^3 x16"}, plan);
//   if (b.refused()) { ...b.reason(), b.status()...; stop }
//   b.run([&] { s = makeSession(...); return s != nullptr; });
//   ... time it ...
//   if (b.overran()) { keep the reading, stop the ladder }
class MlBuild
{
public:
  MlBuild(MlBuildSite site, const MlBuildPlan &plan) : site_(std::move(site)), plan_(plan)
  {
    refused_ = !plan_.isFirst() && plan_.capUs() > 0.0 && plan_.predictedUs() > plan_.capUs();
    if (!refused_)
      return;
    XPUPEAK_VLOG("%s: %s %s\n", tag().c_str(), site_.key.c_str(), reason().c_str());
    record(false);
  }
  MlBuild(const MlBuild &) = delete;
  MlBuild &operator=(const MlBuild &) = delete;

  bool refused() const { return refused_; }

  // Make the build: `build` is everything a session costs, from writing the
  // model to a loaded session, and returns whether a session came back.
  // Timed, logged and recorded; once per MlBuild, never after a refusal.
  template <class Build>
  bool run(Build &&build)
  {
    if (refused_ || ran_)
      return false;
    ran_ = true;
    struct Depth
    {
      Depth() { ml_build_detail::tDepth++; }
      ~Depth() { ml_build_detail::tDepth--; }
    };
    bool ok = false;
    const auto t0 = std::chrono::steady_clock::now();
    {
      Depth d;
      ok = static_cast<bool>(build());
    }
    us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    overran_ = plan_.capUs() > 0.0 && us_ > plan_.capUs();
    const std::string predicted =
        plan_.isFirst() ? std::string("first build")
                        : "predicted " + ml_build_detail::seconds(plan_.predictedUs());
    const std::string past =
        overran_ ? ", past the " + ml_build_detail::seconds(plan_.capUs()) + " cap" : std::string();
    XPUPEAK_VLOG("%s: %s %s %s (%s)%s\n", tag().c_str(), site_.key.c_str(),
                 ok ? "built in" : "build failed after", ml_build_detail::seconds(us_).c_str(),
                 predicted.c_str(), past.c_str());
    record(ok);
    return ok;
  }

  // The build's time, 0 before run() or after a refusal.
  double us() const { return us_; }
  const MlBuildPlan &plan() const { return plan_; }
  bool overran() const { return overran_; }

  // A refusal's or an overrun's skip, the same in every backend.  An
  // overrun is no claim that the format is wrong, nor a refusal one that the
  // run failed: both say the unit was not measured, as a runtime that
  // declines a graph does.
  ResultStatus status() const { return ResultStatus::Unsupported; }
  std::string reason() const
  {
    using ml_build_detail::seconds;
    if (refused_)
      return "not built: its session was predicted to take " + seconds(plan_.predictedUs()) +
             " to build, past the " + seconds(plan_.capUs()) + " cap on one build";
    if (overran_)
      return "its session took " + seconds(us_) + " to build, past the " + seconds(plan_.capUs()) +
             " cap on one build";
    return std::string();
  }

private:
  std::string tag() const
  {
    const MlBuildHistory *h = mlBuildHistory();
    const std::string device = h ? h->device() : std::string();
    if (device.empty())
      return site_.test + "[" + site_.form + "]";
    return site_.test + "[" + device + (site_.form.empty() ? "" : "/" + site_.form) + "]";
  }

  void record(bool ok)
  {
    MlBuildHistory *h = mlBuildHistory();
    if (!h)
      return;
    MlBuildRecord r;
    r.site = site_;
    r.buildUs = us_;
    r.predictedUs = plan_.predictedUs();
    r.capUs = plan_.capUs();
    r.refused = refused_;
    r.overran = overran_;
    r.ok = ok;
    h->add(std::move(r));
  }

  MlBuildSite site_;
  MlBuildPlan plan_;
  bool refused_ = false;
  bool ran_ = false;
  bool overran_ = false;
  double us_ = 0.0;
};

} // namespace xpupeak

#endif // XPUPEAK_ML_BUILD_H
