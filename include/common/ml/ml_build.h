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
// One rule reads it inside the guard itself: an overrun is remembered
// across a test's formats.  A build that states its graph's size
// (MlGraphSize) is predicted at no less than the slowest overrun of the
// same test on this device of a graph it covers -- the same arithmetic, and
// at least as large in every measure -- whatever plan its call site made,
// so a first build is refused unbuilt too.  QNN's HTP built a 2048-wide
// fp32 chain in 247 s against a 240 s cap and then, the fp16 ladder having
// no build of its own at that size, the fp16 chain of the same shapes in
// 308 s.  A graph smaller in any measure is built as before, so a format
// keeps every size below what overran, and an overrun informs nothing of
// another arithmetic's.  Nor of another test's: the sizes are no measure
// of how a compiler takes another kind of graph.  On the same HTP, after
// that fp32 chain's 247 s, a 256-channel 3x3 convolution over a 1024-square
// map -- larger than the chain in every measure -- built in 40 s.
//
// A build happens only inside MlBuild::run(): each backend's single session
// constructor -- onnxCreateSession(), CoremlSession::create(),
// LitertSession::create() -- asks mlBuildUnguarded() first and refuses to
// build without a guard, so a new call site cannot skip the plan.

#include <common/diagnostics.h>
#include <common/ml/ml_ladder.h>
#include <common/run_document.h>

#include <algorithm>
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

// How large a graph is, so that a build of one format can be set against
// another's of the same test on the same device (the overrun rule above).  Three
// measures, each in elements:
//
//   largest    the largest tensor, constant or computed
//   constants  every constant together: weights, resident operands, a cache
//   macs       the multiply-accumulates of its matmuls and convolutions
//
// Elements, not bytes: a runtime stores a float at a width of its own --
// QNN's HTP keeps fp32 as fp16, the Neural Engine computes in fp16 -- so the
// width a graph is written at says little of what its compiler handles;
// its shapes do.  The arithmetic is the other half: every plain
// float width is one ("float"), and every other format -- a quantized or
// weight-only one -- only itself, since its compiler takes another path:
// QNN built an int8 chain of 4096-wide layers in 42 s, where the fp16 one
// of 2048-wide layers took 308 s.  So is every spelling a test races at the
// same size -- a weight layout, a matmul written as 1x1 convolutions, an
// attention form, a GPU pipeline, a transfer's direction -- which the call
// site appends to the format's word: the Neural Engine builds a weight
// stored [in, out] some ten times slower than [out, in], and an overrun of
// one must not cost the other its reading.  A graph covers
// another only in the same arithmetic and at least as large in all three, so
// a graph of more work but smaller tensors, or more tensors but less work,
// is never taken for the larger.  The helpers below are the shapes the three
// backends share; a graph they do not describe states its measures itself,
// or no size, and then the rule neither reads nor feeds it.
struct MlGraphSize
{
  std::string arith;       // mlGraphArith(); empty: no size stated
  double largest = 0.0;
  double constants = 0.0;
  double macs = 0.0;

  bool known() const { return !arith.empty() && largest > 0.0; }
  bool covers(const MlGraphSize &o) const
  {
    return known() && o.known() && arith == o.arith && largest >= o.largest &&
           constants >= o.constants && macs >= o.macs;
  }
};

// The arithmetic a format's word and a raced spelling name, for
// MlGraphSize::arith: "fp16" is "float", "fp16 [in, out]" is "float [in,
// out]", "int8_qdq_conv1x1" is itself.
inline std::string mlGraphArith(const std::string &format)
{
  for (const char *f : {"fp32", "fp16", "bf16"})
    if (format.compare(0, 4, f) == 0 && (format.size() == 4 || format[4] == ' '))
      return "float" + format.substr(4);
  return format;
}

// A chain of `layers` square `dim`-wide matmuls over `rows` of activations:
// the gemm ladder's graph in all three (rows == dim), and ONNX Runtime's
// tall rungs.  Its 64-wide seed is left out everywhere alike.
inline MlGraphSize mlChainSize(const std::string &format, double rows, double dim, int layers)
{
  MlGraphSize g;
  g.arith = mlGraphArith(format);
  g.largest = std::max(rows * dim, dim * dim);
  g.constants = layers * dim * dim;
  g.macs = layers * rows * dim * dim;
  return g;
}

// A `kernel`-square convolution at `stride` over a resident map of
// `channels` x `spatial` x `spatial`, as many channels out as in.
inline MlGraphSize mlConvSize(const std::string &format, double channels, double spatial, double kernel,
                              double stride)
{
  MlGraphSize g;
  g.arith = mlGraphArith(format);
  const double map = channels * spatial * spatial;
  const double filter = channels * channels * kernel * kernel;
  const double out = channels * (spatial / stride) * (spatial / stride);
  g.largest = std::max(map, std::max(filter, out));
  g.constants = map + filter;
  g.macs = filter * (spatial / stride) * (spatial / stride);
  return g;
}

// One decoder layer of `width`, `heads` heads and an `ffn`-wide SwiGLU,
// over `rows` of input attending to `keys` keys; `cached` keys of them are a
// resident cache (decode), 0 when the keys are the rows' own (a prompt).
inline MlGraphSize mlBlockSize(const std::string &format, double width, double heads, double ffn,
                               double rows, double keys, double cached)
{
  MlGraphSize g;
  g.arith = mlGraphArith(format);
  const double weights = 4.0 * width * width + 3.0 * width * ffn;
  g.largest = std::max(std::max(heads * rows * keys, width * ffn), std::max(rows * ffn, keys * width));
  g.constants = weights + 2.0 * cached * width;
  g.macs = rows * weights + 2.0 * rows * keys * width;
  return g;
}

// A resident weight of `elems` read once: the main-memory probe, a
// matrix-vector product or its 1x1 convolution.
inline MlGraphSize mlStreamSize(const std::string &format, double elems)
{
  MlGraphSize g;
  g.arith = mlGraphArith(format);
  g.largest = elems;
  g.constants = elems;
  g.macs = elems;
  return g;
}

// `elems` crossing the host boundary through a graph that does no
// arithmetic: the transfer tests.
inline MlGraphSize mlTransferSize(const std::string &format, double elems)
{
  MlGraphSize g;
  g.arith = mlGraphArith(format);
  g.largest = elems;
  return g;
}

// A product's word in a build's key: "64x4096x64", [rows, depth] by [depth,
// cols].
inline std::string mlProductKey(int64_t rows, int64_t depth, int64_t cols)
{
  return std::to_string(rows) + "x" + std::to_string(depth) + "x" + std::to_string(cols);
}

// What a build is: the test, as its log lines name it ("gemm",
// "convolution", "transformer-block", "global-memory-bandwidth",
// "transfer-bandwidth", ...); the format and spelling ("fp16", "fp16
// conv1x1"); the size or shape ("2048^3 x16", "prefill_s512", "64 MB"); and
// how large its graph is, where the call site says (MlGraphSize).
struct MlBuildSite
{
  std::string test;
  std::string form;
  std::string key;
  MlGraphSize size;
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

  // The slowest overrun of `site`'s test whose graph `site` covers, or
  // null: what the guard predicts the build of `site` from (MlGraphSize).
  const MlBuildRecord *slowestOverrunCoveredBy(const MlBuildSite &site) const
  {
    const MlBuildRecord *best = nullptr;
    for (const MlBuildRecord &r : records_)
      if (r.overran && r.site.test == site.test && site.size.covers(r.site.size) &&
          (!best || r.buildUs > best->buildUs))
        best = &r;
    return best;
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
  return "a session was built outside the ML build guard (include/common/ml/ml_build.h)";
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
    // The overrun rule (MlGraphSize): an overrun of a graph this one covers
    // predicts it past its cap, whatever its own plan said.  Only past the
    // cap, so every plan the rule does not refuse stands as its call site
    // made it.
    const MlBuildHistory *h = mlBuildHistory();
    if (h && plan_.capUs() > 0.0 && site_.size.known())
      if (const MlBuildRecord *r = h->slowestOverrunCoveredBy(site_);
          r && r->buildUs > plan_.capUs() && r->buildUs > plan_.predictedUs())
      {
        plan_ = MlBuildPlan::predicted(r->buildUs, plan_.capUs());
        predictedBy_ = r->site.test + " " + r->site.form + " " + r->site.key;
      }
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
             " to build, past the " + seconds(plan_.capUs()) + " cap on one build" +
             (predictedBy_.empty() ? std::string()
                                   : ": " + predictedBy_ + ", a graph no larger, took that long");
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
  std::string predictedBy_;   // the overrun that predicted the plan, if one did
  bool refused_ = false;
  bool ran_ = false;
  bool overran_ = false;
  double us_ = 0.0;
};

} // namespace xpupeak

#endif // XPUPEAK_ML_BUILD_H
