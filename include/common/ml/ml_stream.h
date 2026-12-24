#ifndef XPUPEAK_ML_STREAM_H
#define XPUPEAK_ML_STREAM_H

// The ML runtimes' main-memory read rate: the rule the ONNX Runtime, Core ML
// and LiteRT backends share for their global-memory-bandwidth `read` row.
//
// The probe is each backend's (its memory_bandwidth.cpp): a matrix-vector
// product against a resident weight, the shape of generating a token.  The
// weight doubles from 64 MB to 4 GB, each rung times one run whole, and the
// reading is the slope of time over bytes once it is straight:
//
//   S_k      64 MB << k, while the backend says the rung fits (its *HeldBytes()
//            against memoryBudget()), its build is predicted inside the create
//            bound and the last one was no compile cliff
//            (kMlStreamCreateGrowthMax), and on a GPU one run inside
//            gpuRunCapUs()
//   t_k      one run at S_k
//   b_k      (S_k - S_{k-1}) / (t_k - t_{k-1}), the marginal rate
//   plateau  the first k at which b_{k-1} and b_k, from three rungs timed in a
//            row, agree within kMlStreamPlateauTie, and the bytes at their slope
//            are most of the run (kMlStreamMinByteShare)
//   reading  (S_k - S_{k-2}) / (t_k - t_{k-2}), the slope over the plateau
//
// No floor is taken off.  A cost every run pays is the same at every rung and
// cancels in the difference, where a floor graph can land on another unit (Core
// ML's planner keeps a small one off the Neural Engine) or cost as much as a
// rung (a 13.5 TB/s "rate" on LiteRT's WebGPU).  A cache cannot inflate the
// reading either: a rung still partly cached has the smaller time, which makes
// the next marginal rate lower, and a part of the weight kept across runs
// cancels like any fixed cost.  So the plateau finds main memory without being
// told where it is, and a ladder that ends with none is a skip that names its
// last marginal rates and what ended it.
//
// The slope holds only while the rungs run one program on more bytes, so every
// rung has the same depth, kMlStreamDepth, and doubles the weight's output rows
// (mlStreamRungShape).  A runtime picks its kernel and how many threads share
// it from the shape: Core ML's CPU unit (BNNS, M1 Pro, macOS 27.2.1) runs a
// matrix-vector product on one thread below a 16384-deep reduction and on four
// from 32768, so a weight kept square as it doubled crossed from one core's 44
// GB/s, which the plateau took for main memory, to four cores' rate.
//
// Bytes are the weight's at its stored width, the decode row's rule.  The
// vectors are not counted: the input is the same at every rung and cancels, and
// the output is 1/kMlStreamDepth of the weight.
//
// Spellings of the probe race (MultiFormRace, form_race.h): element widths, a
// matmul against a 1x1 convolution, Core ML's weight layouts.  Each form climbs
// a ladder of its own and stops at its plateau, the race settles on the
// marginal rates the forms read at the same rung, where the bytes are most of
// the run (kMlStreamMinByteShare), and the row is the best plateau any form
// reached, naming that form.

#include <common/diagnostics.h>
#include <common/form_race.h>
#include <common/host_resources.h>
#include <common/logger.h>
#include <common/ml/ml_build.h>
#include <common/ml/ml_ladder.h>
#include <common/reading_id.h>
#include <common/run_cancel.h>
#include <common/run_document.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace xpupeak
{

constexpr uint64_t kMlStreamFirstBytes = 64ull << 20;   // the first rung
constexpr int kMlStreamRungs = 7;                       // 64 MB .. 4 GB
constexpr double kMlStreamPlateauTie = 1.10;            // two marginal rates that agree

// The least of a run that its bytes, at a slope, must account for before that
// slope is a reading or a race is settled on it: half.  The rest is the cost
// every run pays, which cancels only as far as it is the same at each rung.
// Where it is most of the run, a small change in it is as large as the time the
// bytes add, and two slopes can agree on nothing.  A GPU still raising its
// clocks over the short first rungs changes it: Windows ML on an RTX 4060 read
// 453 and 486 GB/s from 64 to 256 MB, 42% of the run, on a card whose memory
// moves 272, while another form read 260 from 256 MB to 1 GB, 93% of it.
constexpr double kMlStreamMinByteShare = 0.5;

// A form that has timed nothing climbs past a refusal only this far (64, 128
// and 256 MB).  A planner keeps small work off a unit that takes larger --
// Core ML gives the Neural Engine a 128 MB matrix-vector product and keeps an
// 8 MB one on the CPU -- but a unit that refused 256 MB refuses the shape,
// and each further try is one more compile of a larger model.
constexpr int kMlStreamRefusalRungs = 3;

// Doubling the weight doubles the bytes a run streams, so one run of the next
// rung is predicted at twice this one's -- an over-estimate by the fixed cost
// it carries, the safe side of a bound.
constexpr double kMlStreamRunGrowth = 2.0;

inline uint64_t mlStreamRungBytes(int k)
{
  return kMlStreamFirstBytes << k;
}

// The reduction every rung's product has: deep enough that a runtime which
// splits the reduction across threads has it to split from the first rung, and
// shallow enough that the first rung, 64 MB of fp32, still has 512 output rows
// to split.
constexpr int64_t kMlStreamDepth = 32768;

// The [K, N] weight of `bytes` at `elemBytes` an element: K is
// kMlStreamDepth at every rung, N what the bytes leave.
inline void mlStreamRungShape(uint64_t bytes, uint64_t elemBytes, int64_t &K, int64_t &N)
{
  K = kMlStreamDepth;
  N = (int64_t)(bytes / elemBytes / (uint64_t)kMlStreamDepth);
}

// The most a build may grow from one rung to the next and still predict the one
// after.  Twice the weight is twice the bytes a compiler reads, copies and lays
// out, so a build that grew past 4x is doing something else, which no growth
// carried forward bounds.  That compile cliff ends the form's ladder after the
// rung it was seen at, before a larger model is built, as kMlCreateGrowthFactor
// ends a conv ladder (ml_ladder.h).
//
// The one seen: a matmul whose resident weight is stored [in, out].  Every Core
// ML compiler on an M1 Pro (macOS 27.2.1) rewrites it to [out, in] on the CPU
// -- MPSGraph's CanonicalizeMatMulTransposeConstantRHS through BNNS,
// single-threaded, and the CPU unit's BNNS graph compiler alike -- and then
// runs exactly the [out, in] form's program, at its rate.  The GPU built 1 GB
// and 2 GB in 4.6 and 36 s, and its 4 GB build sat in the fold for 50 minutes
// at a 14 GB peak footprint without returning.  The CPU's did not return
// either.
constexpr double kMlStreamCreateGrowthMax = 4.0;

// The next rung's build, predicted from the last two.  A rung is twice the
// weight, half the step of a matmul ladder's doubled dimension
// (mlPredictCreateUs, ml_ladder.h), and the same rule at half its exponent:
// 2x until a build is past kMlCreateGrowthFloor, then the growth already
// seen, at least 2x.  A growth past kMlStreamCreateGrowthMax never reaches
// here: it ended the ladder.
inline double mlStreamPredictCreateUs(double prevUs, double prevPrevUs)
{
  double growth = 2.0;
  if (prevPrevUs > 0.0 && prevUs > kMlCreateGrowthFloor)
  {
    growth = prevUs / prevPrevUs;
    growth = growth < 2.0 ? 2.0 : (growth > kMlStreamCreateGrowthMax ? kMlStreamCreateGrowthMax : growth);
  }
  return prevUs * growth;
}

// Whether `buildUs`, the build of the rung after one built in `prevUs`, is a
// compile cliff (kMlStreamCreateGrowthMax).  A ratio means something only
// once the build is past kMlCreateGrowthFloor.
inline bool mlStreamCreateCliff(double buildUs, double prevUs)
{
  return prevUs > 0.0 && buildUs > kMlCreateGrowthFloor &&
         buildUs > prevUs * kMlStreamCreateGrowthMax;
}

// The budget one rung's timed batch is sized against: the mean of a second's
// runs, or the probe alone when one takes that long.
constexpr unsigned int kMlStreamRungBudgetUs = 1000000;

// The memory gate's ceiling, for a host whose memory cannot be read: the
// 4 GB top rung as the most a held session could need.  Anywhere memory is
// known, memoryBudget()'s quarter of it is the bound.
constexpr uint64_t kMlStreamBudgetCeiling = 16ull << 30;

// Why a rung does not fit that gate, or empty when it does: `held` is what
// the backend counts its `holder` ("a model", "a session") to hold.  The
// weight is held as any constant is, and the vectors are nothing beside it.
inline std::string mlStreamOverBudget(const char *holder, uint64_t held)
{
  const uint64_t budget = memoryBudget(kMlStreamBudgetCeiling);
  if (held <= budget)
    return std::string();
  return std::string(holder) + " would hold " + std::to_string(held >> 20) + " MB of a " +
         std::to_string(budget >> 20) + " MB memory budget";
}

// What a backend's timing callback returns for one rung in one form.  It
// builds through xpupeak::MlBuild with the plan the ladder hands it, and
// says what the guard said.
struct MlStreamTiming
{
  double us = -1.0;      // one run, timed as every ML rung is; <= 0 when there is none
  double buildUs = 0.0;  // building the session, for the next rung's plan and a tied race
  // When there is no timing: Unsupported, the runtime declined the graph or
  // its placement; Error, it took the graph and the run failed.  And why, in
  // the runtime's own words.
  ResultStatus status = ResultStatus::Unsupported;
  std::string reason;
  bool refused = false;   // the guard refused the build unmade; `reason` is its
  std::string overran;    // the guard's reason when the build went past its cap
};

// The guard's verdict on a rung's build, filled into `t`: true when the build
// was refused and `t` is the whole answer.
inline bool mlStreamRefused(const MlBuild &b, MlStreamTiming &t)
{
  if (!b.refused())
    return false;
  t.refused = true;
  t.status = b.status();
  t.reason = b.reason();
  return true;
}

// The bounds a rung is held to besides memory, each 0 for none.
struct MlStreamBounds
{
  double createUs = 0.0;  // one session's build (kMlMaxChainCreateUs, kOnnxMaxCreateUs)
  double runUs = 0.0;     // one run (gpuRunCapUs())
};

// What the ladder found.  With a plateau: the reading, the form that reached
// it, and the rungs and marginal rates that make it.  Without: the status and
// the reason of the row's skip.
struct MlStreamResult
{
  bool measured = false;
  bool cancelled = false;   // --cancel (the GUI's Stop) ended it: nothing to file
  size_t form = 0;
  double bps = 0.0;
  uint64_t fromBytes = 0;   // S_{k-2}
  uint64_t toBytes = 0;     // S_k
  double marginalBps[2] = {0.0, 0.0};   // b_{k-1}, b_k
  ResultStatus status = ResultStatus::Ok;
  std::string reason;
};

// "64 MB", "1 GB": a rung's size, in the binary units its weights fill.
inline std::string mlStreamBytesText(uint64_t bytes)
{
  char buf[32];
  if (bytes >= (1ull << 30) && bytes % (1ull << 30) == 0)
    std::snprintf(buf, sizeof(buf), "%llu GB", (unsigned long long)(bytes >> 30));
  else
    std::snprintf(buf, sizeof(buf), "%llu MB", (unsigned long long)(bytes >> 20));
  return buf;
}

// "412 GB/s", "50.1 GB/s", "1.11 TB/s".
inline std::string mlStreamRateText(double bps)
{
  char buf[32];
  const double g = bps / 1.0e9;
  if (g >= 1000.0)
    std::snprintf(buf, sizeof(buf), "%.2f TB/s", g / 1000.0);
  else if (g >= 100.0)
    std::snprintf(buf, sizeof(buf), "%.0f GB/s", g);
  else if (g >= 10.0)
    std::snprintf(buf, sizeof(buf), "%.1f GB/s", g);
  else
    std::snprintf(buf, sizeof(buf), "%.2f GB/s", g);
  return buf;
}

// The reading's description, naming the rungs it was read between.
inline std::string mlStreamNote(const MlStreamResult &r)
{
  return "Main-memory read rate of a resident weight through a matrix-vector product: the "
         "slope of one run's time between " +
         mlStreamBytesText(r.fromBytes) + " and " + mlStreamBytesText(r.toBytes) +
         " of weights, where two marginal rates (" + mlStreamRateText(r.marginalBps[0]) +
         ", " + mlStreamRateText(r.marginalBps[1]) +
         ") agree, so a cost every run pays and any cache are left out.";
}

namespace ml_stream_detail
{

struct Ladder
{
  std::vector<double> us = std::vector<double>(kMlStreamRungs, -1.0);
  std::vector<double> buildUs = std::vector<double>(kMlStreamRungs, 0.0);
  bool climbing = true;
  bool timed = false;       // some rung was timed
  int plateau = -1;         // k of the plateau
  std::string ended;        // what ended the ladder, with no plateau
  ResultStatus failStatus = ResultStatus::Unsupported;
  std::string failReason;   // the latest refusal, for a ladder that timed nothing
};

inline double marginal(const Ladder &l, int k)
{
  if (k < 1 || l.us[k] <= 0.0 || l.us[k - 1] <= 0.0 || l.us[k] <= l.us[k - 1])
    return 0.0;
  return (double)(mlStreamRungBytes(k) - mlStreamRungBytes(k - 1)) /
         ((l.us[k] - l.us[k - 1]) * 1.0e-6);
}

// The share of rung k's run that reading its bytes at `bps` takes.
inline double byteShare(const Ladder &l, int k, double bps)
{
  if (bps <= 0.0 || l.us[k] <= 0.0)
    return 0.0;
  return (double)mlStreamRungBytes(k) / (bps * 1.0e-6) / l.us[k];
}

// The slope from rung k-2 to k, over two marginal rates.
inline double slope(const Ladder &l, int k)
{
  return (double)(mlStreamRungBytes(k) - mlStreamRungBytes(k - 2)) /
         ((l.us[k] - l.us[k - 2]) * 1.0e-6);
}

inline bool agree(double a, double b)
{
  if (a <= 0.0 || b <= 0.0)
    return false;
  return (a > b ? a / b : b / a) <= kMlStreamPlateauTie;
}

// "the last marginal rates were 412 GB/s (256 MB to 512 MB) and 520 GB/s
// (512 MB to 1 GB)", or as many as there were.
inline std::string lastRates(const Ladder &l)
{
  int k = kMlStreamRungs - 1;
  while (k >= 0 && l.us[k] <= 0.0)
    k--;
  std::vector<int> ks;
  for (int j = k; j >= 1 && ks.size() < 2 && l.us[j - 1] > 0.0; j--)
    ks.insert(ks.begin(), j);
  auto one = [&](int j) {
    const double b = marginal(l, j);
    return (b > 0.0 ? mlStreamRateText(b) : std::string("no rise in time")) + " (" +
           mlStreamBytesText(mlStreamRungBytes(j - 1)) + " to " +
           mlStreamBytesText(mlStreamRungBytes(j)) + ")";
  };
  if (ks.empty())
    return "no marginal rate (" + mlStreamBytesText(mlStreamRungBytes(k < 0 ? 0 : k)) +
           " alone was timed)";
  if (ks.size() == 1)
    return "one marginal rate, " + one(ks[0]);
  std::string text = "the last marginal rates were " + one(ks[0]) + " and " + one(ks[1]);
  // Two that agree are no plateau where the run is mostly its fixed cost.
  if (agree(marginal(l, ks[0]), marginal(l, ks[1])))
    text += ", at which the bytes are " + std::to_string((int)(byteShare(l, ks[1], slope(l, ks[1])) * 100.0)) +
            "% of a run, too few to tell from the cost every run pays";
  return text;
}

// "2.4 s", "180 ms".
inline std::string seconds(double us)
{
  char buf[32];
  if (us >= 1.0e6)
    std::snprintf(buf, sizeof(buf), "%.1f s", us * 1.0e-6);
  else
    std::snprintf(buf, sizeof(buf), "%.0f ms", us * 1.0e-3);
  return buf;
}

} // namespace ml_stream_detail

// Climb the ladder in every form and report the best plateau.
//
//   forms   the spellings' names, as the row's `form` will say them; one is
//           a ladder with nothing to race
//   bounds  the create and run bounds
//   time    MlStreamTiming(uint64_t bytes, size_t form, const MlBuildPlan &plan):
//           build the probe with `bytes` of weights in `form` through
//           MlBuild under `plan`, prove where it runs, and time one run
//   fits    std::string(uint64_t bytes, size_t form): empty when the rung fits
//           the memory budget, else why not, which ends that form's ladder
//   tag     the device, for --verbose
template <class Time, class Fits>
MlStreamResult mlStreamPlateau(const std::vector<std::string> &forms, const MlStreamBounds &bounds,
                               Time &&time, Fits &&fits, const char *tag)
{
  using namespace ml_stream_detail;
  MlStreamResult res;
  const size_t n = forms.size();
  std::vector<Ladder> lad(n);
  MultiFormRace race(n);

  for (int k = 0; k < kMlStreamRungs; k++)
  {
    if (cancelRequested())
    {
      res.cancelled = true;
      return res;
    }
    const uint64_t bytes = mlStreamRungBytes(k);
    const std::string at = mlStreamBytesText(bytes);
    std::vector<double> rate(n, 0.0), build(n, 0.0);
    bool anyClimbing = false;
    for (size_t f = 0; f < n; f++)
    {
      Ladder &l = lad[f];
      if (!l.climbing || !race.runs(f))
        continue;
      auto end = [&](const std::string &why) {
        l.climbing = false;
        l.ended = why;
        XPUPEAK_VLOG("memory-bandwidth[%s]: %s ends: %s\n", tag, forms[f].c_str(), why.c_str());
      };
      const std::string tooBig = fits(bytes, f);
      if (!tooBig.empty())
      {
        end("the ladder ended at " + at + ": " + tooBig);
        continue;
      }
      if (k > 0 && l.us[k - 1] > 0.0)
      {
        const double runUs = l.us[k - 1] * kMlStreamRunGrowth;
        if (bounds.runUs > 0.0 && runUs > bounds.runUs)
        {
          end("the ladder ended at " + at + ": one run is predicted at " + seconds(runUs) +
              ", past the " + seconds(bounds.runUs) + " bound on one GPU run");
          continue;
        }
      }

      // The build's plan: the last two rungs' builds predict it, and the
      // first rung timed is a first build.
      const MlBuildPlan plan =
          (k > 0 && l.us[k - 1] > 0.0)
              ? MlBuildPlan::predicted(
                    mlStreamPredictCreateUs(l.buildUs[k - 1], k > 1 ? l.buildUs[k - 2] : 0.0),
                    bounds.createUs)
              : MlBuildPlan::first(bounds.createUs);
      const MlStreamTiming m = time(bytes, f, plan);
      if (m.refused)
      {
        end("the ladder ended at " + at + ": " + m.reason);
        continue;
      }
      anyClimbing = true;
      if (m.us <= 0.0)
      {
        const std::string why = m.reason.empty() ? std::string("the run failed") : m.reason;
        XPUPEAK_VLOG("memory-bandwidth[%s]: %s %s: %s\n", tag, forms[f].c_str(), at.c_str(), why.c_str());
        // A planner that keeps small work off a unit is not a unit that
        // cannot take it: below its first timed rung a refusal is climbed
        // past (include/common/ml/AGENTS.md), as far as
        // kMlStreamRefusalRungs.  Past it, or for a run that failed, the
        // ladder ends.
        if (!l.timed)
        {
          l.failStatus = m.status;
          l.failReason = why;
          if (m.status == ResultStatus::Unsupported && k + 1 < kMlStreamRefusalRungs)
            continue;
        }
        end("the ladder ended at " + at + ": " + why);
        continue;
      }
      l.timed = true;
      l.us[k] = m.us;
      l.buildUs[k] = m.buildUs;
      const double b = marginal(l, k);
      XPUPEAK_VLOG("memory-bandwidth[%s]: %s %s: %.1f us a run, build %.2f s, marginal %s\n", tag,
                   forms[f].c_str(), at.c_str(), m.us, m.buildUs * 1.0e-6,
                   b > 0.0 ? mlStreamRateText(b).c_str() : "-");
      if (byteShare(l, k, b) >= kMlStreamMinByteShare)
      {
        rate[f] = b;
        build[f] = m.buildUs;
      }
      if (k >= 2 && agree(marginal(l, k - 1), b) && byteShare(l, k, slope(l, k)) >= kMlStreamMinByteShare)
      {
        l.plateau = k;
        l.climbing = false;
        XPUPEAK_VLOG("memory-bandwidth[%s]: %s plateau %s to %s\n", tag, forms[f].c_str(),
                     mlStreamBytesText(mlStreamRungBytes(k - 2)).c_str(), at.c_str());
        continue;
      }
      // A rung timed past a bound, or built over a compile cliff, keeps its
      // reading and ends the ladder.
      if (bounds.runUs > 0.0 && m.us > bounds.runUs)
        end("the ladder ended after " + at + ", whose run took " + seconds(m.us) + ", past the " +
            seconds(bounds.runUs) + " bound on one GPU run");
      else if (!m.overran.empty())
        end("the ladder ended after " + at + ": " + m.overran);
      else if (k > 0 && mlStreamCreateCliff(m.buildUs, l.buildUs[k - 1]))
      {
        char growth[16];
        std::snprintf(growth, sizeof(growth), "%.1fx", m.buildUs / l.buildUs[k - 1]);
        end("the ladder ended after " + at + ", whose build took " + seconds(m.buildUs) + ", " +
            growth + " the " + mlStreamBytesText(mlStreamRungBytes(k - 1)) +
            " build's: a compile cliff, past which no build is predicted");
      }
    }
    if (!anyClimbing)
      break;

    std::vector<bool> wasOpen(n);
    for (size_t f = 0; f < n; f++)
      wasOpen[f] = race.runs(f);
    race.settle(rate, build);
    for (size_t f = 0; f < n; f++)
      if (wasOpen[f] && !race.runs(f))
        XPUPEAK_VLOG("memory-bandwidth[%s]: the race drops %s at %s\n", tag, forms[f].c_str(), at.c_str());
  }
  for (Ladder &l : lad)
    if (l.climbing && l.plateau < 0 && l.ended.empty())
      l.ended = "the ladder ended at its last rung, " +
                mlStreamBytesText(mlStreamRungBytes(kMlStreamRungs - 1));

  // The best plateau any form reached.
  for (size_t f = 0; f < n; f++)
  {
    const Ladder &l = lad[f];
    if (l.plateau < 0)
      continue;
    const int k = l.plateau;
    const double bps = slope(l, k);
    if (res.measured && bps <= res.bps)
      continue;
    res.measured = true;
    res.form = f;
    res.bps = bps;
    res.fromBytes = mlStreamRungBytes(k - 2);
    res.toBytes = mlStreamRungBytes(k);
    res.marginalBps[0] = marginal(l, k - 1);
    res.marginalBps[1] = marginal(l, k);
  }
  if (res.measured)
  {
    XPUPEAK_VLOG("memory-bandwidth[%s]: %s reads %s\n", tag, forms[res.form].c_str(),
                 mlStreamRateText(res.bps).c_str());
    return res;
  }

  // No plateau.  A form that timed something says what its ladder read and
  // what ended it; one that timed nothing gives the runtime's words.  Forms
  // the race dropped lost to one still in it, and are not mentioned.
  // When every form was refused for the same reason it is given once.
  std::string timedWhy;
  std::vector<std::pair<std::string, std::string>> refusals;   // form, reason
  bool anyError = false;
  for (size_t f = 0; f < n; f++)
  {
    const Ladder &l = lad[f];
    if (l.timed && !race.runs(f))
      continue;
    if (l.timed)
      timedWhy += (timedWhy.empty() ? "" : "; ") + (n > 1 ? forms[f] + ": " : std::string()) +
                  lastRates(l) + ", and " + l.ended;
    else
    {
      anyError = anyError || l.failStatus == ResultStatus::Error;
      // A ladder the memory budget ended before its first rung has no
      // refusal of its own: what ended it is the reason.
      refusals.emplace_back(forms[f], l.failReason.empty() ? l.ended : l.failReason);
    }
  }
  if (!timedWhy.empty())
  {
    res.status = ResultStatus::Unsupported;
    res.reason = "no main-memory plateau: " + timedWhy;
  }
  else
  {
    bool same = true;
    for (const auto &r : refusals)
      same = same && r.second == refusals.front().second;
    std::string why;
    for (const auto &r : refusals)
    {
      if (same)
      {
        why = r.second;
        break;
      }
      why += (why.empty() ? "" : "; ") + r.first + ": " + r.second;
    }
    res.status = anyError ? ResultStatus::Error : ResultStatus::Unsupported;
    res.reason = why.empty() ? std::string("no rung could be built") : why;
  }
  XPUPEAK_VLOG("memory-bandwidth[%s]: %s\n", tag, res.reason.c_str());
  return res;
}

// The test's header: `through` is what the weight is read through ("Core
// ML"), `weight` what it is ("fp16 weight").
inline logger::TestSpec mlStreamSpec(const std::string &through, const std::string &weight)
{
  logger::TestSpec spec{"bps",
                        "Main-memory read rate through " + through +
                            ": a matrix-vector product against a resident " + weight +
                            ", the shape of generating a token, timed as the weight doubles until time "
                            "over bytes is a straight line.",
                        TestShape::Heterogeneous, "operation"};
  spec.dims = {{Dim::Op, dim::Op::Read}};
  return spec;
}

// The whole test in its open scope: climb (mlStreamPlateau, whose arguments
// these are), then file the row, its `form` the name of the one that won, or
// its skip.  Closes the test.
template <class Time, class Fits>
void mlStreamRow(logger::TestScope &test, const std::vector<std::string> &forms, const MlStreamBounds &bounds,
                 Time &&time, Fits &&fits, const char *tag)
{
  const MlStreamResult r = mlStreamPlateau(forms, bounds, std::forward<Time>(time), std::forward<Fits>(fits), tag);
  Dims dims{{Dim::Op, dim::Op::Read}};
  const std::string id = readingId(dims, {Dim::Op});
  if (r.measured)
  {
    dims.set({Dim::Form, forms[r.form]});
    test.emit(id, (float)r.bps, mlStreamNote(r).c_str(), dims);
  }
  else if (!r.cancelled)
    test.skip(id, r.status, r.reason,
              "Main-memory read rate of a resident weight through a matrix-vector product.", dims);
  test.end();
}

} // namespace xpupeak

#endif // XPUPEAK_ML_STREAM_H
