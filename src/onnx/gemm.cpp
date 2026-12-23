#ifdef ENABLE_ONNX

// gemm: MatMul peak through an ONNX Runtime execution provider.
//
// Both operands are model constants and the result is reduced to a single
// row, so nothing large crosses the host boundary per run.  That shape is
// forced by discrete GPUs: with A as a graph input and C returned to the
// host, an RTX 5060 reported 15 TFLOPS for fp16 while a whole transformer
// block -- whose weights are resident -- reached 28 on the same device.  The
// peak was measuring PCIe.  On unified-memory devices the difference is
// small, but the graph is identical everywhere so the rows stay comparable.
//
// A graph of constants is a constant expression, though, and a vendor
// compiler is entitled to evaluate it while it builds: QNN and OpenVINO
// both did, and their timed runs measured dispatch.  So a runtime scalar
// scales the activation operand *before* the multiply wherever the probe
// finds that costs nothing but one elementwise pass (see OnnxLiveShape and
// onnx_probe.cpp); the result-scaled form survives where no live operand
// builds, and there the fold check below stands guard over it.
//
// Every row but NVFP4 is a chain: sixteen distinct square layers in one
// graph, each one's product the next one's activations.  One multiply per
// dispatch measured what surrounds the multiply as much as the multiply.  On
// QNN's HTP, whose profiler counts cycles per operation, the pass that keeps
// a single int8 8192-cube live and the reduction that brings its row back
// took 48% of the run -- the multiply itself at 26 TOPS inside a row that
// read 13 -- while sixteen layers per dispatch read 29 TOPS with each layer
// at 35.  The Neural Engine gained 25% the same way, ONNX Runtime's CPU 13%,
// the Adreno 6%.  A chain is also how a model runs.  Most of what still
// separated the 29 from the 35 was that same live pass, 13% of the chain,
// which is why a live chain now runs it over a narrow seed (OnnxLiveSeed):
// the same HTP then read 35 TOPS int8 and 10.2 TFLOPS fp16, from 29.4 and
// 9.05.
//
// One test, `gemm`: the same chained model in every arithmetic type the
// provider accepts, the int8 one raced with its layers spelled as 1x1
// convolutions (kIntVariants says why).  The int8 QDQ reading is measured
// in ops rather than flops and carries that unit itself.  int8 is
// the dtype most NPUs are actually built for, so an NPU whose only measured
// readings are the int8 ones is the expected shape, not a gap.  The
// weight-only formats have no row here (gemm_setup.h): their arithmetic is
// fp16's, and where their bytes matter is the transformer block's decode.
//
// Accepting a type is not multiplying in it, and a timing cannot tell.  So a
// row quantized on both sides is timed only in a live shape whose answer
// proves the format's arithmetic (OnnxPeak::proof, proof.cpp), an fp16 or
// bf16 one only where nothing says the multiply ran wider
// (onnxWidenedReason), and its `acc` names the type its products were added
// up in.

#include "onnx_peak.h"
#include "gemm_setup.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/ml/ml_gemm.h>
#include <common/reading_id.h>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace onnxgemm;
using namespace xpupeak::ml_gemm;
using xpupeak::Dim;

namespace
{

  // The operands alone are also capped by protobuf.  An ONNX model is a
  // protobuf message, whose serialized size cannot exceed 2 GiB, and the
  // weights live inside it as initializers -- so a size the machine has
  // memory for can still be unbuildable.  Operands of 2 GiB draw ORT's "Model
  // data size exceeds maximum supported size (2GB)", which is a property of
  // the format rather than of the device and does not belong in a memory
  // budget.  The slack leaves room for the graph around the weights.
  constexpr uint64_t kProtobufCeiling = (2ull << 30) - (64ull << 20);

  // Taller activations against narrower layers, after the square ladder.  A
  // square rung's weights grow with its activations, D^2 a layer, so past
  // some width they stop fitting a GPU's cache and the multiply waits on
  // memory: on an Arc A380 OpenVINO's fp16 kernels read 21 TFLOPS at
  // 2048-wide layers (8 MB of weights each against a 4 MB cache) and 15 at
  // 4096, but 26.7 at 1024-wide layers fed 32768 rows -- 87% of the card's
  // register-only matrix rate -- while 8192 rows against the 2048-wide layers
  // read 20.8, so it is the weights' size and not the rows that does it.  So
  // where the square ladder fell more than this share short of its best at a
  // width above the best -- that cliff's signature -- it tries layers half
  // as wide fed four times the rows (the best rung's own multiply-adds, so
  // its run time), stops there if that is slower than the square best, and
  // otherwise doubles the rows the way the square ladder climbs
  // (kOnnxPlateauGain, one grace).  A ladder that stopped
  // still rising has no cliff to step around, and its best rung is its
  // slowest: a tall one there costs a compile and a budget for nothing -- on
  // ONNX Runtime's CPU provider, whose best rungs take half a minute a run,
  // minutes.
  constexpr double kTallCliffShare = 0.9;
  constexpr int64_t kMinTallDim = 512;       // the narrowest tall layer
  constexpr int64_t kMaxTallRowsPerDim = 16; // rows up to 16x the best width

  // How a reduction view reads in this test's messages.
  const char *viewNameFor(OnnxReduceView v)
  {
    switch (v)
    {
    case OnnxReduceView::Rows:    return "down the columns";
    case OnnxReduceView::Rank4:   return "through a rank-4 view";
    case OnnxReduceView::TwoStep: return "along the rows, then down";
    }
    return "?";
  }

  // What one ladder -- one variant in one live shape -- found, or why it has
  // no reading (LadderFailure).
  struct Found : LadderFailure
  {
    double best = 0.0;
    int64_t bestDim = 0;
    // Rows of activations at the best rung: 0 for a square one, else a tall
    // rung's (kTallCliffShare).
    int64_t bestRows = 0;
    int64_t firstDim = 0;   // the first measured size
    // Set by the folding guards; drives the paired suppression in
    // runNumericError (see onnx_probe.h).
    bool folded = false;
    std::string depthClause;   // where a quantized answer's proof stops (xpupeak::depthClause)
    // Sizes the provider's runtime sent elsewhere (onnx_session.h,
    // offDevice): below the first measured rung the ladder climbs past
    // them, above it they end the ladder, and the row says both.
    int offDeviceBelow = 0;
    int64_t offDeviceAbove = 0;
    // The first measured size reduced through the rank-4 view, or 0.
    int64_t rank4From = 0;

    // Withholds the whole row, whatever was measured.
    void voided(const std::string &why)
    {
      best = 0.0;
      bestRows = 0;
      firstErr = why;
      errStatus = ResultStatus::Error;
    }
  };

  // ── One ladder ───────────────────────────────────────────────────────────

  // One variant's ladder in one live shape: square layers doubling in width
  // (climbSquare), then, where those fell off, narrower ones under taller
  // activations (climbTall).
  struct Ladder
  {
    Ladder(const OnnxPeak &onPeak, const OrtRuntime &onRt, const onnx_ep_info_t &onEp, const Variant &ofV,
           const OnnxProbeResult &probe, OnnxLiveShape inShape, int layerCount, double capUs)
        : peak(onPeak), rt(onRt), ep(onEp), v(ofV), pr(probe), shape(inShape), layers(layerCount),
          runCapUs(capUs), foldable(inShape == OnnxLiveShape::ResultScaled),
          tag("gemm[" + onEp.providerKey + "/" + ofV.label + "]")
    {
    }

    // `upTo` is the widest a quantized answer was proven over.  `rowView` is
    // the row's and sticks: it starts as the view the probe raced
    // (onnxGemmReduceView), and one refused at some size falls back -- TwoStep
    // to the column maxima, those to the rank-4 view -- for every size after.
    // A rank-4 fallback is remembered for every later graph on the provider
    // (onnxPrefersRank4Reduce).
    Found climb(int64_t upTo, OnnxReduceView &rowView);

    // A rung's session and what building it cost.
    struct Built
    {
      GemmSetup g;            // no session where it could not be built: g.error says why
      double us = 0.0;
      bool refused = false;   // predicted past the cap, never built (MlBuild)
      bool overran = false;   // built, past the cap
      bool retried = false;   // refused, and refused again in every other view, each logged
    };
    // A rung as it was timed.
    struct Timed
    {
      double probeUs = -1.0, us = -1.0;   // one run and the mean run, <= 0 where one failed
      std::string wrong;                  // what the runs computed, where that is not finite
    };
    // What a rung would hold.
    struct Memory
    {
      uint64_t operands = 0;    // the model's own
      uint64_t held = 0;        // the session's, with every layer's output (onnxHeldBytes)
      std::string onDevice;     // why a provider with memory of its own cannot take it
    };
    struct Rung
    {
      int64_t dim;
      double rate, buildUs;
    };

    // The steps, in the order a rung takes them.
    void timeScout();
    void climbSquare(int64_t upTo);
    Memory memoryOf(int64_t dim, int64_t rows = 0) const;
    bool fitsMemory(int64_t dim) const;
    bool quickEnough(int64_t dim);
    Built buildRung(int64_t dim);
    Built buildIn(OnnxReduceView rv, int64_t dim);
    void retryReduction(int64_t dim, Built &b);
    bool climbsPast(int64_t dim, const Built &b);
    Timed timeRung(GemmSetup &g, const std::string &where);
    bool foldedAt(int64_t dim, double us);
    bool goesOn(int64_t dim, double rate, double us, double buildUs);
    bool measuredPastCap(int64_t dim, double probeUs) const;
    void checkWholeLadder();
    bool fellOff() const;
    void climbTall();
    bool tallGoesOn(int64_t dim, int64_t rows, double rate);

    GemmSetup make(int64_t dim, OnnxReduceView rv, int64_t rows = 0) const
    {
      return makeSetup(rt, ep, v, dim, /*profile=*/false, pr.actDtype, pr.reduceInFloat, pr.wgtDtype, shape,
                       /*verifyPlacement=*/true, rv, layers, rows);
    }
    // What a size is called in this ladder's messages.
    std::string sizeName(int64_t dim) const
    {
      return "a " + std::to_string(dim) + (layers > 1 ? "-wide chain" : "-cube multiply");
    }
    // A rung that fails is logged whatever the row ends up saying.  Above a
    // measured rung the row publishes the rungs below it, and the failure
    // would leave no trace of its own: an S24's WebGPU provider timed 1024
    // and 2048 and lost its device at 4096, and only the runtime's log said
    // so.
    void logFailure(int64_t dim, const char *what, const std::string &why) const
    {
      XPUPEAK_VLOG("%s: %lld^3 x%d %s: %s\n", tag.c_str(), (long long)dim, layers, what,
                   why.empty() ? "no reason given" : why.c_str());
    }

    const OnnxPeak &peak;
    const OrtRuntime &rt;
    const onnx_ep_info_t &ep;
    const Variant &v;
    const OnnxProbeResult &pr;
    const OnnxLiveShape shape;
    const int layers;
    const double runCapUs;   // the longest one run may hold a GPU (gpuRunCapUs), 0 elsewhere
    // Whether a compiler could evaluate the product while it builds.  The live
    // shapes cannot fold, so their ladders are never second-guessed.
    const bool foldable;
    const std::string tag;   // of its log lines

    // Where the climb is.
    Found found;
    OnnxReduceView view = OnnxReduceView::Rows;
    int64_t startDim = kMinDim;
    int rungs = 0;
    double lastRate = 0.0;    // operations per microsecond, which predicts the next size
    ChainBuilds builds;
    LadderPeak top;
    FoldCheck folds;
    bool endedOnWork = false; // memory or measured time ended it: real work happened
    // Every measured square rung, for the tall ones: whether the ladder fell
    // off past its best, and what the best one took to build.
    std::vector<Rung> measured;
    int tallStrikes = 0;      // tall rungs in a row that gained too little
  };

  Found Ladder::climb(int64_t upTo, OnnxReduceView &rowView)
  {
    // A foldable graph keeps the column maxima.  Its product is a constant,
    // and reduced to one value it is a constant small enough for a compiler
    // to evaluate while it builds: TensorRT did exactly that to NVFP4's
    // single result-scaled multiply on an RTX 5060 -- 59 us at 1024 against
    // a 55 us submission, a rung the column maxima had timed at 24 TFLOPS on
    // the way to 238 -- and folds none of the row-shaped forms.  A live shape
    // has nothing constant to evaluate, so the race decides there.
    view = (foldable && rowView == OnnxReduceView::TwoStep) ? OnnxReduceView::Rows : rowView;

    timeScout();
    climbSquare(upTo);
    checkWholeLadder();
    if (fellOff())
      climbTall();

    // A fallback this ladder took holds for the row's later shapes; the
    // foldable shape's own column maxima do not replace the raced view.
    if (!foldable || view == OnnxReduceView::Rank4)
      rowView = view;
    if (found.best <= 0.0)
      found.bestDim = 0;
    return found;
  }

  // ── The square ladder ────────────────────────────────────────────────────

  // The first rung is predicted from a kScoutDim chain (mlLadderScouts).  A
  // scout that cannot be built or run leaves it unpredicted, as it is on an
  // NPU.
  void Ladder::timeScout()
  {
    if (!mlLadderScouts(ep.deviceType) || xpupeak::cancelRequested())
      return;
    GemmSetup s;
    xpupeak::MlBuild b({"gemm", v.label, std::to_string(kScoutDim) + "^3 x" + std::to_string(layers) + " scout",
                        xpupeak::mlChainSize(v.label, (double)kScoutDim, (double)kScoutDim, layers)},
                       xpupeak::MlBuildPlan::first(kOnnxMaxCreateUs));
    if (b.run([&] {
          s = make(kScoutDim, view);
          return s.session != nullptr;
        }))
      builds.scoutUs = b.us();
    double us = 0.0;
    if (s.session && timeRuns(rt, s, 1) > 0.0) // compile + warmup
      us = timeRuns(rt, s, 1);
    if (us > 0.0)
    {
      lastRate = chainOps(kScoutDim, layers) / us;
      startDim = firstDimAfterScout(lastRate, layers, runCapUs);
      XPUPEAK_VLOG("%s: %lld^3 x%d scout %.1f ms%s\n", tag.c_str(), (long long)kScoutDim, layers, us / 1.0e3,
                   startDim == kScoutDim ? ", too slow for the first size: climbing from the scout's" : "");
    }
    else
      logFailure(kScoutDim, "scout failed, first rung unpredicted", s.error);
    destroySetup(rt, s);
  }

  void Ladder::climbSquare(int64_t upTo)
  {
    for (int64_t D = startDim; D <= upTo; D *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      if (!fitsMemory(D) || !quickEnough(D))
      {
        endedOnWork = true;
        break;
      }

      Built b = buildRung(D);
      if (!b.g.session)
      {
        if (climbsPast(D, b))
          continue;
        break;
      }
      if (view == OnnxReduceView::Rank4 && found.rank4From == 0)
        found.rank4From = D;

      const Timed t = timeRung(b.g, "at " + std::to_string(D) + (layers > 1 ? "-wide layers" : " cubed"));
      if (t.us <= 0.0)
      {
        logFailure(D, t.probeUs > 0.0 ? "timed runs failed" : "run failed", b.g.error);
        found.fail(b.g.error.empty() ? "run failed" : b.g.error, ResultStatus::Error);
        break;
      }
      // A wrong answer withholds the whole row, not just the rungs from here
      // up: TensorRT's blocked-int8 fold returned finite garbage beside its
      // NaNs at one width, so a rung that came back finite is no alibi.  Nor
      // does the ladder drop to another live shape, which spells the same
      // arithmetic differently and is no way around a wrong answer.
      if (!t.wrong.empty())
      {
        XPUPEAK_VLOG("%s: %lld^3 x%d, %s: %s\n", tag.c_str(), (long long)D, layers, onnxLiveShapeName(shape),
                     t.wrong.c_str());
        found.voided(t.wrong);
        break;
      }

      rungs++;
      if (found.firstDim == 0)
        found.firstDim = D;
      const double ops = chainOps(D, layers), rate = ops * 1.0e6 / t.us;
      lastRate = ops / t.us;
      XPUPEAK_VLOG("%s: %lld^3 x%d -> %.3f\n", tag.c_str(), (long long)D, layers, rate);
      if (foldable && foldedAt(D, t.us))
        break;
      measured.push_back({D, rate, b.us});

      if (!goesOn(D, rate, t.us, b.us))
        break;
      if (measuredPastCap(D, t.probeUs))
      {
        endedOnWork = true;
        break;
      }
      // A rung that compiled past the cap anyway is kept, and ends the
      // ladder.  The first rung is allowed past it once -- its time seeds
      // the next size's plan, which the guard then refuses, after the gates
      // above have said whether the ladder ended on real work.
      if (D != startDim && b.overran)
      {
        XPUPEAK_VLOG("%s: %lld^3 compiled past the cap, stopping\n", tag.c_str(), (long long)D);
        break;
      }
      builds.built(b.us);
    }
  }

  // The operand estimate follows the shape -- the float-scaled QDQ form holds
  // its activations as fp32 -- and on a phone an under-estimate here is an
  // out-of-memory kill rather than a slow row.
  Ladder::Memory Ladder::memoryOf(int64_t dim, int64_t rows) const
  {
    Memory m;
    m.operands = operandBytes(v, dim, shape, layers, rows);
    const uint64_t outputs = (uint64_t)(layers + 1) * layerOutputBytes(v, dim, rows);
    m.held = onnxHeldBytes(ep, m.operands, outputs);
    m.onDevice = onnxDeviceMemoryShortfall(ep, m.operands, outputs);
    return m;
  }

  bool Ladder::fitsMemory(int64_t dim) const
  {
    const Memory m = memoryOf(dim);
    const uint64_t budget = maxRungBytes();
    if (m.operands > kProtobufCeiling)
      XPUPEAK_VLOG("%s: %lld^3 needs %llu MB of operands, past protobuf's 2 GB, stopping\n", tag.c_str(),
                   (long long)dim, (unsigned long long)(m.operands >> 20));
    else if (m.held > budget)
      XPUPEAK_VLOG("%s: %lld^3 needs %llu MB of a %llu MB budget, stopping\n", tag.c_str(), (long long)dim,
                   (unsigned long long)(m.held >> 20), (unsigned long long)(budget >> 20));
    else if (!m.onDevice.empty())
      XPUPEAK_VLOG("%s: %lld^3: %s, stopping\n", tag.c_str(), (long long)dim, m.onDevice.c_str());
    else
      return true;
    return false;
  }

  // Whether one run would finish in reasonable time at the rate the size
  // before managed.
  bool Ladder::quickEnough(int64_t dim)
  {
    const double us = lastRate > 0.0 ? chainOps(dim, layers) / lastRate : 0.0;
    const RunPast past = runPast(us, layers, runCapUs);
    if (past == RunPast::Neither)
      return true;
    if (past == RunPast::GpuCap)
      XPUPEAK_VLOG("%s: %lld^3 x%d would keep the GPU busy ~%.2f s a run, past --max-time-ml-gpu (%.2f s), "
                   "stopping\n",
                   tag.c_str(), (long long)dim, layers, us / 1.0e6, runCapUs / 1.0e6);
    else
      XPUPEAK_VLOG("%s: %lld^3 would take ~%.1f s per multiply, stopping\n", tag.c_str(), (long long)dim,
                   us / layers / 1.0e6);
    // Before any rung that prediction is the scout's, and it is all the row
    // has to say.
    if (rungs == 0)
      found.fail(noSizeReason(dim, sizeName(kScoutDim), sizeName(dim), us, past, "a run"), ResultStatus::Error);
    return false;
  }

  Ladder::Built Ladder::buildRung(int64_t dim)
  {
    Built b = buildIn(view, dim);
    // A provider can take the multiply and refuse the reduction behind it
    // at a real size -- the QNN Adreno backend did at every size from 1024,
    // leaving the multiply in a partition fed by constants alone, which it
    // then rejected as "Zero tensor size!".  The same values reduced in
    // another view are the spellings worth a compile: TwoStep falls back to
    // the column maxima every provider has taken, and those to the rank-4
    // view.  Not after running out of memory, which says the size is too
    // big however it is spelled.
    // A convolution row reduces its 4-D product directly, so the view
    // changes nothing there and a retry would only rebuild the same graph.
    if (!b.refused && !b.g.session && !b.g.offDevice && view != OnnxReduceView::Rank4 && !v.conv1x1 &&
        onnxFailureStatus(b.g.error) == ResultStatus::Unsupported && !onnxReasonIsOutOfMemory(b.g.error) &&
        !xpupeak::cancelRequested())
      retryReduction(dim, b);
    return b;
  }

  // One rung built in one view of its product, within the compile cap
  // (ChainBuilds::plan).
  Ladder::Built Ladder::buildIn(OnnxReduceView rv, int64_t dim)
  {
    Built b;
    xpupeak::MlBuild build({"gemm", v.label,
                            std::to_string(dim) + "^3 x" + std::to_string(layers) +
                                (rv == OnnxReduceView::Rows ? std::string()
                                                            : std::string(" (reduced ") + viewNameFor(rv) + ")"),
                            xpupeak::mlChainSize(v.label, (double)dim, (double)dim, layers)},
                           builds.plan(dim, /*confirming=*/top.plateau.flat > 0));
    b.refused = build.refused();
    if (b.refused)
    {
      b.g.error = build.reason();
      return b;
    }
    build.run([&] {
      b.g = make(dim, rv);
      return b.g.session != nullptr;
    });
    b.us = build.us();
    b.overran = build.overran();
    return b;
  }

  // A rung `b` could not be built for: tried again in the views its own falls
  // back to, `b` becoming the first that builds.
  void Ladder::retryReduction(int64_t dim, Built &b)
  {
    b.retried = true;
    std::vector<OnnxReduceView> next;
    if (view == OnnxReduceView::TwoStep)
      next.push_back(OnnxReduceView::Rows);
    next.push_back(OnnxReduceView::Rank4);
    std::string why = b.g.error;
    for (OnnxReduceView nv : next)
    {
      if (xpupeak::cancelRequested())
        break;
      XPUPEAK_VLOG("%s: %lld^3 refused (%s); retrying the reduction %s\n", tag.c_str(), (long long)dim,
                   why.c_str(), viewNameFor(nv));
      Built r = buildIn(nv, dim);
      if (r.g.session)
      {
        // Every later size builds once, in this view, so this build's
        // time is the one the compile gate should extrapolate from.
        view = nv;
        if (nv == OnnxReduceView::Rank4)
          onnxNoteRank4Reduce(rt, ep);
        destroySetup(rt, b.g);
        b = std::move(r);
        return;
      }
      why = r.g.error;
      destroySetup(rt, r.g);
    }
    XPUPEAK_VLOG("%s: %lld^3 refused in every view (%s)\n", tag.c_str(), (long long)dim, why.c_str());
  }

  // Whether the ladder goes on to the next size past one that gave no session.
  bool Ladder::climbsPast(int64_t dim, const Built &b)
  {
    if (b.refused)
    {
      // Before any rung, the scout's prediction is all the row has to say.
      if (rungs == 0)
        found.fail(b.g.error);
      return false;
    }
    found.fail(b.g.error);
    // Larger sizes need strictly more of everything, so nothing above this
    // one can succeed either.
    if (!b.g.offDevice)
    {
      if (!b.retried)
        logFailure(dim, "session failed", b.g.error);
      return false;
    }
    // The runtime placed this size on another unit.  Below the first rung
    // that ran, too small for its planner is not too big for the unit --
    // Core ML's Neural Engine declines a 1024-cube and takes the 2048 -- so
    // the ladder climbs on, for a few sizes: a shape the unit cannot run at
    // all will not become runnable by growing, and each refused size still
    // costs a compile.  Above a measured rung it is the unit declining larger
    // work, which ends the ladder the way any other limit does.
    XPUPEAK_VLOG("%s: %lld^3 %s\n", tag.c_str(), (long long)dim, b.g.error.c_str());
    if (rungs > 0)
    {
      found.offDeviceAbove = dim;
      return false;
    }
    builds.built(b.us);
    return ++found.offDeviceBelow < kOnnxOffDevicePatience;
  }

  // Time a built rung, and let it go.  What its runs computed
  // (onnxNonFiniteReason) is read once they are over: the row of column
  // maxima, or TwoStep's one value.
  Ladder::Timed Ladder::timeRung(GemmSetup &g, const std::string &where)
  {
    Timed t;
    t.probeUs = probeRuns(rt, g, peak.warmupCount);
    if (t.probeUs > 0.0)
      t.us = batchRuns(rt, ep, g, t.probeUs, peak.forceIters ? peak.specifiedIters : 0);
    if (t.us > 0.0)
      t.wrong = onnxNonFiniteReason(g.outBuf.data(), g.outCount, g.outDtype, where);
    destroySetup(rt, g);
    return t;
  }

  // Whether a rung's time is a folded graph's (FoldCheck), which voids the
  // ladder.  The submission's charge is what the 32^3 probe measured on this
  // same graph.
  bool Ladder::foldedAt(int64_t dim, double us)
  {
    const double chargeUs = (pr.probeUs > 0.0) ? pr.probeUs : 0.0;
    switch (folds.take(dim, us, chargeUs))
    {
    case FoldCheck::Says::Multiplied:
      return false;
    case FoldCheck::Says::ComputedNothing:
      XPUPEAK_VLOG("%s: %lld^3 took %.1f us against a %.1f us submission -- it computed nothing, constants were "
                   "folded\n",
                   tag.c_str(), (long long)dim, us, chargeUs);
      break;
    case FoldCheck::Says::WorkFlat:
      XPUPEAK_VLOG("%s: %.1f us at %lld vs %.1f us at %lld, less a %.1f us submission -- %.2fx for 8x the work, "
                   "constants were folded\n",
                   tag.c_str(), folds.prevUs, (long long)folds.prevDim, us, (long long)dim, chargeUs,
                   (us - chargeUs) / (folds.prevUs - chargeUs));
      break;
    }
    found.voided("this provider folded the operands at compile time: the "
                 "timed runs measure dispatch plus a reduction of a "
                 "precomputed result rather than the matrix multiply, so "
                 "the timings do not scale with the problem size and mean "
                 "nothing");
    found.folded = true;
    return true;
  }

  // Climb to the plateau (kOnnxPlateauGain, one grace size).
  bool Ladder::goesOn(int64_t dim, double rate, double us, double buildUs)
  {
    const double nextUs = 8.0 * us;
    const LadderStep step = top.take(dim, rate, kOnnxPlateauGain, us, nextUs, buildUs);
    found.best = top.best;
    found.bestDim = top.bestSize;
    if (step == LadderStep::Fell)
      XPUPEAK_VLOG("%s: %lld^3 fell to %.0f%% of the best, and the next size would take ~%.0f s a run, stopping\n",
                   tag.c_str(), (long long)dim, 100.0 * rate / top.best, nextUs / 1.0e6);
    else if (step == LadderStep::Flat)
      XPUPEAK_VLOG("%s: plateau past %lld^3\n", tag.c_str(), (long long)top.bestSize);
    return step == LadderStep::GoesOn;
  }

  // Whether a rung measured slower than a ceiling, which ends the ladder.
  //
  // quickEnough() asks the same question of the *next* size, but it has to
  // answer it by extrapolating from the rate of the size before -- and an
  // extrapolation cannot see a cliff, which is exactly what it is being asked
  // to look for.  A provider that falls off one reads as fast right up to the
  // rung that collapses: Core ML runs fp16 at 6.1 TFLOPS at 4096 and 0.34 at
  // 8192, so the prediction for 8192 came out nineteen times short of the
  // truth.
  //
  // This one is not a prediction.  The rung has been measured, its multiplies
  // took longer than one is allowed to take, and the next size is eight times
  // the work -- so there is nothing above this worth the wait, whatever the
  // rate did.  The same for a GPU's run (gpuRunCapUs): this one held the
  // device longer than --max-time-ml-gpu and survived it, and the next would
  // hold it eight times as long.
  bool Ladder::measuredPastCap(int64_t dim, double probeUs) const
  {
    if (probeUs / layers > kLadderMaxPassUs)
    {
      XPUPEAK_VLOG("%s: %lld^3 measured %.1f s per multiply, stopping\n", tag.c_str(), (long long)dim,
                   probeUs / layers / 1.0e6);
      return true;
    }
    if (runCapUs > 0.0 && probeUs > runCapUs)
    {
      XPUPEAK_VLOG("%s: %lld^3 x%d measured %.2f s a run, past --max-time-ml-gpu (%.2f s), stopping\n",
                   tag.c_str(), (long long)dim, layers, probeUs / 1.0e6, runCapUs / 1.0e6);
      return true;
    }
    return false;
  }

  // What only the whole ladder shows of a foldable shape's reading.
  void Ladder::checkWholeLadder()
  {
    if (!foldable || found.best <= 0.0)
      return;
    if (folds.ladderFlat())
    {
      XPUPEAK_VLOG("%s: %.1f us at %lld vs %.1f us at %lld -- work does not scale, constants were folded\n",
                   tag.c_str(), folds.firstUs, (long long)folds.firstDim, folds.lastUs, (long long)folds.lastDim);
      found.voided("this runtime folded the operands at load time: it accepted "
                   "the request to disable constant folding and ignored it, "
                   "which ONNX Runtime did before about 1.18, so the timings "
                   "do not scale with the problem size and mean nothing");
      found.folded = true;
      return;
    }
    // A foldable ladder that ended after one rung has nothing to compare
    // that rung against.  When it ended because the next size would not fit
    // or the rung itself took seconds, real work demonstrably happened; when
    // a compile-time gate ended it, the gate is the fold's own signature --
    // a compiler evaluating 2 GFLOP with reference code takes a minute --
    // and the one timing is indistinguishable from dispatch.  QNN published
    // 12 TFLOPS fp32, 12 TFLOPS fp16 and 12 TOPS int8 from one rung each,
    // all the same 179 us, before this rule existed.
    if (rungs == 1 && !endedOnWork)
    {
      XPUPEAK_VLOG("%s: one rung, ended on a compile-time gate; cannot rule out folding\n", tag.c_str());
      found.voided("only one size could be measured before the provider's "
                   "compile time ran out, so nothing confirms the timing "
                   "scaled with the work rather than measuring dispatch");
      found.folded = true;
    }
  }

  // ── The tall rungs (kTallCliffShare) ─────────────────────────────────────

  // Only on a chain that measured a best and then fell off it at a wider
  // square rung.
  bool Ladder::fellOff() const
  {
    return layers > 1 && found.best > 0.0 && !found.folded && found.bestDim / 2 >= kMinTallDim &&
           std::any_of(measured.begin(), measured.end(), [&](const Rung &r) {
             return r.dim > found.bestDim && r.rate < found.best * kTallCliffShare;
           }) &&
           !xpupeak::cancelRequested();
  }

  void Ladder::climbTall()
  {
    const int64_t squareDim = found.bestDim, K = squareDim / 2;
    XPUPEAK_VLOG("%s: fell off past %lld-wide layers; trying %lld-wide layers with taller activations\n",
                 tag.c_str(), (long long)squareDim, (long long)K);
    // The first tall rung does the best square rung's multiply-adds, so its
    // time and compile are predicted from that rung's; each one after
    // doubles the rows -- twice the run, about the same weights.
    const int64_t firstRows = 4 * squareDim;
    double predRate = found.best / 1.0e6; // ops per microsecond
    double prevBuildUs = 0.0;
    for (const Rung &r : measured)
      if (r.dim == squareDim)
        prevBuildUs = r.buildUs;

    for (int64_t M = firstRows; M <= kMaxTallRowsPerDim * squareDim; M *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      const std::string size = std::to_string(M) + " x " + std::to_string(K);
      const Memory m = memoryOf(K, M);
      if (m.operands > kProtobufCeiling || m.held > maxRungBytes() || !m.onDevice.empty())
      {
        XPUPEAK_VLOG("%s: %s needs %llu MB, past the memory budget or protobuf's 2 GB, stopping\n", tag.c_str(),
                     size.c_str(), (unsigned long long)(std::max(m.operands, m.held) >> 20));
        break;
      }
      const double ops = 2.0 * (double)M * (double)K * (double)K * layers;
      const double predictedUs = ops / predRate;
      if (runPast(predictedUs, layers, runCapUs) != RunPast::Neither)
      {
        XPUPEAK_VLOG("%s: %s would take ~%.2f s a run, stopping\n", tag.c_str(), size.c_str(),
                     predictedUs / 1.0e6);
        break;
      }

      xpupeak::MlBuild b({"gemm", v.label, size + " x" + std::to_string(layers),
                          xpupeak::mlChainSize(v.label, (double)M, (double)K, layers)},
                         xpupeak::MlBuildPlan::predicted(
                             xpupeak::mlPredictRowsCreateUs(prevBuildUs, M == firstRows ? 1.0 : 2.0),
                             kOnnxMaxCreateUs));
      if (b.refused())
        break;
      GemmSetup g;
      b.run([&] {
        g = make(K, view, M);
        return g.session != nullptr;
      });
      if (!g.session)
      {
        XPUPEAK_VLOG("%s: %s x%d refused, stopping: %s\n", tag.c_str(), size.c_str(), layers,
                     g.error.empty() ? "no reason given" : g.error.c_str());
        destroySetup(rt, g);
        break;
      }

      const Timed t = timeRung(g, "at " + std::to_string(K) + "-wide layers with " + std::to_string(M) +
                                      "-row activations");
      if (t.us <= 0.0)
      {
        XPUPEAK_VLOG("%s: %s x%d timed runs failed, stopping: %s\n", tag.c_str(), size.c_str(), layers,
                     g.error.empty() ? "no reason given" : g.error.c_str());
        break;
      }
      // A wrong answer withholds the row, as it does at a square rung.
      if (!t.wrong.empty())
      {
        XPUPEAK_VLOG("%s: %s x%d, %s: %s\n", tag.c_str(), size.c_str(), layers, onnxLiveShapeName(shape),
                     t.wrong.c_str());
        found.voided(t.wrong);
        break;
      }
      // The square ladder's first question, asked again: a rung whose time
      // all went on its submission computed nothing, and is no reading.
      if (foldable && pr.probeUs > 0.0 && t.us - pr.probeUs < kFoldWorkFloor * pr.probeUs)
      {
        XPUPEAK_VLOG("%s: %s took %.1f us against a %.1f us submission -- it computed nothing, stopping\n",
                     tag.c_str(), size.c_str(), t.us, pr.probeUs);
        break;
      }

      const double rate = ops * 1.0e6 / t.us;
      predRate = ops / t.us;
      XPUPEAK_VLOG("%s: %s x%d -> %.3f\n", tag.c_str(), size.c_str(), layers, rate);
      if (!tallGoesOn(K, M, rate))
        break;
      // Measured past a cap: nothing taller is worth the wait.
      if (runPast(t.probeUs, layers, runCapUs) != RunPast::Neither || b.overran())
      {
        XPUPEAK_VLOG("%s: %s x%d took %.2f s a run and %.1f s to build, stopping\n", tag.c_str(), size.c_str(),
                     layers, t.probeUs / 1.0e6, b.us() / 1.0e6);
        break;
      }
      prevBuildUs = b.us();
    }
  }

  // Takes a tall rung's rate, and says whether a taller one is worth trying.
  //
  // A first tall rung slower than the square best ends the phase.  One that
  // beat it by any margin spends the rows' one grace instead: its rows are the
  // fewest the phase tries, and on an Arc A380 they had not yet filled the
  // card -- 8192, 16384 and 32768 rows read 23.1, 24.7 and 25.6 TFLOPS at
  // 1024-wide layers -- so the built-in OpenVINO's fp32, whose first rung came
  // in 10.0% up to the third figure, stopped there at 22.7.
  bool Ladder::tallGoesOn(int64_t dim, int64_t rows, double rate)
  {
    const bool climbed = rate > found.best * kOnnxPlateauGain;
    if (rate > found.best)
    {
      found.best = rate;
      found.bestDim = dim;
      found.bestRows = rows;
    }
    if (climbed)
    {
      tallStrikes = 0;
      return true;
    }
    if (found.bestRows == 0)
    {
      XPUPEAK_VLOG("%s: %lld x %lld did not gain on %lld-wide layers, stopping\n", tag.c_str(), (long long)rows,
                   (long long)dim, (long long)(2 * dim));
      return false;
    }
    if (++tallStrikes < kLadderStrikes)
      return true;
    XPUPEAK_VLOG("%s: plateau past %lld x %lld\n", tag.c_str(), (long long)found.bestRows, (long long)dim);
    return false;
  }

  // ── A row ────────────────────────────────────────────────────────────────

  // One variant's reading, measured or the reason it is not: kept rather
  // than written, so the int8 chain's two spellings can be raced first.
  struct Row
  {
    std::string id;
    logger::EmitOptions o;
    ResultStatus status = ResultStatus::Ok;
    std::string reason;
    double value = 0.0;
    bool unproven = false; // refused because no shape's answer was the format's

    void refuse(ResultStatus why, const std::string &said)
    {
      status = why;
      reason = said;
    }
  };

  // The test's rows on one provider.
  struct GemmRows
  {
    OnnxPeak &peak;
    const OrtRuntime &rt;
    const onnx_ep_info_t &ep;
    const double runCapUs;   // Ladder::runCapUs
    // Set once any ladder on this provider is caught folding its resident
    // product.  A compiler that evaluated one constant matmul at build time
    // evaluates the next, and on QNN learning that again costs a minute of
    // compiling per row, so later rows start on their first live shape.  A
    // live shape can never be the wrong answer, only a pass slower.
    bool providerFolds = false;

    Row measure(const Variant &v);
    bool raceInt8(Row &row);

    // measure()'s steps.
    const OnnxProbeResult *mayRun(const Variant &v, Row &row);
    Found climbShapes(const Variant &v, const OnnxProbeResult &pr, int layers, std::string &unproven);
    void describe(const Variant &v, const OnnxProbeResult &pr, int layers, const Found &found, Row &row);
  };

  Row GemmRows::measure(const Variant &v)
  {
    Row row;
    row.o.description = v.note;
    row.o.dims = v.dims;
    if (isIntVariant(v))
      row.o.unit = "ops";
    // The int8 chain's two spellings race for one reading, which its form
    // says the winner of, so a format is all an id names.
    row.id = xpupeak::readingId(v.dims, {Dim::Dtype, Dim::Acc});

    const OnnxProbeResult *pr = mayRun(v, row);
    if (!pr)
      return row;

    // NVFP4 is the one row measured as a single multiply: chaining it would
    // mean requantizing every layer's product to NVFP4 with block scales
    // taken from the data at run time, which this test does not build.
    const int layers = v.nvfp4 ? 1 : kChainLayers;
    std::string unproven;
    const Found found = climbShapes(v, *pr, layers, unproven);

    // No shape left with a proven answer.  The accuracy row stays: it says
    // what the format costs here.
    if (!unproven.empty() && found.best <= 0.0 && (found.folded || found.firstErr.empty()))
    {
      row.unproven = true;
      row.refuse(ResultStatus::Unsupported, unproven);
      return row;
    }
    if (found.best <= 0.0)
    {
      if (found.folded)
        onnxNoteGemmFolded(ep, v.label);
      row.refuse(onnxFailureStatus(found.firstErr, found.errStatus),
                 found.firstErr.empty() ? "no supported datatype" : found.firstErr);
      return row;
    }
    describe(v, *pr, layers, found, row);
    row.value = found.best;
    return row;
  }

  // What the probe found of the variant, or null with the row's reason where
  // no ladder is worth building.
  const OnnxProbeResult *GemmRows::mayRun(const Variant &v, Row &row)
  {
    // The probe already learned, at 32^3, whether this provider can run the
    // variant at all, which quantization scheme fuses, and which graph shape
    // keeps the multiply live without changing its arithmetic.  The ladder
    // reproduces exactly that.
    const auto &cache = onnxProbeGemmCache(rt, ep);
    auto it = cache.find(v.label);
    if (it == cache.end())
    {
      row.refuse(ResultStatus::Unsupported, "no probe result for " + std::string(v.label));
      return nullptr;
    }
    const OnnxProbeResult &pr = it->second;
    if (!pr.ok)
    {
      row.refuse(onnxFailureStatus(pr.reason), pr.reason);
      return nullptr;
    }

    // A provider whose answer for the format is wrong has no rate worth
    // publishing (wrongAnswer, numeric_error.cpp): the accuracy matmul is
    // checked before a ladder is built.
    if (const std::string wrong = peak.wrongAnswer(rt, ep, v.label); !wrong.empty())
    {
      XPUPEAK_VLOG("gemm[%s/%s]: %s\n", ep.providerKey.c_str(), v.label, wrong.c_str());
      row.refuse(ResultStatus::Error, wrong);
      return nullptr;
    }
    // Nor does a 16-bit float row whose multiply ran wider say anything of its
    // format.
    if (const std::string wider = onnxWidenedReason(ep, v.dtype, pr.ranWider); !wider.empty())
    {
      XPUPEAK_VLOG("gemm[%s/%s]: %s\n", ep.providerKey.c_str(), v.label, wider.c_str());
      row.refuse(ResultStatus::Unsupported, wider);
      return nullptr;
    }
    return &pr;
  }

  // The ladder of the first live shape that settles the row.  `unproven` is
  // why a shape was passed over for its answer.
  Found GemmRows::climbShapes(const Variant &v, const OnnxProbeResult &pr, int layers, std::string &unproven)
  {
    // The shapes the probe left, in the order this row takes them; where the
    // fold check catches one, the next.
    std::vector<OnnxLiveShape> shapes = ladderShapes(v, pr.shapes);
    if (providerFolds && shapes.size() > 1 &&
        shapes.front() == OnnxLiveShape::ResultScaled)
    {
      XPUPEAK_VLOG("gemm[%s/%s]: this provider folded an earlier row's "
                   "resident product; starting at %s\n",
                   ep.providerKey.c_str(), v.label, onnxLiveShapeName(shapes[1]));
      shapes.erase(shapes.begin());
    }

    // The view the product is reduced in, raced once per provider for the
    // dtype the reduction sees (onnxGemmReduceView): the quantized forms and
    // NVFP4 reduce a dequantized fp32 product, and a plain row its own type
    // unless the probe had to cast it.  A convolution row reduces its 4-D
    // product in no view at all.
    const int reducedDtype = (v.nvfp4 || v.qdq || pr.reduceInFloat) ? ONNX_DT_FLOAT : v.dtype;
    OnnxReduceView view =
        v.conv1x1 ? (onnxPrefersRank4Reduce(rt, ep) ? OnnxReduceView::Rank4
                                                    : OnnxReduceView::Rows)
                  : onnxGemmReduceView(rt, ep, reducedDtype);
    Found found;
    // A quantized shape whose answer is not the format's arithmetic is never
    // timed (unprovenAnswer): a provider may take one shape as an integer
    // multiply and another as floats.  A refutation says more than an answer
    // that could not be checked, so it is the reason kept.
    bool refuted = false;
    for (size_t shi = 0; shi < shapes.size(); shi++)
    {
      const OnnxLiveShape shape = shapes[shi];
      if (const std::string why = peak.unprovenAnswer(rt, ep, v.label, shape); !why.empty())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %s: %s\n", ep.providerKey.c_str(), v.label,
                     onnxLiveShapeName(shape), why.c_str());
        const bool says = peak.proof(rt, ep, v.label, shape).refuted();
        if (unproven.empty() || (says && !refuted))
          unproven = why;
        refuted = refuted || says;
        continue;
      }

      // The widest layers a quantized answer was proven over (ArithProof::upTo).
      int64_t upTo = kMaxDim;
      std::string depthClause;
      if (v.qdq || v.nvfp4)
      {
        const xpupeak::ArithProof &p = peak.proof(rt, ep, v.label, shape);
        depthClause = xpupeak::depthClause(p);
        if (p.upTo > 0)
          upTo = std::min(upTo, p.upTo);
      }
      found = Ladder(peak, rt, ep, v, pr, shape, layers, runCapUs).climb(upTo, view);
      found.depthClause = depthClause;
      if (found.folded)
        providerFolds = true;
      // Caught folding and another shape remains: drop to it (a live shape
      // the compiler cannot evaluate at build time) rather than reporting an
      // error.
      if (found.folded && shi + 1 < shapes.size())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %s folded, retrying %s\n",
                     ep.providerKey.c_str(), v.label,
                     onnxLiveShapeName(shape), onnxLiveShapeName(shapes[shi + 1]));
        continue;
      }
      break; // settled: this shape produced the row (measurement or error)
    }
    return found;
  }

  // A measured row's words: what its answer showed of the arithmetic, then
  // one sentence about this run.
  void GemmRows::describe(const Variant &v, const OnnxProbeResult &pr, int layers, const Found &found, Row &row)
  {
    logger::EmitOptions &o = row.o;
    // What the answer showed of the arithmetic: a 16-bit float row's total,
    // which is part of its name, and that a quantized row's is the format's.
    if (v.dtype == ONNX_DT_FLOAT16 || v.dtype == ONNX_DT_BFLOAT16)
    {
      const xpupeak::DType type = v.dtype == ONNX_DT_FLOAT16 ? xpupeak::DType::Fp16 : xpupeak::DType::Bf16;
      const xpupeak::TotalProof &sum = peak.runningTotal(rt, ep, v.label);
      o.dims.set({Dim::Acc, xpupeak::totalAcc(sum, type)});
      o.description = xpupeak::totalClause(sum, xpupeak::toString(type)) + ".";
      row.id = xpupeak::readingId(o.dims, {Dim::Dtype, Dim::Acc});
    }
    else if (v.qdq || v.nvfp4)
      o.description += "  A check product came back exactly as " +
                       std::string(v.dims.find(toString(Dim::Dtype))->str()) +
                       " arithmetic gives it." + found.depthClause;

    // The format's sentence, then one about this run: the size it peaked
    // at, the kernel that ran and what it had to work around.  The live pass
    // and the seed's widening multiply sit inside the figure unsaid
    // (OnnxLiveSeed); the 4-D view reduces the same values with the same work.
    o.description += "  Fastest at " + std::to_string(found.bestDim) +
                     (layers > 1 ? "-wide layers" : " cubed");
    if (found.bestRows > 0)
      o.description += " with " + std::to_string(found.bestRows) +
                       "-row activations";
    if (!pr.ranAs.empty())
    {
      o.description += " as " + pr.ranAs;
      // Only int8 has a choice of scheme (schemesFor); the rest have one.
      if (isIntVariant(v) && pr.schemeName[0])
        o.description += " with " + std::string(pr.schemeName);
    }
    if (pr.castedActs)
      o.description += ", activations cast first";
    if (pr.reduceInFloat)
      o.description += ", product cast to fp32 before the reduction";
    if (found.rank4From > 0)
      o.description += ", reduced via a 4-D view";
    if (found.offDeviceBelow > 0 && found.offDeviceAbove > 0)
      o.description += "; sizes below " + std::to_string(found.firstDim) +
                       " and from " + std::to_string(found.offDeviceAbove) +
                       " ran on another unit";
    else if (found.offDeviceBelow > 0)
      o.description += "; sizes below " + std::to_string(found.firstDim) +
                       " ran on another unit";
    else if (found.offDeviceAbove > 0)
      o.description += "; from " + std::to_string(found.offDeviceAbove) +
                       " it ran on another unit";
    o.description += ".";
    if (xpupeak::markFp32Reduced(o.dims, o.description, v.note, peak.answerCheck(rt, ep, v.label), "this provider's"))
      row.id = xpupeak::readingId(o.dims, {Dim::Dtype, Dim::Precision, Dim::Acc});
    o.dims.set({Dim::ProblemSize, found.bestDim});
  }

  // The int8 chain as MatMul layers and as 1x1 convolutions, each over its
  // whole ladder, and the faster reported with what the other read; neither
  // measured, the MatMul spelling's reason.  False where the run was cancelled
  // before both.
  bool GemmRows::raceInt8(Row &row)
  {
    std::vector<Row> spellings;
    for (size_t i = 0; i < kIntVariantCount && !xpupeak::cancelRequested(); i++)
      spellings.push_back(measure(kIntVariants[i]));
    if (spellings.size() != kIntVariantCount)
      return false;

    size_t win = 0;
    for (size_t i = 1; i < spellings.size(); i++)
      if (spellings[i].status == ResultStatus::Ok &&
          (spellings[win].status != ResultStatus::Ok ||
           spellings[i].value > spellings[win].value))
        win = i;
    row = spellings[win];
    if (row.status != ResultStatus::Ok)
      return true;
    for (size_t i = 0; i < spellings.size(); i++)
    {
      const Row &other = spellings[i];
      if (i == win || (other.status != ResultStatus::Ok && !other.unproven))
        continue;
      row.o.description += kIntVariants[i].conv1x1 ? "  As 1x1 convolutions" : "  As MatMuls";
      if (other.unproven)
        row.o.description += " it was not proven int8.";
      else
        row.o.description += " it read " +
                             std::to_string((int)std::lround(100.0 * (1.0 - other.value / row.value))) +
                             "% less.";
    }
    // The format's accuracy row reads the spelling that won
    // (numeric_error.cpp); the first spelling's label is the format's.
    noteRaceWinner(&peak, ep, kIntVariants[0].label, kIntVariants[win].label);
    return true;
  }

} // namespace

int OnnxPeak::runGemm(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg)
{
  logger::TestSpec spec{"flops",
      "Matrix-multiply rate on this provider, one data type per row: sixteen "
      "chained matmuls in one dispatch, swept over layer width -- and, where "
      "wider square layers fell off, over taller activations against "
      "narrower layers -- and reported at its best.  int8 runs a second time "
      "as 1x1 convolutions and reports the faster.  A model the provider cannot "
      "run entirely on its device, or does not run in the arithmetic its row is "
      "named for, reports unsupported.",
      TestShape::Heterogeneous, "data type"};
  auto test = currentDeviceScope->beginTest(spec);

  auto write = [&](const Row &row) {
    if (row.status == ResultStatus::Ok)
      test.emit(row.id, (float)row.value, row.o);
    else
      test.skip(row.id, row.status, row.reason, row.o);
  };

  GemmRows rows{*this, rt, ep, gpuRunCapUs(ep.deviceType, cfg)};
  for (size_t i = 0; i < kFpVariantCount; i++)
  {
    if (xpupeak::cancelRequested()) break;
    if (!isWeightOnly(kFpVariants[i]))
      write(rows.measure(kFpVariants[i]));
  }
  if (Row int8; rows.raceInt8(int8))
    write(int8);

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
