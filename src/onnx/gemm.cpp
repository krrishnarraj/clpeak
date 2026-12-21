#ifdef ENABLE_ONNX

// onnx-gemm: MatMul peak through an ONNX Runtime execution provider.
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

#include <common/reading_id.h>

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace onnxgemm;
using xpupeak::Dim;

namespace
{

  // The ladder doubles the layer width from 1024 until the rate plateaus
  // (kOnnxPlateauGain), and the peak is reported along with the width that
  // produced it.
  //
  // Reporting a peak rather than "the rate at 4096" is what keeps this number
  // comparable over time.  A fixed size has to be raised as hardware grows --
  // today's largest rung will one day be too small to saturate anything -- and
  // the moment it is raised, every result recorded before becomes a different
  // measurement wearing the same name.  An extending search has no such
  // horizon: faster hardware simply climbs further, and "the best this device
  // can do at any size" means the same thing in ten years as it does now.
  //
  // It is also not a size chosen from a timing probe, which was the previous
  // design.  A probe is unstable -- the size comes out of a cube root and is
  // then bucketed, so a couple of percent of timing noise can push the estimate
  // across a bucket edge and change the answer.  On an M1 Pro that made the
  // fp16 row alternate between 5.8 and 6.2 TFLOPS depending on nothing else.
  // And no single size is right anyway: fp32 there peaks at 4096 while fp16
  // peaks at 2048, because different engines serve them.
  constexpr int64_t kMinDim = 1024;
  constexpr int64_t kMaxDim = 32768;

  // Layers per chain.  Sixteen spreads what a dispatch costs besides its
  // multiplies thin -- the reduction and the submission were 3% of a
  // 4096-wide int8 chain on QNN's HTP, where they and the live pass were 48%
  // of one multiply -- while a 4096-wide fp16 chain still fits the protobuf
  // ceiling and compiles in under a minute there.
  constexpr int kChainLayers = 16;

  // A rung has to do at least this much work, as a share of what the provider
  // charges to accept the submission, before it counts as having computed
  // anything.  The two populations are far apart: across an RTX 5060 on
  // DirectML, CUDA and TensorRT under three runtimes, the most dispatch-bound
  // *real* rung is Windows TensorRT's nvfp4 at 1024, which does 43% of its
  // submission cost, while every folded rung measured does under 4% or comes
  // out negative.  0.15 sits in that gap with room on both sides -- room the
  // threshold needs, because the charge is estimated by the 32^3 probe, whose
  // graph carries a small reduction the estimate slightly overstates.
  constexpr double kFoldWorkFloor = 0.15;

  // Ceilings that keep the search from running away on either axis.  The time
  // bound is predicted from the previous size's measured rate, so a slow
  // provider stops early instead of spending minutes on one matrix, and it
  // scales itself: hardware fast enough to make a bigger size cheap is exactly
  // the hardware that should try it.
  //
  // It bounds one multiply, not one dispatch.  A chain dispatches sixteen,
  // and bounding their sum stopped slow providers four times narrower than
  // one multiply would have: ONNX Runtime's CPU provider on a Zen 2
  // Threadripper, whose kernels are fastest at 8192, stopped at 2048 and
  // read int4_weight 0.79 TFLOPS against the single multiply's 1.18.  Held to
  // one multiply it climbs to 4096-8192 and reads 1.37, int8 1.80 TOPS
  // against 1.47 -- at the price of iterations of up to half a minute there.
  constexpr double kMaxIterUs = 2.0e6; // one multiply, predicted

  // On a GPU one run is bounded too (gpuRunCapUs, --max-time-ml-gpu): a chain
  // can reach the device as one submission, and a driver resets a GPU that
  // one submission holds too long.  ONNX Runtime's WebGPU provider submits
  // every sixteen dispatches, and on a Galaxy S24 the multiply cap let the
  // 4096-wide fp32 chain through at half a second a multiply -- 7.4 s of
  // work in its first submission, after 1024 and 2048 had read 262 and 259
  // GFLOPS -- and the device was reset 2.8 s in.
  //
  // The first rung has no rate to be predicted from, and a 1024-wide chain is
  // 34 GFLOP: past 1.5 s on a GPU slower than 23 GFLOPS.  So a chain this
  // wide, an eighth of the work, is timed first (mlLadderScouts) and stands
  // in for the rung before.  It is no rung itself: the row neither publishes
  // it nor counts it toward the plateau.  A row it says is too slow for
  // kMinDim climbs from kScoutDim instead.
  constexpr int64_t kScoutDim = 512;

  // Everything a rung holds at once (onnxHeldBytes: the operands, and every
  // layer's output), capped at a quarter of physical memory -- a fixed
  // ceiling here would be a crash on a phone and a needless limit on a
  // workstation; see xpupeak::memoryBudget -- and at 8 GB, which still admits
  // the 8192-wide integer and 4-bit chains CPU providers peak at.  On a
  // Threadripper's CPU provider the 4096-wide fp32 chain, 1 GB of weights,
  // peaked 3.2 GB above them, and a count of the operands alone admitted it
  // on the 15.8 GB phone the same rung through LiteRT had killed.
  static uint64_t maxRungBytes() { return xpupeak::memoryBudget(8ull << 30); }

  // And the operands alone are capped by protobuf.  An ONNX model is a
  // protobuf message, whose serialized size cannot exceed 2 GiB, and the
  // weights live inside it as initializers -- so a size the machine has
  // memory for can still be unbuildable.  Operands of 2 GiB draw ORT's "Model
  // data size exceeds maximum supported size (2GB)", which is a property of
  // the format rather than of the device and does not belong in a memory
  // budget.  The slack leaves room for the graph around the weights.
  constexpr uint64_t kProtobufCeiling = (2ull << 30) - (64ull << 20);

  // Per-size budget for the timed phase.  Lower than the 5 s a single-size test
  // would use, since the ladder measures several.
  constexpr unsigned int kSizeBudgetUs = 2000000;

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

} // namespace

int OnnxPeak::runGemm(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg)
{
  // The longest one run may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(ep.deviceType, cfg);

  logger::TestSpec spec{"flops",
      "Matrix-multiply rate on this provider, one data type per row: sixteen "
      "chained matmuls in one dispatch, swept over layer width -- and, where "
      "wider square layers fell off, over taller activations against "
      "narrower layers -- and reported at its best.  int8 runs a second time "
      "as 1x1 convolutions and reports the faster.  A model the provider cannot "
      "run entirely on its device, or does not run in the arithmetic its row is "
      "named for, reports unsupported.",
      TestShape::Heterogeneous, "data type"};
  // Revision 2 (3.0.1): sixteen chained multiplies from a live seed, where
  // 3.0.0 timed one multiply per dispatch -- QNN's HTP read a single int8
  // 8192-cube at 13 TOPS and the chain at 35.
  // Revision 2 (4.0.0): on a CPU provider the thread that calls the runtime
  // takes the core its pool leaves it (onnx_threads.h).  Left to the
  // scheduler on a Threadripper PRO 3955WX it shared a core with a pool
  // thread in most runs, and fp32 read 0.69-1.65 TFLOPS from run to run,
  // where it now reads 1.64-1.66.
  // Revision 3 (4.0.0): a size that was cheap to run and build no longer ends
  // the climb (LadderPlateau, include/common/ml_ladder.h), so a row whose
  // peak lies past two flat sizes now reaches it.
  spec.revision = 3;
  auto test = currentDeviceScope->beginTest(spec);

  // runAll also clears per EP before dispatching; this entry clear keeps
  // direct runGemm callers (tests, future entry points) from inheriting a
  // stale record from an earlier run in the same process.
  onnxClearGemmFolded(ep);

  // Set once any ladder on this provider is caught folding its resident
  // product.  A compiler that evaluated one constant matmul at build time
  // evaluates the next, and on QNN learning that again costs a minute of
  // compiling per row, so later rows start on their first live shape.  A
  // live shape can never be the wrong answer, only a pass slower.
  bool providerFolds = false;

  // What one ladder -- one variant in one shape -- found.
  struct Ladder
  {
    double best = 0.0;
    int64_t bestDim = 0;
    OnnxLiveShape shape = OnnxLiveShape::ResultScaled;
    std::string err;
    ResultStatus errStatus = ResultStatus::Unsupported;
    // Set by the folding guards below; drives the paired suppression in
    // runNumericError (see onnx_probe.h).
    bool folded = false;
    int64_t firstDim = 0;
    std::string depthClause;   // where a quantized answer's proof stops (xpupeak::depthClause)
    // Sizes the provider's runtime sent elsewhere (onnx_session.h,
    // offDevice): below the first measured rung the ladder climbs past
    // them, above it they end the ladder, and the row says both.
    int offDeviceBelow = 0;
    int64_t offDeviceAbove = 0;
    // The first measured size reduced through the rank-4 view, or 0.
    int64_t rank4From = 0;
    // Rows of activations at the best rung: 0 for a square one, else a tall
    // rung's (kTallCliffShare).
    int64_t bestRows = 0;
  };

  // One doubling ladder.  `rowView` is the row's and sticks: it starts as the
  // view the probe raced (onnxGemmReduceView), and one refused at some size
  // falls back -- TwoStep to the column maxima, those to the rank-4 view --
  // for every size after.  A rank-4 fallback is remembered for every later
  // graph on the provider (onnxPrefersRank4Reduce).
  auto ladder = [&](const Variant &v, const OnnxProbeResult &pr,
                    OnnxLiveShape shape, int layers,
                    OnnxReduceView &rowView) -> Ladder {
    Ladder L;
    L.shape = shape;
    const bool foldable = (shape == OnnxLiveShape::ResultScaled);
    const char *tag = v.label;
    // A foldable graph keeps the column maxima.  Its product is a constant,
    // and reduced to one value it is a constant small enough for a compiler
    // to evaluate while it builds: TensorRT did exactly that to NVFP4's
    // single result-scaled multiply on an RTX 5060 -- 59 us at 1024 against
    // a 55 us submission, a rung the column maxima had timed at 24 TFLOPS on
    // the way to 238 -- and folds none of the row-shaped forms.  A live shape
    // has nothing constant to evaluate, so the race decides there.
    OnnxReduceView view = (foldable && rowView == OnnxReduceView::TwoStep)
                              ? OnnxReduceView::Rows
                              : rowView;

    // A rung that fails is logged whatever the row ends up saying.  Above a
    // measured rung the row publishes the rungs below it, and the failure
    // would leave no trace of its own: an S24's WebGPU provider timed 1024
    // and 2048 and lost its device at 4096, and only the runtime's log said
    // so.
    auto logFailure = [&](int64_t D, const char *what, const std::string &why) {
      XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d %s: %s\n",
                   ep.providerKey.c_str(), tag, (long long)D, layers, what,
                   why.empty() ? "no reason given" : why.c_str());
    };

    int rungs = 0;
    // Why the ladder ended, for the single-rung verdict below.
    bool endedOnWork = false; // memory or measured time: real work happened

    // First and last timings with their sizes, to confirm the work actually
    // happened (see the folding check after the loop).
    double firstUs = 0.0, lastUs = 0.0;
    int64_t lastDim = 0;
    double lastRate = 0.0;
    double prevCreateUs = 0.0, prevPrevCreateUs = 0.0;
    double prevUs = 0.0;
    int64_t prevD = 0;
    LadderPlateau plateau;
    // Every measured rung, for the tall rungs after the loop: whether the
    // ladder fell off past its best, and what the best one took to build.
    struct Rung
    {
      int64_t D;
      double rate, createUs;
    };
    std::vector<Rung> measured;

    // What a size is called in this ladder's messages.
    auto sizeName = [&](int64_t D) {
      return "a " + std::to_string(D) +
             (layers > 1 ? "-wide chain" : "-cube multiply");
    };

    // The first rung is predicted from a kScoutDim chain (mlLadderScouts).
    // A scout that cannot be built or run leaves it unpredicted, as it is on
    // an NPU.
    double scoutUs = 0.0, scoutBuildUs = 0.0;
    int64_t startDim = kMinDim;
    if (mlLadderScouts(ep.deviceType) && !xpupeak::cancelRequested())
    {
      GemmSetup s;
      xpupeak::MlBuild b({"gemm", tag, std::to_string(kScoutDim) + "^3 x" + std::to_string(layers) + " scout",
                          xpupeak::mlChainSize(tag, (double)kScoutDim, (double)kScoutDim, layers)},
                         xpupeak::MlBuildPlan::first(kOnnxMaxCreateUs));
      if (b.run([&] {
            s = makeSetup(rt, ep, v, kScoutDim, /*profile=*/false, pr.actDtype, pr.reduceInFloat,
                          pr.wgtDtype, shape, /*verifyPlacement=*/true, view, layers);
            return s.session != nullptr;
          }))
        scoutBuildUs = b.us();
      if (s.session && timeRuns(rt, s, 1) > 0.0) // compile + warmup
        scoutUs = timeRuns(rt, s, 1);
      if (scoutUs > 0.0)
      {
        lastRate = 2.0 * (double)kScoutDim * (double)kScoutDim *
                   (double)kScoutDim * layers / scoutUs;
        const double firstUs =
            2.0 * (double)kMinDim * (double)kMinDim * (double)kMinDim * layers / lastRate;
        if ((runCapUs > 0.0 && firstUs > runCapUs) || firstUs / layers > kMaxIterUs)
          startDim = kScoutDim;
        XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d scout %.1f ms%s\n",
                     ep.providerKey.c_str(), tag, (long long)kScoutDim, layers,
                     scoutUs / 1.0e3,
                     startDim == kScoutDim
                        ? ", too slow for the first size: climbing from the scout's"
                        : "");
      }
      else
      {
        scoutUs = 0.0;
        logFailure(kScoutDim, "scout failed, first rung unpredicted",
                   s.error);
      }
      destroySetup(rt, s);
    }

    // The widest layers a quantized answer was proven over (ArithProof::upTo).
    int64_t upTo = kMaxDim;
    if (v.qdq || v.nvfp4)
    {
      const xpupeak::ArithProof &p = proof(rt, ep, v.label, shape);
      L.depthClause = xpupeak::depthClause(p);
      if (p.upTo > 0)
        upTo = std::min(upTo, p.upTo);
    }

    for (int64_t D = startDim; D <= upTo; D *= 2)
    {
      if (xpupeak::cancelRequested())
        break;

      // Would this size fit, and would one iteration finish in reasonable
      // time at the rate the previous size managed?  The operand estimate
      // follows the shape -- the float-scaled QDQ form holds its activations
      // as fp32 -- and on a phone an under-estimate here is an out-of-memory
      // kill rather than a slow row.
      const uint64_t weightBytes = operandBytes(v, D, shape, layers);
      const uint64_t outputBytes = (uint64_t)(layers + 1) * layerOutputBytes(v, D);
      const uint64_t held = onnxHeldBytes(ep, weightBytes, outputBytes);
      const uint64_t budget = maxRungBytes();
      const std::string onDevice = onnxDeviceMemoryShortfall(ep, weightBytes, outputBytes);
      if (weightBytes > kProtobufCeiling || held > budget || !onDevice.empty())
      {
        if (weightBytes > kProtobufCeiling)
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 needs %llu MB of operands, "
                       "past protobuf's 2 GB, stopping\n",
                       ep.providerKey.c_str(), tag,
                       (long long)D, (unsigned long long)(weightBytes >> 20));
        else if (held > budget)
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 needs %llu MB of a %llu MB "
                       "budget, stopping\n",
                       ep.providerKey.c_str(), tag, (long long)D,
                       (unsigned long long)(held >> 20),
                       (unsigned long long)(budget >> 20));
        else
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3: %s, stopping\n", ep.providerKey.c_str(), tag,
                       (long long)D, onDevice.c_str());
        endedOnWork = true;
        break;
      }
      const double ops =
          2.0 * (double)D * (double)D * (double)D * layers;
      if (lastRate > 0.0)
      {
        const double predictedUs = ops / lastRate;
        const bool runTooLong = runCapUs > 0.0 && predictedUs > runCapUs;
        if (runTooLong || predictedUs / layers > kMaxIterUs)
        {
          if (runTooLong)
            XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d would keep the GPU "
                         "busy ~%.2f s a run, past --max-time-ml-gpu (%.2f s), "
                         "stopping\n",
                         ep.providerKey.c_str(), tag, (long long)D, layers,
                         predictedUs / 1.0e6, runCapUs / 1.0e6);
          else
            XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 would take ~%.1f s per "
                         "multiply, stopping\n",
                         ep.providerKey.c_str(),
                         tag, (long long)D, predictedUs / layers / 1.0e6);
          // Before any rung that prediction is the scout's, and it is all
          // the row has to say.
          if (rungs == 0 && L.err.empty())
          {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%.1f s", predictedUs / 1.0e6);
            L.err = (D == kScoutDim
                         ? sizeName(kScoutDim) + " took about " + buf + " a run, "
                         : "at the rate " + sizeName(kScoutDim) + " ran, " +
                               sizeName(D) + " would take about " + buf + " a run, ") +
                    (runTooLong
                         ? "longer than --max-time-ml-gpu lets one run hold a "
                           "GPU -- a driver may reset a GPU held longer -- "
                         : "longer than one multiply may take, ") +
                    "so no size was measured";
            L.errStatus = ResultStatus::Error;
          }
          endedOnWork = true;
          break;
        }
      }
      // The compile cap, checked before paying for the build
      // (xpupeak::MlBuild): each size is predicted from the ladder's last two
      // builds (mlPredictCreateUs), the first from the scout's, one doubling
      // narrower or the same width, and with neither it is a first build.
      const xpupeak::MlBuildPlan plan =
          prevCreateUs > 0.0
              ? xpupeak::MlBuildPlan::doubling(prevCreateUs, prevPrevCreateUs,
                                               /*confirming=*/plateau.flat > 0, kOnnxMaxCreateUs)
              : xpupeak::MlBuildPlan::predicted(
                    D == kScoutDim ? scoutBuildUs : xpupeak::mlPredictCreateUs(scoutBuildUs, 0.0, false),
                    kOnnxMaxCreateUs);
      bool refused = false;
      auto build = [&](OnnxReduceView rv, double &createUs, bool &overran) {
        GemmSetup g;
        xpupeak::MlBuild b({"gemm", tag,
                            std::to_string(D) + "^3 x" + std::to_string(layers) +
                                (rv == OnnxReduceView::Rows ? std::string()
                                                            : std::string(" (reduced ") + viewNameFor(rv) + ")"),
                            xpupeak::mlChainSize(tag, (double)D, (double)D, layers)},
                           plan);
        if (b.refused())
        {
          g.error = b.reason();
          refused = true;
          return g;
        }
        b.run([&] {
          g = makeSetup(rt, ep, v, D, /*profile=*/false, pr.actDtype, pr.reduceInFloat, pr.wgtDtype,
                        shape, /*verifyPlacement=*/true, rv, layers);
          return g.session != nullptr;
        });
        createUs = b.us();
        overran = b.overran();
        return g;
      };
      double createUs = 0.0;
      bool overran = false;
      GemmSetup g = build(view, createUs, overran);
      if (refused)
      {
        // Before any rung, the scout's prediction is all the row has to say.
        if (rungs == 0 && L.err.empty())
        {
          L.err = g.error;
          L.errStatus = ResultStatus::Unsupported;
        }
        break;
      }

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
      bool retried = false; // the retry logs every refusal itself
      if (!g.session && !g.offDevice && view != OnnxReduceView::Rank4 &&
          !v.conv1x1 &&
          onnxFailureStatus(g.error) == ResultStatus::Unsupported &&
          !onnxReasonIsOutOfMemory(g.error) && !xpupeak::cancelRequested())
      {
        retried = true;
        std::vector<OnnxReduceView> next;
        if (view == OnnxReduceView::TwoStep)
          next.push_back(OnnxReduceView::Rows);
        next.push_back(OnnxReduceView::Rank4);
        std::string why = g.error;
        for (OnnxReduceView nv : next)
        {
          if (xpupeak::cancelRequested())
            break;
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 refused (%s); retrying the "
                       "reduction %s\n",
                       ep.providerKey.c_str(), tag, (long long)D, why.c_str(),
                       viewNameFor(nv));
          double retryUs = 0.0;
          bool retryOverran = false;
          GemmSetup r = build(nv, retryUs, retryOverran);
          if (r.session)
          {
            // Every later size builds once, in this view, so this build's
            // time is the one the compile gate should extrapolate from.
            view = nv;
            if (nv == OnnxReduceView::Rank4)
              onnxNoteRank4Reduce(rt, ep);
            destroySetup(rt, g);
            g = std::move(r);
            createUs = retryUs;
            overran = retryOverran;
            break;
          }
          why = r.error;
          destroySetup(rt, r);
        }
        if (!g.session)
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 refused in every view (%s)\n",
                       ep.providerKey.c_str(), tag, (long long)D, why.c_str());
      }

      if (!g.session)
      {
        if (L.err.empty())
          L.err = g.error;
        if (g.offDevice)
        {
          // The runtime placed this size on another unit.  Below the first
          // rung that ran, too small for its planner is not too big for the
          // unit -- Core ML's Neural Engine declines a 1024-cube and takes
          // the 2048 -- so the ladder climbs on, for a few sizes: a shape
          // the unit cannot run at all will not become runnable by growing,
          // and each refused size still costs a compile.  Above a measured
          // rung it is the unit declining larger work, which ends the
          // ladder the way any other limit does.
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 %s\n", ep.providerKey.c_str(),
                       tag, (long long)D, g.error.c_str());
          if (rungs > 0)
          {
            L.offDeviceAbove = D;
            break;
          }
          prevPrevCreateUs = prevCreateUs;
          prevCreateUs = createUs;
          if (++L.offDeviceBelow < kOnnxOffDevicePatience)
            continue;
        }
        else if (!retried)
          logFailure(D, "session failed", g.error);
        // Larger sizes need strictly more of everything, so nothing above
        // this one can succeed either.
        break;
      }
      if (view == OnnxReduceView::Rank4 && L.rank4From == 0)
        L.rank4From = D;

      const double per_iter_us =
          warmAndProbe([&](unsigned n) { return timeRuns(rt, g, n); }, warmupCount);
      if (per_iter_us <= 0.0)
      {
        logFailure(D, "run failed", g.error);
        if (L.err.empty())
        {
          L.err = g.error.empty() ? "run failed" : g.error;
          L.errStatus = ResultStatus::Error;
        }
        destroySetup(rt, g);
        break;
      }

      unsigned int iters = pickIters(per_iter_us, kSizeBudgetUs,
                                     forceIters ? specifiedIters : 0,
                                     xpupeak::kMlMaxIters);
      // The probe was one whole iteration, so when the budget affords only
      // one, it already is the measurement -- and at that end of the ladder
      // repeating it is the most expensive thing the sweep does.
      double mean_us = (iters > 1) ? timeRuns(rt, g, iters) : per_iter_us;
      // A run the device is lost under can still come back a success -- on
      // the S24 the run the reset cut short did, and only the next one failed
      // -- so a size timed across a loss is no reading, whatever it returned.
      if (mean_us > 0.0 && ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
      {
        mean_us = -1.0;
        g.error = "the device was lost while this size was timed";
      }
      if (mean_us <= 0.0)
      {
        logFailure(D, "timed runs failed", g.error);
        if (L.err.empty())
        {
          L.err = g.error.empty() ? "run failed" : g.error;
          L.errStatus = ResultStatus::Error;
        }
      }
      // What the timed runs computed (onnxNonFiniteReason), read once they
      // are over: the row of column maxima, or TwoStep's one value.
      const std::string wrong =
          (mean_us > 0.0)
              ? onnxNonFiniteReason(g.outBuf.data(), g.outCount, g.outDtype,
                                    layers > 1 ? "at " + std::to_string(D) +
                                                     "-wide layers"
                                               : "at " + std::to_string(D) +
                                                     " cubed")
              : std::string();
      destroySetup(rt, g);
      if (mean_us <= 0.0)
        break;
      // A wrong answer withholds the whole row, not just the rungs from here
      // up: TensorRT's blocked-int8 fold returned finite garbage beside its
      // NaNs at one width, so a rung that came back finite is no alibi.  Nor
      // does the ladder drop to another live shape, which spells the same
      // arithmetic differently and is no way around a wrong answer.
      if (!wrong.empty())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d, %s: %s\n",
                     ep.providerKey.c_str(), tag, (long long)D, layers,
                     onnxLiveShapeName(shape), wrong.c_str());
        L.best = 0.0;
        L.err = wrong;
        L.errStatus = ResultStatus::Error;
        break;
      }

      rungs++;
      if (firstUs == 0.0)
      {
        firstUs = mean_us;
        L.firstDim = D;
      }
      lastUs = mean_us;
      lastDim = D;

      const double rate = ops * 1.0e6 / mean_us;
      // Rate per FLOP-count is what the ladder is searching on; the raw rate
      // in ops/us drives the time prediction for the next rung.
      lastRate = ops / mean_us;
      XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d -> %.3f\n",
                   ep.providerKey.c_str(), tag, (long long)D, layers, rate);

      // Per-doubling fold detector, for the foldable shape only.  A folded
      // graph leaves dispatch plus a reduction over D elements, so its time
      // barely moves while the work grows 8x: QNN read ~170 us at both 1024
      // and 2048.
      //
      // The comparison is on *work* -- the time left once the provider's
      // per-submission charge is taken off, which the 32^3 probe measured on
      // this same graph.  Raw times will not do.  Windows TensorRT charges
      // 114 us to accept anything, so its nvfp4 rungs read 163.5 and 325.9
      // us: 1.99x, a hair under the 2x a raw test demands, and the row was
      // refused as folded on a card that measures 215 TFLOPS there.  Net of
      // dispatch those rungs are 49.5 and 211.9 us -- 4.3x for 8x the work,
      // exactly the climb of a provider approaching its peak.  A rate test
      // is worse still for the same reason.
      //
      // A rung whose whole time is inside the dispatch charge computed
      // nothing at all, which is a fold by itself (DirectML: 153.6 us at
      // 1024 against a 156 us submission).  The live shapes cannot fold, so
      // their ladders are never second-guessed.
      const double dispatchUs = (pr.probeUs > 0.0) ? pr.probeUs : 0.0;
      const double work = mean_us - dispatchUs;
      const double prevWork = prevUs - dispatchUs;

      // Two questions, and the first needs only one rung.  A rung whose work
      // disappears into the cost of submitting it computed nothing: DirectML
      // spent 153.6 us on a 1024-cube it charges 156 us merely to accept.
      // That is a fold on its own, and catching it here rather than by
      // comparing rungs is what lets a provider whose compile budget affords
      // a single size still be judged.
      const bool computedNothing =
          foldable && dispatchUs > 0.0 && work < kFoldWorkFloor * dispatchUs;
      // And then: did the work grow with the size?  Eight times the arithmetic
      // has to cost at least twice the time however much the rate improves --
      // a folded graph's residue is the reduction, which grows with D rather
      // than D cubed.
      const bool workFlat = foldable && prevUs > 0.0 && D == prevD * 2 &&
                            prevWork > 0.0 && work < prevWork * 2.0;
      if (computedNothing || workFlat)
      {
        if (computedNothing)
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 took %.1f us against a %.1f us "
                       "submission -- it computed nothing, constants were "
                       "folded\n",
                       ep.providerKey.c_str(), tag, (long long)D, mean_us,
                       dispatchUs);
        else
          XPUPEAK_VLOG("gemm[%s/%s]: %.1f us at %lld vs %.1f us at %lld, "
                       "less a %.1f us submission -- %.2fx for 8x the work, "
                       "constants were folded\n",
                       ep.providerKey.c_str(), tag, prevUs,
                       (long long)prevD, mean_us, (long long)D, dispatchUs,
                       work / prevWork);
        L.best = 0.0;
        L.err = "this provider folded the operands at compile time: the "
                "timed runs measure dispatch plus a reduction of a "
                "precomputed result rather than the matrix multiply, so "
                "the timings do not scale with the problem size and mean "
                "nothing";
        L.errStatus = ResultStatus::Error;
        L.folded = true;
        break;
      }
      prevUs = mean_us;
      prevD = D;
      measured.push_back({D, rate, createUs});

      // Climb to the plateau (kOnnxPlateauGain, one grace size).
      if (rate > L.best * kOnnxPlateauGain)
      {
        plateau.gained();
        L.best = rate;
        L.bestDim = D;
      }
      else
      {
        if (rate > L.best)
        {
          L.best = rate;
          L.bestDim = D;
        }
        if (ladderDropEnds(rate, L.best, 8.0 * mean_us))
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 fell to %.0f%% of the best, and the next "
                       "size would take ~%.0f s a run, stopping\n",
                       ep.providerKey.c_str(), tag, (long long)D, 100.0 * rate / L.best,
                       8.0 * mean_us / 1.0e6);
          break;
        }
        if (plateau.ends(mean_us, createUs, kOnnxPlateauStrikes))
        {
          XPUPEAK_VLOG("gemm[%s/%s]: plateau past %lld^3\n",
                       ep.providerKey.c_str(), tag, (long long)L.bestDim);
          break;
        }
      }

      // A rung that measured slower than the ceiling ends the ladder here.
      //
      // The gate at the top of the loop asks the same question of the *next*
      // size, but it has to answer it by extrapolating from the rate of the
      // size before -- and an extrapolation cannot see a cliff, which is
      // exactly what it is being asked to look for.  A provider that falls
      // off one reads as fast right up to the rung that collapses: Core ML
      // runs fp16 at 6.1 TFLOPS at 4096 and 0.34 at 8192, so the prediction
      // for 8192 came out nineteen times short of the truth.
      //
      // This one is not a prediction.  The rung has been measured, its
      // multiplies took longer than one is allowed to take, and the next size
      // is eight times the work -- so there is nothing above this worth the
      // wait, whatever the rate did.
      if (per_iter_us / layers > kMaxIterUs)
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 measured %.1f s per multiply, "
                     "stopping\n",
                     ep.providerKey.c_str(), tag,
                     (long long)D, per_iter_us / layers / 1.0e6);
        endedOnWork = true;
        break;
      }
      // The same for a GPU's run (gpuRunCapUs): this one held the device
      // longer than --max-time-ml-gpu and survived it, and the next would hold
      // it eight times as long.
      if (runCapUs > 0.0 && per_iter_us > runCapUs)
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 x%d measured %.2f s a run, "
                     "past --max-time-ml-gpu (%.2f s), stopping\n",
                     ep.providerKey.c_str(), tag, (long long)D, layers,
                     per_iter_us / 1.0e6, runCapUs / 1.0e6);
        endedOnWork = true;
        break;
      }

      // A rung that compiled past the cap anyway is kept, and ends the
      // ladder.  The first rung is allowed past it once -- its time seeds
      // the next size's plan, which the guard then refuses, after the gates
      // above have said whether the ladder ended on real work.
      if (D != startDim && overran)
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %lld^3 compiled past the cap, stopping\n",
                     ep.providerKey.c_str(), tag, (long long)D);
        break;
      }
      prevPrevCreateUs = prevCreateUs;
      prevCreateUs = createUs;
    }

    // Whole-ladder backstop for the foldable shape: real work grows with the
    // cube of the size -- 64x across a 1024-to-8192 ladder -- so anything
    // close to flat means nothing was computed.  The tolerance has to clear
    // what a legitimately improving rate does to the time: TensorRT's int8
    // improves 9.4x between 1024 and 16384, so its time grows 433x where the
    // work grew 4096x, and a factor of 8 once threw away a correct 124 TOPS
    // reading.  A rate improving 64x across one ladder has never been
    // observed.
    double expectedGrowth = 1.0;
    for (int64_t d = L.firstDim; d > 0 && d < lastDim; d *= 2)
      expectedGrowth *= 8.0; // each doubling is 8x work
    if (foldable && L.best > 0.0 && firstUs > 0.0 && lastDim > L.firstDim &&
        lastUs < firstUs * expectedGrowth / 64.0)
    {
      XPUPEAK_VLOG("gemm[%s/%s]: %.1f us at %lld vs %.1f us at %lld -- "
                   "work does not scale, constants were folded\n",
                   ep.providerKey.c_str(), tag, firstUs,
                   (long long)L.firstDim, lastUs, (long long)lastDim);
      L.best = 0.0;
      L.err = "this runtime folded the operands at load time: it accepted "
              "the request to disable constant folding and ignored it, "
              "which ONNX Runtime did before about 1.18, so the timings "
              "do not scale with the problem size and mean nothing";
      L.errStatus = ResultStatus::Error;
      L.folded = true;
    }

    // A foldable ladder that ended after one rung has nothing to compare
    // that rung against.  When it ended because the next size would not fit
    // or the rung itself took seconds, real work demonstrably happened; when
    // a compile-time gate ended it, the gate is the fold's own signature --
    // a compiler evaluating 2 GFLOP with reference code takes a minute --
    // and the one timing is indistinguishable from dispatch.  QNN published
    // 12 TFLOPS fp32, 12 TFLOPS fp16 and 12 TOPS int8 from one rung each,
    // all the same 179 us, before this rule existed.
    if (foldable && L.best > 0.0 && rungs == 1 && !endedOnWork)
    {
      XPUPEAK_VLOG("gemm[%s/%s]: one rung, ended on a compile-time gate; "
                   "cannot rule out folding\n",
                   ep.providerKey.c_str(), tag);
      L.best = 0.0;
      L.err = "only one size could be measured before the provider's "
              "compile time ran out, so nothing confirms the timing "
              "scaled with the work rather than measuring dispatch";
      L.errStatus = ResultStatus::Error;
      L.folded = true;
    }

    // The tall rungs (kTallCliffShare): only on a chain that measured a best
    // and then fell off it at a wider square rung.
    const bool fellOff =
        std::any_of(measured.begin(), measured.end(), [&](const Rung &r) {
          return r.D > L.bestDim && r.rate < L.best * kTallCliffShare;
        });
    const int64_t K = L.bestDim / 2;
    if (layers > 1 && L.best > 0.0 && !L.folded && fellOff && K >= kMinTallDim &&
        !xpupeak::cancelRequested())
    {
      const int64_t squareDim = L.bestDim;
      XPUPEAK_VLOG("gemm[%s/%s]: fell off past %lld-wide layers; trying "
                   "%lld-wide layers with taller activations\n",
                   ep.providerKey.c_str(), tag, (long long)squareDim,
                   (long long)K);
      // The first tall rung does the best square rung's multiply-adds, so its
      // time and compile are predicted from that rung's; each one after
      // doubles the rows -- twice the run, about the same weights.
      double predRate = L.best / 1.0e6; // ops per microsecond
      double prevTallCreateUs = 0.0;
      for (const Rung &r : measured)
        if (r.D == squareDim)
          prevTallCreateUs = r.createUs;
      bool climbing = false;
      int tallStrikes = 0;
      for (int64_t M = 4 * squareDim; M <= kMaxTallRowsPerDim * squareDim;
           M *= 2)
      {
        if (xpupeak::cancelRequested())
          break;
        const std::string size = std::to_string(M) + " x " + std::to_string(K);
        const uint64_t weightBytes = operandBytes(v, K, shape, layers, M);
        const uint64_t outputBytes = (uint64_t)(layers + 1) * layerOutputBytes(v, K, M);
        const uint64_t held = onnxHeldBytes(ep, weightBytes, outputBytes);
        if (weightBytes > kProtobufCeiling || held > maxRungBytes() ||
            !onnxDeviceMemoryShortfall(ep, weightBytes, outputBytes).empty())
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s needs %llu MB, past the memory "
                       "budget or protobuf's 2 GB, stopping\n",
                       ep.providerKey.c_str(), tag, size.c_str(),
                       (unsigned long long)(std::max(weightBytes, held) >> 20));
          break;
        }
        const double ops = 2.0 * (double)M * (double)K * (double)K * layers;
        const double predictedUs = ops / predRate;
        if ((runCapUs > 0.0 && predictedUs > runCapUs) ||
            predictedUs / layers > kMaxIterUs)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s would take ~%.2f s a run, "
                       "stopping\n",
                       ep.providerKey.c_str(), tag, size.c_str(),
                       predictedUs / 1.0e6);
          break;
        }
        xpupeak::MlBuild b({"gemm", tag, size + " x" + std::to_string(layers),
                            xpupeak::mlChainSize(tag, (double)M, (double)K, layers)},
                           xpupeak::MlBuildPlan::predicted(
                               xpupeak::mlPredictRowsCreateUs(prevTallCreateUs, M == 4 * squareDim ? 1.0 : 2.0),
                               kOnnxMaxCreateUs));
        if (b.refused())
          break;
        GemmSetup g;
        b.run([&] {
          g = makeSetup(rt, ep, v, K, /*profile=*/false, pr.actDtype, pr.reduceInFloat, pr.wgtDtype,
                        shape, /*verifyPlacement=*/true, view, layers, M);
          return g.session != nullptr;
        });
        const double createUs = b.us();
        if (!g.session)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s x%d refused, stopping: %s\n",
                       ep.providerKey.c_str(), tag, size.c_str(), layers,
                       g.error.empty() ? "no reason given" : g.error.c_str());
          destroySetup(rt, g);
          break;
        }
        const double per_iter_us = warmAndProbe(
            [&](unsigned n) { return timeRuns(rt, g, n); }, warmupCount);
        double mean_us = per_iter_us;
        if (per_iter_us > 0.0)
        {
          const unsigned int iters = pickIters(
              per_iter_us, kSizeBudgetUs, forceIters ? specifiedIters : 0,
              xpupeak::kMlMaxIters);
          if (iters > 1)
            mean_us = timeRuns(rt, g, iters);
        }
        if (mean_us > 0.0 && ep.deviceType != DeviceType::Cpu &&
            onnxDeviceLost())
        {
          mean_us = -1.0;
          g.error = "the device was lost while this size was timed";
        }
        const std::string wrong =
            (mean_us > 0.0)
                ? onnxNonFiniteReason(g.outBuf.data(), g.outCount, g.outDtype,
                                      "at " + std::to_string(K) +
                                          "-wide layers with " +
                                          std::to_string(M) +
                                          "-row activations")
                : std::string();
        destroySetup(rt, g);
        if (mean_us <= 0.0)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s x%d timed runs failed, stopping: "
                       "%s\n",
                       ep.providerKey.c_str(), tag, size.c_str(), layers,
                       g.error.empty() ? "no reason given" : g.error.c_str());
          break;
        }
        // A wrong answer withholds the row, as it does at a square rung.
        if (!wrong.empty())
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s x%d, %s: %s\n",
                       ep.providerKey.c_str(), tag, size.c_str(), layers,
                       onnxLiveShapeName(shape), wrong.c_str());
          L.best = 0.0;
          L.bestRows = 0;
          L.err = wrong;
          L.errStatus = ResultStatus::Error;
          break;
        }
        // The square ladder's first question, asked again: a rung whose time
        // all went on its submission computed nothing, and is no reading.
        if (foldable && pr.probeUs > 0.0 &&
            mean_us - pr.probeUs < kFoldWorkFloor * pr.probeUs)
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s took %.1f us against a %.1f us "
                       "submission -- it computed nothing, stopping\n",
                       ep.providerKey.c_str(), tag, size.c_str(), mean_us,
                       pr.probeUs);
          break;
        }

        const double rate = ops * 1.0e6 / mean_us;
        predRate = ops / mean_us;
        XPUPEAK_VLOG("gemm[%s/%s]: %s x%d -> %.3f\n",
                     ep.providerKey.c_str(), tag, size.c_str(), layers, rate);
        if (rate > L.best * kOnnxPlateauGain)
        {
          L.best = rate;
          L.bestDim = K;
          L.bestRows = M;
          climbing = true;
          tallStrikes = 0;
        }
        else
        {
          const bool gained = rate > L.best;
          if (gained)
          {
            L.best = rate;
            L.bestDim = K;
            L.bestRows = M;
          }
          // A first tall rung slower than the square best ends the phase.
          // One that beat it by any margin spends the rows' one grace
          // instead: its rows are the fewest the phase tries, and on an Arc
          // A380 they had not yet filled the card -- 8192, 16384 and 32768
          // rows read 23.1, 24.7 and 25.6 TFLOPS at 1024-wide layers -- so
          // the built-in OpenVINO's fp32, whose first rung came in 10.0% up
          // to the third figure, stopped there at 22.7.
          if (!climbing && !gained)
          {
            XPUPEAK_VLOG("gemm[%s/%s]: %s did not gain on %lld-wide "
                         "layers, stopping\n",
                         ep.providerKey.c_str(), tag, size.c_str(),
                         (long long)squareDim);
            break;
          }
          climbing = true;
          if (++tallStrikes >= kOnnxPlateauStrikes)
          {
            XPUPEAK_VLOG("gemm[%s/%s]: plateau past %lld x %lld\n",
                         ep.providerKey.c_str(), tag,
                         (long long)L.bestRows, (long long)K);
            break;
          }
        }
        // Measured past a cap: nothing taller is worth the wait.
        if (per_iter_us / layers > kMaxIterUs ||
            (runCapUs > 0.0 && per_iter_us > runCapUs) || b.overran())
        {
          XPUPEAK_VLOG("gemm[%s/%s]: %s x%d took %.2f s a run and %.1f s "
                       "to build, stopping\n",
                       ep.providerKey.c_str(), tag, size.c_str(), layers,
                       per_iter_us / 1.0e6, createUs / 1.0e6);
          break;
        }
        prevTallCreateUs = createUs;
      }
    }
    // A fallback this ladder took holds for the row's later shapes; the
    // foldable shape's own column maxima do not replace the raced view.
    if (!foldable || view == OnnxReduceView::Rank4)
      rowView = view;
    if (L.best <= 0.0)
      L.bestDim = 0;
    return L;
  };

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
  };
  auto measure = [&](const Variant &v) -> Row {
    Row row;
    auto refuse = [&](ResultStatus status, const std::string &reason) {
      row.status = status;
      row.reason = reason;
      return row;
    };
    const bool isInt = isIntVariant(v);
    // NVFP4 is the one row measured as a single multiply: chaining it would
    // mean requantizing every layer's product to NVFP4 with block scales
    // taken from the data at run time, which this test does not build.
    const int layers = v.nvfp4 ? 1 : kChainLayers;
    const bool chained = layers > 1;

    logger::EmitOptions &o = row.o;
    o.description = v.note;
    o.dims = v.dims;
    if (isInt)
      o.unit = "ops";
    // The int8 chain's two spellings race for one reading, which its form
    // says the winner of, so a format is all an id names.
    row.id = xpupeak::readingId(v.dims, {Dim::Dtype, Dim::Acc});

    // The probe already learned, at 32^3, whether this provider can run the
    // variant at all, which quantization scheme fuses, and which graph shape
    // keeps the multiply live without changing its arithmetic.  The ladder
    // reproduces exactly that.
    const auto &cache = onnxProbeGemmCache(rt, ep);
    auto it = cache.find(v.label);
    if (it == cache.end())
    {
      return refuse(ResultStatus::Unsupported,
                    "no probe result for " + std::string(v.label));
    }
    const OnnxProbeResult &pr = it->second;
    if (!pr.ok)
    {
      return refuse(onnxFailureStatus(pr.reason), pr.reason);
    }

    // A provider whose answer for the format is wrong has no rate worth
    // publishing (wrongAnswer, numeric_error.cpp): the accuracy matmul is
    // checked before a ladder is built.
    if (const std::string wrong = wrongAnswer(rt, ep, v.label); !wrong.empty())
    {
      XPUPEAK_VLOG("gemm[%s/%s]: %s\n", ep.providerKey.c_str(), v.label, wrong.c_str());
      return refuse(ResultStatus::Error, wrong);
    }
    // Nor does a 16-bit float row whose multiply ran wider say anything of its
    // format.
    if (const std::string wider = onnxWidenedReason(ep, v.dtype, pr.ranWider); !wider.empty())
    {
      XPUPEAK_VLOG("gemm[%s/%s]: %s\n", ep.providerKey.c_str(), v.label, wider.c_str());
      return refuse(ResultStatus::Unsupported, wider);
    }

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
    Ladder L;
    // A quantized shape whose answer is not the format's arithmetic is never
    // timed (unprovenAnswer): a provider may take one shape as an integer
    // multiply and another as floats.  A refutation says more than an answer
    // that could not be checked, so it is the reason kept.
    std::string unproven;
    bool refuted = false;
    for (size_t shi = 0; shi < shapes.size(); shi++)
    {
      if (const std::string why = unprovenAnswer(rt, ep, v.label, shapes[shi]); !why.empty())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %s: %s\n", ep.providerKey.c_str(), v.label,
                     onnxLiveShapeName(shapes[shi]), why.c_str());
        const bool says = proof(rt, ep, v.label, shapes[shi]).refuted();
        if (unproven.empty() || (says && !refuted))
          unproven = why;
        refuted = refuted || says;
        continue;
      }
      L = ladder(v, pr, shapes[shi], layers, view);
      if (L.folded)
        providerFolds = true;
      // Caught folding and another shape remains: drop to it (a live shape
      // the compiler cannot evaluate at build time) rather than reporting an
      // error.
      if (L.folded && shi + 1 < shapes.size())
      {
        XPUPEAK_VLOG("gemm[%s/%s]: %s folded, retrying %s\n",
                     ep.providerKey.c_str(), v.label,
                     onnxLiveShapeName(shapes[shi]), onnxLiveShapeName(shapes[shi + 1]));
        continue;
      }
      break; // settled: this shape produced the row (measurement or error)
    }

    // No shape left with a proven answer.  The accuracy row stays: it says
    // what the format costs here.
    if (!unproven.empty() && L.best <= 0.0 && (L.folded || L.err.empty()))
    {
      row.unproven = true;
      return refuse(ResultStatus::Unsupported, unproven);
    }

    if (L.best <= 0.0)
    {
      if (L.folded)
        onnxNoteGemmFolded(ep, v.label);
      return refuse(onnxFailureStatus(L.err, L.errStatus),
                    L.err.empty() ? "no supported datatype" : L.err);
    }

    // What the answer showed of the arithmetic: a 16-bit float row's total,
    // which is part of its name, and that a quantized row's is the format's.
    if (v.dtype == ONNX_DT_FLOAT16 || v.dtype == ONNX_DT_BFLOAT16)
    {
      const xpupeak::DType type = v.dtype == ONNX_DT_FLOAT16 ? xpupeak::DType::Fp16 : xpupeak::DType::Bf16;
      const xpupeak::TotalProof &sum = runningTotal(rt, ep, v.label);
      o.dims.set({Dim::Acc, xpupeak::totalAcc(sum, type)});
      o.description = xpupeak::totalClause(sum, xpupeak::toString(type)) + ".";
      row.id = xpupeak::readingId(o.dims, {Dim::Dtype, Dim::Acc});
    }
    else if (v.qdq || v.nvfp4)
      o.description += "  A check product came back exactly as " +
                       std::string(v.dims.find(toString(Dim::Dtype))->str()) +
                       " arithmetic gives it." + L.depthClause;

    // The format's sentence, then one about this run: the size it peaked
    // at, the kernel that ran and what it had to work around.  The live pass
    // and the seed's widening multiply sit inside the figure unsaid
    // (OnnxLiveSeed); the 4-D view reduces the same values with the same work.
    o.description += "  Fastest at " + std::to_string(L.bestDim) +
                     (chained ? "-wide layers" : " cubed");
    if (L.bestRows > 0)
      o.description += " with " + std::to_string(L.bestRows) +
                       "-row activations";
    if (!pr.ranAs.empty())
    {
      o.description += " as " + pr.ranAs;
      // Only int8 has a choice of scheme (schemesFor); the rest have one.
      if (isInt && pr.schemeName[0])
        o.description += " with " + std::string(pr.schemeName);
    }
    if (pr.castedActs)
      o.description += ", activations cast first";
    if (pr.reduceInFloat)
      o.description += ", product cast to fp32 before the reduction";
    if (L.rank4From > 0)
      o.description += ", reduced via a 4-D view";
    if (L.offDeviceBelow > 0 && L.offDeviceAbove > 0)
      o.description += "; sizes below " + std::to_string(L.firstDim) +
                       " and from " + std::to_string(L.offDeviceAbove) +
                       " ran on another unit";
    else if (L.offDeviceBelow > 0)
      o.description += "; sizes below " + std::to_string(L.firstDim) +
                       " ran on another unit";
    else if (L.offDeviceAbove > 0)
      o.description += "; from " + std::to_string(L.offDeviceAbove) +
                       " it ran on another unit";
    o.description += ".";
    if (xpupeak::markFp32Reduced(o.dims, o.description, v.note, answerCheck(rt, ep, v.label), "this provider's"))
      row.id = xpupeak::readingId(o.dims, {Dim::Dtype, Dim::Precision, Dim::Acc});
    o.dims.set({Dim::ProblemSize, L.bestDim});
    row.value = L.best;
    return row;
  };
  auto write = [&](const Row &row) {
    if (row.status == ResultStatus::Ok)
      test.emit(row.id, (float)row.value, row.o);
    else
      test.skip(row.id, row.status, row.reason, row.o);
  };

  for (size_t i = 0; i < kFpVariantCount; i++)
  {
    if (xpupeak::cancelRequested()) break;
    if (!isWeightOnly(kFpVariants[i]))
      write(measure(kFpVariants[i]));
  }
  // The int8 chain as MatMul layers and as 1x1 convolutions, each over its
  // whole ladder, and the faster reported with what the other read; neither
  // measured, the MatMul spelling's reason.
  std::vector<Row> spellings;
  for (size_t i = 0; i < kIntVariantCount && !xpupeak::cancelRequested(); i++)
    spellings.push_back(measure(kIntVariants[i]));
  if (spellings.size() == kIntVariantCount)
  {
    size_t win = 0;
    for (size_t i = 1; i < spellings.size(); i++)
      if (spellings[i].status == ResultStatus::Ok &&
          (spellings[win].status != ResultStatus::Ok ||
           spellings[i].value > spellings[win].value))
        win = i;
    Row &best = spellings[win];
    for (size_t i = 0; i < spellings.size(); i++)
    {
      const Row &other = spellings[i];
      if (i == win || best.status != ResultStatus::Ok ||
          (other.status != ResultStatus::Ok && !other.unproven))
        continue;
      best.o.description += kIntVariants[i].conv1x1 ? "  As 1x1 convolutions" : "  As MatMuls";
      if (other.unproven)
        best.o.description += " it was not proven int8.";
      else
        best.o.description += " it read " +
                              std::to_string((int)std::lround(100.0 * (1.0 - other.value / best.value))) +
                              "% less.";
    }
    // The format's accuracy row reads the spelling that won
    // (numeric_error.cpp); the first spelling's label is the format's.
    if (best.status == ResultStatus::Ok)
      noteRaceWinner(this, ep, kIntVariants[0].label, kIntVariants[win].label);
    write(best);
  }

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
