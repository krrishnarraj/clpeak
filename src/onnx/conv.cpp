#ifdef ENABLE_ONNX

// convolution: 2-D convolution peak through an ONNX Runtime execution provider.
//
// Worth measuring separately from the matmul rows because neural accelerators
// were built for convolution first, and many still reach a higher fraction of
// their arithmetic peak on it than on a plain matrix multiply -- their fixed
// dataflow was designed around sliding a small kernel over a feature map.
// The gap between this and gemm is itself a comparable architectural
// number: a device that convolves far faster than it multiplies is telling
// you what its hardware was shaped for.
//
// One row per data type (fp32, fp16; see kDTypes for why bf16 is not here).
// Each races the two dense shapes real networks are made of, a 3x3 at
// stride 2 and a 1x1 (pointwise) one -- arithmetically a matmul over pixels --
// at every feature-map size, and reports the faster at its best, naming it in
// `form`: the three ML backends' recipe (include/common/ml/ml_conv.h).  Neither
// shape wins everywhere: through Core ML the Neural Engine reads 4.66 TFLOPS as
// a 1x1 against 4.24 as the 3x3, and the CPU 1.32 against 2.00.

#include "onnx_peak.h"
#include "gemm_setup.h"
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/ml/ml_conv.h>
#include <common/reading_id.h>

#include <string>
#include <vector>

using namespace onnxgemm;
using namespace xpupeak::ml_conv;

namespace
{

  // Everything a rung holds at once (onnxHeldBytes), capped at a quarter of
  // physical memory and at 4 GB: three copies of a 1024-square fp32 map,
  // the largest a provider with memory of its own is given.
  static uint64_t maxRungBytes() { return xpupeak::memoryBudget(4ull << 30); }

  // A row's description is its DType::note -- for fp16 with the type the
  // shape that won adds its products up in -- and then a sentence on which
  // shape won and where it peaked.  Each carries its reading's dims beside
  // its label.  xpupeak::DType is qualified, never used: this file's own
  // DType is the table row.
  struct DType
  {
    int dtype;
    const char *label;
    xpupeak::DType type;
    const char *note;
  };

  // bf16 is deliberately absent, unlike the gemm rows: Conv is still at
  // opset 11 and constrains its operands to fp16, fp32 and fp64, so a bf16
  // convolution fails the schema check identically on every provider, long
  // before any provider sees it -- "Type 'tensor(bfloat16)' of input
  // parameter (X) of operator (Conv) is invalid".  A row declined by the
  // standard itself could only ever be a refusal, and that is the same
  // reason the symmetric int4 GEMM row does not exist.  MatMul gained
  // bfloat16 among its types at opset 14, which is why gemm keeps its row.
  const DType kDTypes[] = {
      {ONNX_DT_FLOAT, "fp32", xpupeak::DType::Fp32, "Full 32-bit precision."},
      {ONNX_DT_FLOAT16, "fp16", xpupeak::DType::Fp16, "fp16 operands."},
  };

  // One shape's climb over feature-map sizes.
  struct ConvLane : Climb
  {
    const Shape *shape = nullptr;
    std::string tag;   // of its log lines
    double prevPrevCreateUs = 0.0;
    // Feature maps the provider's runtime sent to another compute unit
    // (onnx_session.h, offDevice): climbed past below the first measured
    // size, the end of the climb above it -- as in gemm.cpp.
    int offDeviceBelow = 0;
    int64_t firstSpatial = 0, offDeviceAbove = 0;
  };

  // One data type's row on one provider.  Its two shapes climb side by side,
  // one size at a time, and a size at which both did work drops a clear loser
  // (dropTrailingShape).
  struct ConvRow
  {
    OnnxPeak &peak;
    const OrtRuntime &rt;
    const onnx_ep_info_t &ep;
    const DType &dt;
    const double runCapUs;   // the longest one pass may hold a GPU (gpuRunCapUs), 0 elsewhere
    const Dims dims{{xpupeak::Dim::Dtype, dt.type}};
    const std::string id = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});

    xpupeak::FormRace race;
    ConvLane lanes[2];
    std::string wrong;       // a non-finite read-back, which withholds the row

    void run(logger::TestScope &test);

    // A size's session and what building it cost.
    struct Built
    {
      GemmSetup c;            // no session where it could not be built: c.error says why
      double us = 0.0;
      bool refused = false;   // predicted past the cap, never built (MlBuild)
      bool overran = false;   // built, past the cap
      bool profiled = false;
    };
    // A size as it was timed: one pass and the mean pass, <= 0 where one failed.
    struct Timed
    {
      double probeUs = -1.0, us = -1.0;
    };

    // The steps, in the order the row takes them; the ones that return a bool
    // say whether the shape stays in the race.
    bool mayRun(logger::TestScope &test);
    void climb();
    bool climbSize(ConvLane &ln, int64_t sp, double &rate, bool &didWork);
    bool fitsMemory(const ConvLane &ln, int64_t sp) const;
    bool quickEnough(const ConvLane &ln, int64_t sp) const;
    Built buildRung(ConvLane &ln, int64_t sp);
    bool climbsPast(ConvLane &ln, int64_t sp, const Built &b);
    Timed timeRung(ConvLane &ln, int64_t sp, Built &b);
    bool goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs);
    bool measuredPastCap(const ConvLane &ln, int64_t sp, double probeUs) const;
    void fileRow(logger::TestScope &test);

    void skip(logger::TestScope &test, ResultStatus status, const std::string &why) const
    {
      test.skip(id, status, why, dt.note, dims);
    }
    // A failed size is logged whatever the row ends up saying: above a
    // measured one, the row publishes the sizes below it (as in gemm.cpp).
    void logFailure(const ConvLane &ln, int64_t sp, const char *what, const std::string &why) const
    {
      XPUPEAK_VLOG("%s: %s %s: %s\n", ln.tag.c_str(), mapSize(sp).c_str(), what,
                   why.empty() ? "no reason given" : why.c_str());
    }
  };

  void ConvRow::run(logger::TestScope &test)
  {
    if (!mayRun(test))
      return;
    for (int f = 0; f < 2; f++)
    {
      lanes[f].shape = &kShapes[f];
      lanes[f].tag = "convolution[" + ep.providerKey + "/" + id + " " + kShapes[f].form + "]";
    }
    climb();
    fileRow(test);
  }

  // Whether a ladder is worth building; the row is skipped where not.
  bool ConvRow::mayRun(logger::TestScope &test)
  {
    // Global probe fast-path: gemm's 64^3 matmul probe already tells us if
    // this dtype is emulated on this EP (QNN HTP fp32 33s).  Skip before
    // building any conv ladder.
    const auto &probe = onnxProbeGemmCache(rt, ep);
    auto it = probe.find(dt.label);
    if (it != probe.end() && !it->second.ok)
    {
      skip(test, onnxFailureStatus(it->second.reason), it->second.reason);
      return false;
    }
    // A provider whose answer for this precision, written as a 1x1
    // convolution, is wrong has no convolution rate worth publishing
    // (wrongAnswer, numeric_error.cpp): the 1x1 shape's operator, and the
    // nearest there is to the 3x3's, whose own kernel goes unchecked.
    if (const std::string why = peak.wrongAnswer(rt, ep, std::string(dt.label) + "_conv1x1"); !why.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(), id.c_str(), why.c_str());
      skip(test, ResultStatus::Error, why);
      return false;
    }
    // Nor has an fp16 row on a CPU without fp16 arithmetic, whatever the
    // provider's profile says it ran (onnxWidenedReason).
    if (const std::string wider = onnxWidenedReason(ep, dt.dtype, ""); !wider.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(), id.c_str(), wider.c_str());
      skip(test, ResultStatus::Unsupported, wider);
      return false;
    }
    return true;
  }

  void ConvRow::climb()
  {
    for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done() && wrong.empty(); sp *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      double rate[2] = {0.0, 0.0};
      bool didWork[2] = {false, false};
      for (int f = 0; f < 2 && wrong.empty(); f++)
      {
        const bool second = f == 1;
        if (!race.runs(second) || xpupeak::cancelRequested())
          continue;
        if (!climbSize(lanes[f], sp, rate[f], didWork[f]))
          race.drop(second);
      }
      dropTrailingShape(race, rate, didWork, ep.providerKey + "/" + id, mapSize(sp));
    }
  }

  // One size of one shape: its `rate`, and whether it was work rather than the
  // cost of asking (Climb::doesWork).
  bool ConvRow::climbSize(ConvLane &ln, int64_t sp, double &rate, bool &didWork)
  {
    if (!fitsMemory(ln, sp) || !quickEnough(ln, sp))
      return false;
    Built b = buildRung(ln, sp);
    if (!b.c.session)
      return climbsPast(ln, sp, b);
    const Timed t = timeRung(ln, sp, b);
    if (t.us <= 0.0)
      return false;

    if (ln.firstSpatial == 0)
      ln.firstSpatial = sp;
    didWork = ln.doesWork(t.us);
    const double flops = convFlops(*ln.shape, sp);
    rate = flops * 1.0e6 / t.us;
    ln.lastRate = flops / t.us;
    XPUPEAK_VLOG("%s: %s -> %.3f (%.1f us)\n", ln.tag.c_str(), mapSize(sp).c_str(), rate, t.us);

    if (!goesOn(ln, sp, rate, t.us, b.us) || measuredPastCap(ln, sp, t.probeUs))
      return false;
    // A size that compiled past the cap anyway is kept, and ends the
    // climb; the first seeds the next size's plan, which the guard then
    // refuses.
    if (sp != kMinSpatial && b.overran)
    {
      XPUPEAK_VLOG("%s: %s compiled past the cap, stopping\n", ln.tag.c_str(), mapSize(sp).c_str());
      return false;
    }
    ln.prevPrevCreateUs = ln.prevCreateUs;
    ln.prevCreateUs = b.us;
    return true;
  }

  bool ConvRow::fitsMemory(const ConvLane &ln, int64_t sp) const
  {
    const Elements n = elementsOf(*ln.shape, sp);
    const uint64_t elemBytes = (uint64_t)onnxElemBytes(dt.dtype, 1);
    const uint64_t constants = (n.map + n.filter) * elemBytes, activations = n.activations * elemBytes;
    const uint64_t bytes = onnxHeldBytes(ep, constants, activations);
    const uint64_t budget = maxRungBytes();
    const std::string onDevice = onnxDeviceMemoryShortfall(ep, constants, activations);
    if (bytes > budget)
      XPUPEAK_VLOG("%s: %s needs %llu MB of a %llu MB budget, stopping\n", ln.tag.c_str(), mapSize(sp).c_str(),
                   (unsigned long long)(bytes >> 20), (unsigned long long)(budget >> 20));
    else if (!onDevice.empty())
      XPUPEAK_VLOG("%s: %s: %s, stopping\n", ln.tag.c_str(), mapSize(sp).c_str(), onDevice.c_str());
    else
      return true;
    return false;
  }

  // Whether one pass would finish in reasonable time at the rate the size
  // before managed.
  bool ConvRow::quickEnough(const ConvLane &ln, int64_t sp) const
  {
    const double us = ln.lastRate > 0.0 ? convFlops(*ln.shape, sp) / ln.lastRate : 0.0;
    if (us > kLadderMaxPassUs)
    {
      XPUPEAK_VLOG("%s: %s would take too long, stopping\n", ln.tag.c_str(), mapSize(sp).c_str());
      return false;
    }
    // On a GPU a pass is also held to what one run may keep the device
    // busy (gpuRunCapUs): a driver resets a GPU held too long.
    if (runCapUs > 0.0 && us > runCapUs)
    {
      XPUPEAK_VLOG("%s: %s would keep the GPU busy ~%.2f s a pass, past --max-time-ml-gpu (%.2f s), stopping\n",
                   ln.tag.c_str(), mapSize(sp).c_str(), us / 1.0e6, runCapUs / 1.0e6);
      return false;
    }
    return true;
  }

  // The compile cap is checked before paying for the build (xpupeak::MlBuild,
  // mlPredictCreateUs); the first size is a first build.
  ConvRow::Built ConvRow::buildRung(ConvLane &ln, int64_t sp)
  {
    Built b;
    const Shape &v = *ln.shape;
    const std::string arith = id + " " + v.form;
    xpupeak::MlBuild build({"convolution", arith, mapSize(sp), graphSize(arith, v, sp)},
                           xpupeak::MlBuildPlan::doubling(ln.prevCreateUs, ln.prevPrevCreateUs,
                                                          /*confirming=*/ln.plateau.flat > 0,
                                                          kOnnxMaxCreateUs));
    b.refused = build.refused();
    if (b.refused)
    {
      // Before any size, the refusal is all this shape has to say.
      if (ln.rungs == 0)
        ln.fail(build.reason(), build.status());
      return b;
    }
    // The first size that runs is profiled (timeRung).
    b.profiled = (ln.rungs == 0);
    build.run([&] {
      b.c = makeConvSetup(rt, ep, dt.dtype, kChannels, sp, v.kernel, v.stride, b.profiled);
      return b.c.session != nullptr;
    });
    b.us = build.us();
    b.overran = build.overran();
    return b;
  }

  // Whether the climb goes on to the next size past one that gave no session:
  // only below the first measured one, past maps the runtime placed on another
  // unit.
  bool ConvRow::climbsPast(ConvLane &ln, int64_t sp, const Built &b)
  {
    if (b.refused)
      return false;
    ln.fail(b.c.error, ResultStatus::Unsupported);
    if (!b.c.offDevice)
    {
      logFailure(ln, sp, "session failed", b.c.error);
      return false;
    }
    XPUPEAK_VLOG("%s: %s %s\n", ln.tag.c_str(), mapSize(sp).c_str(), b.c.error.c_str());
    if (ln.rungs > 0)
    {
      ln.offDeviceAbove = sp;
      return false;
    }
    ln.prevPrevCreateUs = ln.prevCreateUs;
    ln.prevCreateUs = b.us;
    return ++ln.offDeviceBelow < kOnnxOffDevicePatience;
  }

  // Time a built size, and let it go.  No reading where its runs failed, ran
  // in a wider type or computed something that is not finite.
  ConvRow::Timed ConvRow::timeRung(ConvLane &ln, int64_t sp, Built &b)
  {
    GemmSetup &c = b.c;
    Timed t;
    t.probeUs = probeRuns(rt, c, peak.warmupCount);
    // One profiled run tells us the width the Conv kernel actually consumed.
    // A provider without an fp16 convolution runs the fp16 graph in fp32
    // behind an inserted cast -- the CPU EP does, and the two precision rows
    // land on each other to three figures -- and a shape it does that to is
    // out of the race.
    if (b.profiled)
    {
      std::string ranIn;
      (void)onnxCollectExecutedOps(rt, c.session, &ranIn, "Conv");
      if (const std::string wider = onnxWidenedReason(ep, dt.dtype, ranIn); !wider.empty())
      {
        XPUPEAK_VLOG("%s: %s\n", ln.tag.c_str(), wider.c_str());
        ln.fail(wider, ResultStatus::Unsupported);
        destroySetup(rt, c);
        return t;
      }
    }

    if (t.probeUs > 0.0)
      t.us = batchRuns(rt, ep, c, t.probeUs, peak.forceIters ? peak.specifiedIters : 0);
    if (t.us <= 0.0)
    {
      logFailure(ln, sp, t.probeUs > 0.0 ? "timed runs failed" : "run failed", c.error);
      ln.fail(c.error.empty() ? "run failed" : c.error, ResultStatus::Error);
    }
    else
      // What the timed runs computed (onnxNonFiniteReason), read once they
      // are over.  A wrong answer from either shape withholds the whole
      // row, as in gemm.cpp.
      wrong = onnxNonFiniteReason(c.outBuf.data(), kChannels, dt.dtype, whereRead(*ln.shape, sp));
    destroySetup(rt, c);
    if (!wrong.empty())
    {
      XPUPEAK_VLOG("%s: %s\n", ln.tag.c_str(), wrong.c_str());
      t.us = -1.0;
    }
    return t;
  }

  // Climb to the plateau (kOnnxPlateauGain, one grace size); the next map is
  // four times the work.
  bool ConvRow::goesOn(ConvLane &ln, int64_t sp, double rate, double us, double buildUs)
  {
    const double nextUs = 4.0 * us;
    const LadderStep step = ln.take(sp, rate, kOnnxPlateauGain, us, nextUs, buildUs);
    if (step == LadderStep::Fell)
      XPUPEAK_VLOG("%s: %s fell to %.0f%% of the best, and the next size would take ~%.0f s a pass, stopping\n",
                   ln.tag.c_str(), mapSize(sp).c_str(), 100.0 * rate / ln.best, nextUs / 1.0e6);
    else if (step == LadderStep::Flat)
      XPUPEAK_VLOG("%s: plateau past %s\n", ln.tag.c_str(), mapSize(ln.bestSize).c_str());
    return step == LadderStep::GoesOn;
  }

  // Measured, not predicted.  quickEnough() extrapolates the next size's cost
  // from this one's rate, which is blind to a provider that falls off a cliff
  // between sizes; this one asks only whether the pass just timed took longer
  // than a pass is allowed to, and the next feature map is four times the
  // work.
  bool ConvRow::measuredPastCap(const ConvLane &ln, int64_t sp, double probeUs) const
  {
    if (probeUs > kLadderMaxPassUs)
    {
      XPUPEAK_VLOG("%s: %s measured %.1f s per pass, stopping\n", ln.tag.c_str(), mapSize(sp).c_str(),
                   probeUs / 1.0e6);
      return true;
    }
    if (runCapUs > 0.0 && probeUs > runCapUs)
    {
      XPUPEAK_VLOG("%s: %s measured %.2f s a pass, past --max-time-ml-gpu (%.2f s), stopping\n", ln.tag.c_str(),
                   mapSize(sp).c_str(), probeUs / 1.0e6, runCapUs / 1.0e6);
      return true;
    }
    return false;
  }

  // The faster shape's best, or why neither has one.
  void ConvRow::fileRow(logger::TestScope &test)
  {
    const int w = lanes[1].best > lanes[0].best ? 1 : 0;
    const ConvLane &win = lanes[w];
    XPUPEAK_VLOG("convolution[%s/%s]: %s best %.3f at %lld, %s best %.3f at %lld\n", ep.providerKey.c_str(),
                 id.c_str(), kShapes[0].form, lanes[0].best, (long long)lanes[0].bestSize, kShapes[1].form,
                 lanes[1].best, (long long)lanes[1].bestSize);
    if (!wrong.empty() || win.best <= 0.0)
    {
      // The reason a row gives is a non-finite read-back's, else its shapes'.
      LadderFailure l = ladderFailure(lanes);
      if (!wrong.empty())
        l = {wrong, ResultStatus::Error};
      skip(test, onnxFailureStatus(l.firstErr, l.errStatus),
           l.firstErr.empty() ? "convolution unsupported" : l.firstErr);
      return;
    }

    logger::EmitOptions o;
    o.dims = dims;
    o.dims.set({xpupeak::Dim::Form, win.shape->form});
    o.description = dt.note;
    if (dt.dtype == ONNX_DT_FLOAT16)
    {
      // The type the winning shape adds its products up in (proof.cpp).
      const xpupeak::TotalProof &sum = peak.convRunningTotal(rt, ep, win.shape->kernel, win.shape->stride);
      o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(sum, dt.type)});
      o.description = xpupeak::totalClause(sum, dt.label) + ".";
    }
    o.description += fastestAs(*win.shape, win.bestSize);
    if (win.offDeviceBelow > 0 && win.offDeviceAbove > 0)
      o.description += "; maps below " + std::to_string(win.firstSpatial) + " and from " +
                       std::to_string(win.offDeviceAbove) + " square ran on another unit";
    else if (win.offDeviceBelow > 0)
      o.description += "; maps below " + std::to_string(win.firstSpatial) + " square ran on another unit";
    else if (win.offDeviceAbove > 0)
      o.description += "; from " + std::to_string(win.offDeviceAbove) + " square it ran on another unit";
    o.description += ".";
    xpupeak::markFp32Reduced(o.dims, o.description, dt.note,
                             peak.answerCheck(rt, ep, std::string(dt.label) + "_conv1x1"), "this provider's");
    test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}),
              (float)win.best, o);
  }

} // namespace

int OnnxPeak::runConv(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg)
{
  auto test = currentDeviceScope->beginTest(convSpec("this provider", "", "data type"));
  for (const DType &dt : kDTypes)
  {
    if (xpupeak::cancelRequested())
      break;
    ConvRow{*this, rt, ep, dt, gpuRunCapUs(ep.deviceType, cfg)}.run(test);
  }
  test.end();
  return 0;
}

#endif // ENABLE_ONNX
