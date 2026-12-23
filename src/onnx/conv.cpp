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
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/ml/ml_conv.h>
#include <common/reading_id.h>

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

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

  // Deterministic fp values in [-0.5, 0.5), as in gemm.cpp's filler: small
  // magnitudes keep accumulation far from overflow and avoid NaN/denormal
  // slow paths.  Only the plain float types are handled; this test has no
  // quantized rows.
  void fillTensor(std::string &raw, int dtype, int64_t count, uint32_t seed)
  {
    raw.assign((size_t)onnxElemBytes(dtype, count), '\0');
    float *f = reinterpret_cast<float *>(&raw[0]);
    uint16_t *h = reinterpret_cast<uint16_t *>(&raw[0]);
    uint32_t s = seed;
    for (int64_t i = 0; i < count; i++)
    {
      s ^= s << 13;
      s ^= s >> 17;
      s ^= s << 5;
      float v = (float)(s >> 8) / 16777216.0f - 0.5f;
      switch (dtype)
      {
      case ONNX_DT_FLOAT:
        f[i] = v;
        break;
      case ONNX_DT_FLOAT16:
        h[i] = xpupeak::floatToHalf(v);
        break;
      case ONNX_DT_BFLOAT16:
        h[i] = xpupeak::floatToBf16(v);
        break;
      }
    }
  }

  struct ConvSetup
  {
    OrtSession *session = nullptr;
    OrtValue *inVal = nullptr;
    OrtValue *outVal = nullptr;
    std::vector<uint8_t> inBuf, outBuf;
    std::string error;
    bool offDevice = false; // refused for where it would run, not for what it is
  };

  void destroySetup(const OrtRuntime &rt, ConvSetup &c)
  {
    if (c.inVal)
      rt.api->ReleaseValue(c.inVal);
    if (c.outVal)
      rt.api->ReleaseValue(c.outVal);
    if (c.session)
      rt.api->ReleaseSession(c.session);
    c.inVal = nullptr;
    c.outVal = nullptr;
    c.session = nullptr;
    c.inBuf.clear();
    c.inBuf.shrink_to_fit();
    c.outBuf.clear();
    c.outBuf.shrink_to_fit();
  }

  ConvSetup makeSetup(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      int dtype, const Shape &v, int64_t spatial,
                      bool profile = false)
  {
    ConvSetup c;

    {
      std::string xRaw, wRaw;
      fillTensor(xRaw, dtype, kChannels * spatial * spatial, 0x9e3779b9u);
      fillTensor(wRaw, dtype, kChannels * kChannels * v.kernel * v.kernel,
                 0x243f6a88u);
      std::string model = onnxResidentConvModel(kChannels, spatial, v.kernel,
                                                v.stride, dtype, xRaw, wRaw);
      xRaw.clear();
      xRaw.shrink_to_fit();
      wRaw.clear();
      wRaw.shrink_to_fit();

      auto ses = onnxCreateSession(rt, ep, model, /*keepConstantsUnfolded=*/true,
                                   profile);
      model.clear();
      model.shrink_to_fit();
      if (!ses.session)
      {
        c.error = ses.error;
        c.offDevice = ses.offDevice;
        return c;
      }
      c.session = ses.session;
    }

    OrtMemoryInfo *mi = nullptr;
    OrtStatus *st = rt.api->CreateCpuMemoryInfo(OrtDeviceAllocator,
                                                OrtMemTypeDefault, &mi);

    {
      // The runtime scalar "S" = 1.0 in the row's own dtype.
      c.inBuf.assign((size_t)onnxElemBytes(dtype, 1), '\0');
      uint16_t h16 = dtype == ONNX_DT_FLOAT16 ? xpupeak::floatToHalf(1.0f)
                                              : xpupeak::floatToBf16(1.0f);
      if (dtype == ONNX_DT_FLOAT)
      {
        float one = 1.0f;
        std::memcpy(c.inBuf.data(), &one, 4);
      }
      else
      {
        std::memcpy(c.inBuf.data(), &h16, 2);
      }
    }
    c.outBuf.assign((size_t)onnxElemBytes(dtype, kChannels), 0);

    const int64_t outShape[1] = {kChannels};
    const auto ortDtype = (ONNXTensorElementDataType)dtype;
    if (!st)
      st = rt.api->CreateTensorWithDataAsOrtValue(
          mi, c.inBuf.data(), c.inBuf.size(), nullptr, 0, ortDtype, &c.inVal);
    if (!st)
      st = rt.api->CreateTensorWithDataAsOrtValue(
          mi, c.outBuf.data(), c.outBuf.size(), outShape, 1, ortDtype,
          &c.outVal);
    if (mi)
      rt.api->ReleaseMemoryInfo(mi);
    if (st)
    {
      c.error = onnxStatusText(rt, st);
      destroySetup(rt, c);
    }
    return c;
  }

  double timeRuns(const OrtRuntime &rt, ConvSetup &c, unsigned int n)
  {
    static const char *inNames[] = {"S"};
    static const char *outNames[] = {"R"};

    auto t0 = std::chrono::steady_clock::now();
    for (unsigned int i = 0; i < n; i++)
    {
      OrtStatus *st = rt.api->Run(c.session, nullptr,
                                  inNames, (const OrtValue *const *)&c.inVal, 1,
                                  outNames, 1, &c.outVal);
      if (st)
      {
        c.error = onnxStatusText(rt, st);
        return -1.0;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
  }

  // One shape's climb over feature-map sizes.
  struct ConvLane : Climb
  {
    double prevPrevCreateUs = 0.0;
    // Feature maps the provider's runtime sent to another compute unit
    // (onnx_session.h, offDevice): climbed past below the first measured
    // size, the end of the climb above it -- as in gemm.cpp.
    int offDeviceBelow = 0;
    int64_t firstSpatial = 0, offDeviceAbove = 0;
  };

} // namespace

int OnnxPeak::runConv(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg)
{
  // The longest one pass may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(ep.deviceType, cfg);

  auto test = currentDeviceScope->beginTest(convSpec("this provider", "", "data type"));

  for (const DType &dt : kDTypes)
  {
    if (xpupeak::cancelRequested())
      break;

    const std::string desc = dt.note;
    const Dims dims{{xpupeak::Dim::Dtype, dt.type}};
    const std::string row = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc});

    // Global probe fast-path: gemm's 64^3 matmul probe already tells us if
    // this dtype is emulated on this EP (QNN HTP fp32 33s).  Skip before
    // building any conv ladder.
    {
      const auto &probe = onnxProbeGemmCache(rt, ep);
      auto it = probe.find(dt.label);
      if (it != probe.end() && !it->second.ok)
      {
        test.skip(row, onnxFailureStatus(it->second.reason), it->second.reason,
                  desc, dims);
        continue;
      }
    }
    // A provider whose answer for this precision, written as a 1x1
    // convolution, is wrong has no convolution rate worth publishing
    // (wrongAnswer, numeric_error.cpp): the 1x1 shape's operator, and the
    // nearest there is to the 3x3's, whose own kernel goes unchecked.
    if (const std::string wrong = wrongAnswer(rt, ep, std::string(dt.label) + "_conv1x1");
        !wrong.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(), row.c_str(), wrong.c_str());
      test.skip(row, ResultStatus::Error, wrong, desc, dims);
      continue;
    }

    // Nor has an fp16 row on a CPU without fp16 arithmetic, whatever the
    // provider's profile says it ran (onnxWidenedReason).
    if (const std::string wider = onnxWidenedReason(ep, dt.dtype, ""); !wider.empty())
    {
      XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(), row.c_str(), wider.c_str());
      test.skip(row, ResultStatus::Unsupported, wider, desc, dims);
      continue;
    }

    // The two shapes climb side by side, one size at a time, and a size at
    // which both did work drops a clear loser (dropTrailingShape).
    xpupeak::FormRace race;
    ConvLane lanes[2];
    std::string rowWrong;   // a non-finite read-back, which withholds the row

    for (int64_t sp = kMinSpatial; sp <= kMaxSpatial && !race.done() && rowWrong.empty(); sp *= 2)
    {
      if (xpupeak::cancelRequested())
        break;
      double rate[2] = {0.0, 0.0};
      bool workBound[2] = {false, false};

      for (int f = 0; f < 2; f++)
      {
        const bool second = f == 1;
        if (!race.runs(second) || xpupeak::cancelRequested())
          continue;
        const Shape &v = kShapes[f];
        ConvLane &ln = lanes[f];
        const std::string tagText = ep.providerKey + "/" + row + " " + v.form;
        const char *tag = tagText.c_str();
        // A failed size is logged whatever the row ends up saying: above a
        // measured one, the row publishes the sizes below it (as in gemm.cpp).
        auto logFailure = [&](const char *what, const std::string &why) {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld %s: %s\n", tag, (long long)sp, (long long)sp, what,
                       why.empty() ? "no reason given" : why.c_str());
        };

        const Elements n = elementsOf(v, sp);
        const uint64_t elemBytes = (uint64_t)onnxElemBytes(dt.dtype, 1);
        const uint64_t constants = (n.map + n.filter) * elemBytes, activations = n.activations * elemBytes;
        const uint64_t bytes = onnxHeldBytes(ep, constants, activations);
        const uint64_t budget = maxRungBytes();
        const std::string onDevice = onnxDeviceMemoryShortfall(ep, constants, activations);
        if (bytes > budget || !onDevice.empty())
        {
          if (bytes > budget)
            XPUPEAK_VLOG("convolution[%s]: %lldx%lld needs %llu MB of a %llu MB budget, stopping\n", tag,
                         (long long)sp, (long long)sp, (unsigned long long)(bytes >> 20),
                         (unsigned long long)(budget >> 20));
          else
            XPUPEAK_VLOG("convolution[%s]: %lldx%lld: %s, stopping\n", tag, (long long)sp,
                         (long long)sp, onDevice.c_str());
          race.drop(second);
          continue;
        }
        if (ln.lastRate > 0.0 && convFlops(v, sp) / ln.lastRate > kLadderMaxPassUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld would take too long, stopping\n", tag, (long long)sp,
                       (long long)sp);
          race.drop(second);
          continue;
        }
        // On a GPU a pass is also held to what one run may keep the device
        // busy (gpuRunCapUs): a driver resets a GPU held too long.
        if (ln.lastRate > 0.0 && runCapUs > 0.0 && convFlops(v, sp) / ln.lastRate > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld would keep the GPU busy ~%.2f s a pass, past "
                       "--max-time-ml-gpu (%.2f s), stopping\n",
                       tag, (long long)sp, (long long)sp, convFlops(v, sp) / ln.lastRate / 1.0e6,
                       runCapUs / 1.0e6);
          race.drop(second);
          continue;
        }
        // The compile cap, checked before paying for the build
        // (xpupeak::MlBuild, mlPredictCreateUs); the first size is a first
        // build.
        xpupeak::MlBuild build({"convolution", row + " " + v.form,
                                std::to_string(sp) + "x" + std::to_string(sp),
                                graphSize(row + " " + v.form, v, sp)},
                               xpupeak::MlBuildPlan::doubling(ln.prevCreateUs, ln.prevPrevCreateUs,
                                                              /*confirming=*/ln.plateau.flat > 0,
                                                              kOnnxMaxCreateUs));
        if (build.refused())
        {
          // Before any size, the refusal is all this shape has to say.
          if (ln.rungs == 0)
            ln.fail(build.reason(), build.status());
          race.drop(second);
          continue;
        }

        // The first size that runs is profiled: one run tells us the width
        // the Conv kernel actually consumed.  A provider without an fp16
        // convolution runs the fp16 graph in fp32 behind an inserted cast --
        // the CPU EP does, and the two precision rows land on each other to
        // three figures -- and a shape it does that to is out of the race.
        const bool profileThis = (ln.rungs == 0);
        ConvSetup c;
        build.run([&] {
          c = makeSetup(rt, ep, dt.dtype, v, sp, profileThis);
          return c.session != nullptr;
        });
        const double createUs = build.us();
        if (!c.session)
        {
          ln.fail(c.error, ResultStatus::Unsupported);
          if (c.offDevice)
          {
            XPUPEAK_VLOG("convolution[%s]: %lldx%lld %s\n", tag, (long long)sp, (long long)sp, c.error.c_str());
            if (ln.rungs > 0)
            {
              ln.offDeviceAbove = sp;
              race.drop(second);
              continue;
            }
            ln.prevPrevCreateUs = ln.prevCreateUs;
            ln.prevCreateUs = createUs;
            if (++ln.offDeviceBelow < kOnnxOffDevicePatience)
              continue;
          }
          else
            logFailure("session failed", c.error);
          race.drop(second);
          continue;
        }

        const double per_iter_us = warmAndProbe([&](unsigned n) { return timeRuns(rt, c, n); }, warmupCount);
        if (profileThis)
        {
          std::string ranIn;
          (void)onnxCollectExecutedOps(rt, c.session, &ranIn, "Conv");
          if (const std::string wider = onnxWidenedReason(ep, dt.dtype, ranIn); !wider.empty())
          {
            XPUPEAK_VLOG("convolution[%s]: %s\n", tag, wider.c_str());
            ln.fail(wider, ResultStatus::Unsupported);
            destroySetup(rt, c);
            race.drop(second);
            continue;
          }
        }
        if (per_iter_us <= 0.0)
        {
          logFailure("run failed", c.error);
          ln.fail(c.error.empty() ? "run failed" : c.error, ResultStatus::Error);
          destroySetup(rt, c);
          race.drop(second);
          continue;
        }

        const unsigned int iters =
            pickIters(per_iter_us, kLadderSizeBudgetUs, forceIters ? specifiedIters : 0, xpupeak::kMlMaxIters);
        // The probe was one whole pass; when the budget affords only one, it
        // already is the measurement.
        double mean_us = (iters > 1) ? timeRuns(rt, c, iters) : per_iter_us;
        // A size timed across a device loss is no reading, whatever its runs
        // returned (gemm.cpp says why).
        if (mean_us > 0.0 && ep.deviceType != DeviceType::Cpu && onnxDeviceLost())
        {
          mean_us = -1.0;
          c.error = "the device was lost while this size was timed";
        }
        if (mean_us <= 0.0)
        {
          logFailure("timed runs failed", c.error);
          ln.fail(c.error.empty() ? "run failed" : c.error, ResultStatus::Error);
        }
        // What the timed runs computed (onnxNonFiniteReason), read once they
        // are over.  A wrong answer from either shape withholds the whole
        // row, as in gemm.cpp.
        const std::string wrong =
            (mean_us > 0.0) ? onnxNonFiniteReason(c.outBuf.data(), kChannels, dt.dtype, whereRead(v, sp))
                            : std::string();
        destroySetup(rt, c);
        if (mean_us <= 0.0)
        {
          race.drop(second);
          continue;
        }
        if (!wrong.empty())
        {
          XPUPEAK_VLOG("convolution[%s]: %s\n", tag, wrong.c_str());
          rowWrong = wrong;
          break;
        }

        if (ln.firstSpatial == 0)
          ln.firstSpatial = sp;
        workBound[f] = ln.doesWork(mean_us);
        const double flops = convFlops(v, sp);
        const double r = flops * 1.0e6 / mean_us;
        ln.lastRate = flops / mean_us;
        rate[f] = r;
        XPUPEAK_VLOG("convolution[%s]: %lldx%lld -> %.3f (%.1f us)\n", tag, (long long)sp, (long long)sp, r,
                     mean_us);

        // Climb to the plateau (kOnnxPlateauGain, one grace size).
        if (r > ln.best * kOnnxPlateauGain)
        {
          ln.plateau.gained();
          ln.best = r;
          ln.bestSpatial = sp;
        }
        else
        {
          if (r > ln.best)
          {
            ln.best = r;
            ln.bestSpatial = sp;
          }
          if (ladderDropEnds(r, ln.best, 4.0 * mean_us))
          {
            XPUPEAK_VLOG("convolution[%s]: %lldx%lld fell to %.0f%% of the best, and the next size would take "
                         "~%.0f s a pass, stopping\n",
                         tag, (long long)sp, (long long)sp, 100.0 * r / ln.best, 4.0 * mean_us / 1.0e6);
            race.drop(second);
            continue;
          }
          if (ln.plateau.ends(mean_us, createUs, kLadderStrikes))
          {
            XPUPEAK_VLOG("convolution[%s]: plateau past %lldx%lld\n", tag, (long long)ln.bestSpatial,
                         (long long)ln.bestSpatial);
            race.drop(second);
            continue;
          }
        }

        // Measured, not predicted.  The gates above extrapolate the next
        // size's cost from this one's rate, which is blind to a provider
        // that falls off a cliff between sizes; this one asks only whether
        // the pass just timed took longer than a pass is allowed to, and the
        // next feature map is four times the work.
        if (per_iter_us > kLadderMaxPassUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld measured %.1f s per pass, stopping\n", tag, (long long)sp,
                       (long long)sp, per_iter_us / 1.0e6);
          race.drop(second);
          continue;
        }
        if (runCapUs > 0.0 && per_iter_us > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld measured %.2f s a pass, past --max-time-ml-gpu (%.2f s), "
                       "stopping\n",
                       tag, (long long)sp, (long long)sp, per_iter_us / 1.0e6, runCapUs / 1.0e6);
          race.drop(second);
          continue;
        }
        // A size that compiled past the cap anyway is kept, and ends the
        // climb; the first seeds the next size's plan, which the guard then
        // refuses.
        if (sp != kMinSpatial && build.overran())
        {
          XPUPEAK_VLOG("convolution[%s]: %lldx%lld compiled past the cap, stopping\n", tag, (long long)sp,
                       (long long)sp);
          race.drop(second);
          continue;
        }
        ln.prevPrevCreateUs = ln.prevCreateUs;
        ln.prevCreateUs = createUs;
      }

      dropTrailingShape(race, rate, workBound, ep.providerKey + "/" + row,
                        std::to_string(sp) + "x" + std::to_string(sp));
    }

    const int w = lanes[1].best > lanes[0].best ? 1 : 0;
    const ConvLane &win = lanes[w];
    XPUPEAK_VLOG("convolution[%s/%s]: %s best %.3f at %lld, %s best %.3f at %lld\n", ep.providerKey.c_str(),
                 row.c_str(), kShapes[0].form, lanes[0].best, (long long)lanes[0].bestSpatial, kShapes[1].form,
                 lanes[1].best, (long long)lanes[1].bestSpatial);
    if (rowWrong.empty() && win.best > 0.0)
    {
      logger::EmitOptions o;
      o.dims = dims;
      o.dims.set({xpupeak::Dim::Form, kShapes[w].form});
      o.description = desc;
      if (dt.dtype == ONNX_DT_FLOAT16)
      {
        // The type the winning shape adds its products up in (proof.cpp).
        const xpupeak::TotalProof &sum = convRunningTotal(rt, ep, kShapes[w].kernel, kShapes[w].stride);
        o.dims.set({xpupeak::Dim::Acc, xpupeak::totalAcc(sum, dt.type)});
        o.description = xpupeak::totalClause(sum, dt.label) + ".";
      }
      o.description += fastestAs(kShapes[w], win.bestSpatial);
      if (win.offDeviceBelow > 0 && win.offDeviceAbove > 0)
        o.description += "; maps below " + std::to_string(win.firstSpatial) + " and from " +
                         std::to_string(win.offDeviceAbove) + " square ran on another unit";
      else if (win.offDeviceBelow > 0)
        o.description += "; maps below " + std::to_string(win.firstSpatial) + " square ran on another unit";
      else if (win.offDeviceAbove > 0)
        o.description += "; from " + std::to_string(win.offDeviceAbove) + " square it ran on another unit";
      o.description += ".";
      xpupeak::markFp32Reduced(o.dims, o.description, desc, answerCheck(rt, ep, std::string(dt.label) + "_conv1x1"),
                               "this provider's");
      test.emit(xpupeak::readingId(o.dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Precision, xpupeak::Dim::Acc}), (float)win.best, o);
    }
    else
    {
      // The reason a row gives is a non-finite read-back's, else its shapes'.
      LadderFailure l = ladderFailure(lanes);
      if (!rowWrong.empty())
        l = {rowWrong, ResultStatus::Error};
      test.skip(row, onnxFailureStatus(l.firstErr, l.errStatus),
                l.firstErr.empty() ? "convolution unsupported" : l.firstErr, desc, dims);
    }
  }

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
