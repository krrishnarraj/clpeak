#ifdef ENABLE_ONNX

// onnx-conv: 2-D convolution peak through an ONNX Runtime execution provider.
//
// Worth measuring separately from the matmul rows because neural accelerators
// were built for convolution first, and many still reach a higher fraction of
// their arithmetic peak on it than on a plain matrix multiply -- their fixed
// dataflow was designed around sliding a small kernel over a feature map.
// The gap between this and onnx-gemm is itself a comparable architectural
// number: a device that convolves far faster than it multiplies is telling
// you what its hardware was shaped for.
//
// Three shapes cover the forms real networks are made of: a 3x3 convolution
// at stride 2 (kShapes says why not 1), a 1x1 (pointwise) one --
// arithmetically a matmul over pixels, so it should track the GEMM rows --
// and a depthwise 3x3, each channel convolved on its own, a fraction of the
// multiply-accumulates per value loaded, which is where hardware built
// around dense arrays tends to fall over.  Each runs in the full- and
// half-precision floating formats (fp32, fp16; see kDTypes for why bf16 is
// not here), so this test's dtype axis double-checks any one-precision claim
// the way the gemm rows do.

#include <onnx/onnx_peak.h>
#include "onnx_model.h"
#include "onnx_probe.h"
#include "onnx_session.h"

#include <common/reading_id.h>

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace
{

  // Channel count is fixed and the feature map grows, so every variant keeps
  // the same weights and only the work per weight changes.  256 channels is
  // wide enough to fill an accelerator's array and narrow enough that the 3x3
  // weights stay a couple of megabytes.
  constexpr int64_t kChannels = 256;
  constexpr int64_t kMinSpatial = 32;

  // No fixed upper size: the sweep stops when the rate stops improving, when
  // one pass would take too long, or when the feature map stops fitting -- the
  // same self-scaling bounds the matmul ladder uses, so a faster device climbs
  // further without the number changing meaning.
  constexpr int64_t kMaxSpatial = 4096;
  // Everything a rung holds at once (onnxHeldBytes), capped at a quarter of
  // physical memory and at 4 GB: three copies of a 1024-square fp32 map,
  // the largest a provider with memory of its own is given.
  static uint64_t maxRungBytes() { return xpupeak::memoryBudget(4ull << 30); }

  constexpr double kMaxIterUs = 2.0e6;
  constexpr unsigned int kSizeBudgetUs = 2000000;

  // A row's description is "<Shape::note>, <DType::note>." and then a
  // sentence on where it peaked.
  // Each carries its reading's dims beside its label: the data type, and the
  // layer's shape.  xpupeak::DType is qualified, never used: this file's own
  // DType is the table row.
  struct DType
  {
    int dtype;
    const char *label;
    xpupeak::DType type;
    const char *note;
  };

  struct Shape
  {
    int64_t kernel;
    int64_t stride;
    bool depthwise;
    xpupeak::dim::Layer layer;   // the reading's `layer`, which names it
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
      {ONNX_DT_FLOAT, "fp32", xpupeak::DType::Fp32, "full 32-bit precision"},
      {ONNX_DT_FLOAT16, "fp16", xpupeak::DType::Fp16, "16-bit weights and arithmetic"},
  };

  // The dense 3x3 runs at stride 2 because a FLOPS row has to count
  // arithmetic the device did.  At stride 1 a runtime may run a 3x3 as
  // Winograd, which does a fraction of the multiplies a direct count assumes
  // -- a quarter in the 4x4-tile form LiteRT's GPU accelerator runs -- and
  // neither Core ML nor ONNX Runtime says which algorithm ran.  On an M1 Pro,
  // whose GPU peaks at 5.3 TFLOPS, LiteRT's GPU read 12.6 TFLOPS that way and
  // Core ML's 6.0.  The Winograd and FFT kernels runtimes ship need a stride
  // of 1, so at stride 2 the direct count is what ran: LiteRT's GPU names a
  // direct `convolution3x3` kernel there, at 4.1 TFLOPS.  It costs the units
  // built around stride 1 -- the Neural Engine reads 4.2 here and 9.4 at
  // stride 1 -- but that figure no runtime can show to be direct arithmetic
  // either.  Core ML and LiteRT take these shapes, so the ladders divide row
  // for row.
  const Shape kShapes[] = {
      {3, 2, false, xpupeak::dim::Layer::Conv3x3s2, "Stride-2 3x3"},
      {1, 1, false, xpupeak::dim::Layer::Conv1x1, "1x1 (a matmul per pixel)"},
      {3, 1, true, xpupeak::dim::Layer::Depthwise3x3,
       "Depthwise 3x3 (each channel on its own)"},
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

  double convFlops(const Shape &v, int64_t spatial)
  {
    const double inPerGroup = v.depthwise ? 1.0 : (double)kChannels;
    const double out = (double)(spatial / v.stride);   // the output's side
    return 2.0 * (double)kChannels * out * out *
           inPerGroup * (double)v.kernel * (double)v.kernel;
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
    const int64_t group = v.depthwise ? kChannels : 1;
    const int64_t inPerGroup = kChannels / group;

    {
      std::string xRaw, wRaw;
      fillTensor(xRaw, dtype, kChannels * spatial * spatial, 0x9e3779b9u);
      fillTensor(wRaw, dtype, kChannels * inPerGroup * v.kernel * v.kernel,
                 0x243f6a88u);
      std::string model = onnxResidentConvModel(kChannels, spatial, v.kernel,
                                                v.stride, group, dtype, xRaw,
                                                wRaw);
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

} // namespace

int OnnxPeak::runConv(const OrtRuntime &rt, const onnx_ep_info_t &ep,
                      benchmark_config_t &cfg)
{
  // The longest one pass may be predicted to take: on a GPU, --max-time-ml-gpu
  // (gpuRunCapUs); elsewhere 0, unbounded.
  const double runCapUs = gpuRunCapUs(ep.deviceType, cfg);

  logger::TestSpec spec{"flops",
      "2-D convolution rate on this provider at 256 channels -- a stride-2 "
      "3x3, a 1x1 and a depthwise 3x3 -- each swept over feature-map size "
      "and reported at its best.  Set against the matmul rows, it shows how "
      "well this provider handles convolution.",
      TestShape::Heterogeneous, "convolution shape and data type"};
  // Revision 2 (3.0.1): the dense 3x3 runs at stride 2 (kShapes says why),
  // where 3.0.0 ran it at stride 1 and counted multiplies Winograd skips.
  // Revision 2 (4.0.0): on a CPU provider the thread that calls the runtime
  // takes the core its pool leaves it (onnx_threads.h).  On a Threadripper
  // PRO 3955WX the dense 3x3 and 1x1 rows read 1.2-1.4x what they did with
  // that thread sharing a core with a pool thread.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  for (const DType &dt : kDTypes)
  {
    for (const Shape &v : kShapes)
    {
      if (xpupeak::cancelRequested())
        break;

      const std::string desc = std::string(v.note) + ", " + dt.note + ".";
      const Dims dims{{xpupeak::Dim::Dtype, dt.type}, {xpupeak::Dim::Layer, v.layer}};
      const std::string row = xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc, xpupeak::Dim::Layer});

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
      // (wrongAnswer, numeric_error.cpp): the conv1x1 row's operator, and
      // the nearest there is to the other shapes'.
      if (const std::string wrong = wrongAnswer(rt, ep, std::string(dt.label) + "_conv1x1");
          !wrong.empty())
      {
        XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(), row.c_str(), wrong.c_str());
        test.skip(row, ResultStatus::Error, wrong, desc, dims);
        continue;
      }

      double best = 0.0;
      int64_t bestSpatial = 0;
      std::string ranWider; // set when the provider widened the arithmetic
      double lastRate = 0.0;
      double prevCreateUs = 0.0, prevPrevCreateUs = 0.0;
      int strikes = 0;
      int rungs = 0;
      std::string firstErr;
      ResultStatus errStatus = ResultStatus::Unsupported;
      // Feature maps the provider's runtime sent to another compute unit
      // (onnx_session.h, offDevice): climbed past below the first measured
      // rung, the end of the ladder above it -- as in gemm.cpp.
      int offDeviceBelow = 0;
      int64_t firstSpatial = 0, offDeviceAbove = 0;
      // A failed size is logged whatever the row ends up saying: above a
      // measured one, the row publishes the sizes below it (as in gemm.cpp).
      auto logFailure = [&](int64_t sp, const char *what, const std::string &why) {
        XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld %s: %s\n",
                     ep.providerKey.c_str(), row.c_str(), (long long)sp,
                     (long long)sp, what,
                     why.empty() ? "no reason given" : why.c_str());
      };

      for (int64_t sp = kMinSpatial; sp <= kMaxSpatial; sp *= 2)
      {
        if (xpupeak::cancelRequested())
          break;
        // The feature map and the filter are constants (onnxHeldBytes); the
        // scaled copy of the map and the result, a quarter of it at stride
        // 2, are activations.
        const uint64_t elemBytes = (uint64_t)onnxElemBytes(dt.dtype, 1);
        const uint64_t map =
            (uint64_t)kChannels * (uint64_t)sp * (uint64_t)sp * elemBytes;
        const uint64_t filter = (uint64_t)kChannels *
                                (uint64_t)(v.depthwise ? 1 : kChannels) *
                                (uint64_t)(v.kernel * v.kernel) * elemBytes;
        const uint64_t bytes = onnxHeldBytes(
            ep, map + filter, map + map / (uint64_t)(v.stride * v.stride));
        const uint64_t budget = maxRungBytes();
        if (bytes > budget)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld needs %llu MB of a %llu MB "
                       "budget, stopping\n",
                       ep.providerKey.c_str(), row.c_str(),
                       (long long)sp, (long long)sp,
                       (unsigned long long)(bytes >> 20),
                       (unsigned long long)(budget >> 20));
          break;
        }
        if (lastRate > 0.0 && convFlops(v, sp) / lastRate > kMaxIterUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld would take too long, "
                       "stopping\n",
                       ep.providerKey.c_str(), row.c_str(),
                       (long long)sp, (long long)sp);
          break;
        }
        // On a GPU a pass is also held to what one run may keep the device
        // busy (gpuRunCapUs): a driver resets a GPU held too long.
        if (lastRate > 0.0 && runCapUs > 0.0 &&
            convFlops(v, sp) / lastRate > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld would keep the GPU busy "
                       "~%.2f s a pass, past --max-time-ml-gpu (%.2f s), "
                       "stopping\n",
                       ep.providerKey.c_str(), row.c_str(), (long long)sp,
                       (long long)sp, convFlops(v, sp) / lastRate / 1.0e6,
                       runCapUs / 1.0e6);
          break;
        }
        // The compile cap, checked before paying for the build
        // (mlPredictCreateUs); the first size always builds.
        const double predictedCreateUs = xpupeak::mlPredictCreateUs(
            prevCreateUs, prevPrevCreateUs, /*confirming=*/strikes > 0);
        if (sp > kMinSpatial && prevCreateUs > 0.0 &&
            predictedCreateUs > kOnnxMaxCreateUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld predicted create %.1f s%s > "
                       "%.1f s, stopping\n",
                       ep.providerKey.c_str(), row.c_str(),
                       (long long)sp, (long long)sp, predictedCreateUs / 1.0e6,
                       strikes > 0 ? " (after a size that did not gain)" : "",
                       kOnnxMaxCreateUs / 1.0e6);
          break;
        }

        // The first rung that runs is profiled: one run tells us the width
        // the Conv kernel actually consumed.  A provider without an fp16
        // convolution runs the fp16 row in fp32 behind an inserted cast and
        // the two precision rows then land on each other -- the CPU EP's do,
        // to three figures -- which is worth saying rather than leaving to be
        // noticed.
        const bool profileThis = (rungs == 0);
        auto createStart = std::chrono::steady_clock::now();
        ConvSetup c = makeSetup(rt, ep, dt.dtype, v, sp, profileThis);
        auto createEnd = std::chrono::steady_clock::now();
        double createUs = std::chrono::duration<double, std::micro>(
                              createEnd - createStart).count();
        XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld session create %.1f s\n",
                     ep.providerKey.c_str(), row.c_str(),
                     (long long)sp, (long long)sp, createUs / 1.0e6);
        if (!c.session)
        {
          if (firstErr.empty())
            firstErr = c.error;
          if (c.offDevice)
          {
            XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld %s\n", ep.providerKey.c_str(),
                         row.c_str(), (long long)sp, (long long)sp, c.error.c_str());
            if (rungs > 0)
            {
              offDeviceAbove = sp;
              break;
            }
            prevPrevCreateUs = prevCreateUs;
            prevCreateUs = createUs;
            if (++offDeviceBelow < kOnnxOffDevicePatience)
              continue;
          }
          else
            logFailure(sp, "session failed", c.error);
          break;
        }

        const double per_iter_us =
            warmAndProbe([&](unsigned n) { return timeRuns(rt, c, n); }, warmupCount);
        if (profileThis)
        {
          std::string ranIn;
          (void)onnxCollectExecutedOps(rt, c.session, &ranIn, "Conv");
          const char *want = onnxProfileTypeName(dt.dtype);
          if (want[0] && !ranIn.empty() && ranIn != want)
          {
            XPUPEAK_VLOG("convolution[%s/%s]: ran in %s, not %s\n",
                         ep.providerKey.c_str(), row.c_str(), ranIn.c_str(), want);
            ranWider = ranIn;
          }
        }
        if (per_iter_us <= 0.0)
        {
          logFailure(sp, "run failed", c.error);
          if (firstErr.empty())
          {
            firstErr = c.error.empty() ? "run failed" : c.error;
            errStatus = ResultStatus::Error;
          }
          destroySetup(rt, c);
          break;
        }

        unsigned int iters = pickIters(per_iter_us, kSizeBudgetUs,
                                       forceIters ? specifiedIters : 0,
                                       xpupeak::kMlMaxIters);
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
          logFailure(sp, "timed runs failed", c.error);
          if (firstErr.empty())
          {
            firstErr = c.error.empty() ? "run failed" : c.error;
            errStatus = ResultStatus::Error;
          }
        }
        // What the timed runs computed (onnxNonFiniteReason), read once they
        // are over.  A wrong answer withholds the whole row, as in gemm.cpp.
        const std::string wrong =
            (mean_us > 0.0)
                ? onnxNonFiniteReason(c.outBuf.data(), kChannels, dt.dtype,
                                      "on a " + std::to_string(sp) + "x" +
                                          std::to_string(sp) + " feature map")
                : std::string();
        destroySetup(rt, c);
        if (mean_us <= 0.0)
          break;
        if (!wrong.empty())
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %s\n", ep.providerKey.c_str(),
                       row.c_str(), wrong.c_str());
          best = 0.0;
          firstErr = wrong;
          errStatus = ResultStatus::Error;
          break;
        }

        rungs++;
        if (firstSpatial == 0)
          firstSpatial = sp;
        const double flops = convFlops(v, sp);
        const double rate = flops * 1.0e6 / mean_us;
        lastRate = flops / mean_us;
        XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld -> %.3f\n",
                     ep.providerKey.c_str(), row.c_str(),
                     (long long)sp, (long long)sp, rate);

        // Climb to the plateau (kOnnxPlateauGain, one grace size).
        if (rate > best * kOnnxPlateauGain)
        {
          strikes = 0;
          best = rate;
          bestSpatial = sp;
        }
        else
        {
          if (rate > best)
          {
            best = rate;
            bestSpatial = sp;
          }
          if (ladderDropEnds(rate, best, 4.0 * mean_us))
          {
            XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld fell to %.0f%% of the best, and the next "
                         "size would take ~%.0f s a pass, stopping\n",
                         ep.providerKey.c_str(), row.c_str(), (long long)sp, (long long)sp,
                         100.0 * rate / best, 4.0 * mean_us / 1.0e6);
            break;
          }
          if (++strikes >= kOnnxPlateauStrikes)
          {
            XPUPEAK_VLOG("convolution[%s/%s]: plateau past %lldx%lld\n",
                         ep.providerKey.c_str(), row.c_str(),
                         (long long)bestSpatial, (long long)bestSpatial);
            break;
          }
        }

        // Measured, not predicted.  The gate at the top of the loop
        // extrapolates the next size's cost from this one's rate, which is
        // blind to a provider that falls off a cliff between rungs; this one
        // asks only whether the pass just timed took longer than a pass is
        // allowed to, and the next feature map is four times the work.
        if (per_iter_us > kMaxIterUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld measured %.1f s per pass, "
                       "stopping\n",
                       ep.providerKey.c_str(), row.c_str(),
                       (long long)sp, (long long)sp, per_iter_us / 1.0e6);
          break;
        }
        if (runCapUs > 0.0 && per_iter_us > runCapUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld measured %.2f s a pass, "
                       "past --max-time-ml-gpu (%.2f s), stopping\n",
                       ep.providerKey.c_str(), row.c_str(), (long long)sp,
                       (long long)sp, per_iter_us / 1.0e6, runCapUs / 1.0e6);
          break;
        }

        // A size that compiled past the cap anyway is kept, and ends the
        // ladder.
        if (sp != kMinSpatial && createUs > kOnnxMaxCreateUs)
        {
          XPUPEAK_VLOG("convolution[%s/%s]: %lldx%lld create %.1f s > %.1f s, stopping\n",
                       ep.providerKey.c_str(), row.c_str(),
                       (long long)sp, (long long)sp,
                       createUs / 1.0e6, kOnnxMaxCreateUs / 1.0e6);
          break;
        }
        prevPrevCreateUs = prevCreateUs;
        prevCreateUs = createUs;
      }

      if (best > 0.0)
      {
        logger::EmitOptions o;
        o.dims = dims;
        const std::string side = std::to_string(bestSpatial);
        o.description = desc + "  Fastest at a " + side + "x" + side +
                        " feature map";
        if (!ranWider.empty())
          o.description += ", run in " + ranWider + " (no " +
                           std::string(dt.label) + " kernel)";
        if (offDeviceBelow > 0 && offDeviceAbove > 0)
          o.description += "; maps below " + std::to_string(firstSpatial) +
                           " and from " + std::to_string(offDeviceAbove) +
                           " square ran on another unit";
        else if (offDeviceBelow > 0)
          o.description += "; maps below " + std::to_string(firstSpatial) +
                           " square ran on another unit";
        else if (offDeviceAbove > 0)
          o.description += "; from " + std::to_string(offDeviceAbove) +
                           " square it ran on another unit";
        o.description += ".";
        test.emit(row, (float)best, o);
      }
      else
      {
        test.skip(row, onnxFailureStatus(firstErr, errStatus),
                  firstErr.empty() ? "convolution unsupported" : firstErr,
                  desc, dims);
      }
    }
  }

  test.end();
  return 0;
}

#endif // ENABLE_ONNX
