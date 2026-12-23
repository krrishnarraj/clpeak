#ifdef ENABLE_ONEAPI

#include "oneapi_peak.h"
#include <common/common.h>
#include <common/form_race.h>
#include <common/reading_id.h>

#include <sycl/sycl.hpp>
#if defined(XPUPEAK_ONEAPI_HAS_BF16) || __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
#include <sycl/ext/oneapi/bfloat16.hpp>
#endif
#include <algorithm>

using xpupeak::Dim; using xpupeak::DType;

// --------------------------------------------------------------------------
// MAD macro shape matches the ROCm/CUDA/OpenCL backends: 16 fused mul-adds
// per MAD_16, x = x*x + c, building a dependency chain the compiler cannot
// hoist or vectorize away.  One MAD_16 = 16 fma = 32 flops per lane.
//
// Chain shape and why: see *The MAD chain* in include/common/kernel-rules.md.
//
// Total ops/WI is width-invariant: for vector width W we run baseIters/W
// outer iterations, each doing 32*W flops, so total = baseIters*32 flops/WI.
// SP/HP: baseIters=128 -> 4096 (COMPUTE_FP_WORK_PER_WI).
// DP:    baseIters=16  -> 512  (COMPUTE_DP_WORK_PER_WI).
// --------------------------------------------------------------------------
#define MAD_4(x, c)  x = sycl::fma(x, x, c); x = sycl::fma(x, x, c); \
                     x = sycl::fma(x, x, c); x = sycl::fma(x, x, c);
#define MAD_16(x, c) MAD_4(x, c) MAD_4(x, c) MAD_4(x, c) MAD_4(x, c)

// Second chain shape, raced against the one above: x_k = a*x_k + b over N
// independent accumulators, three distinct source registers per fma.  Intel
// Alchemist halves a three-source mad whose operands are not all distinct, so
// x = x*x + c reports half rate there -- which is most of what this backend
// runs on.  Full rationale, and why the integer families use a third shape
// instead: *The second float shape* in include/common/kernel-rules.md.
//
// N is 4 at width 1, 2 at width 2 and 1 above, where the vector itself
// supplies the parallelism; live values per lane stay at ~5 either way.
// Both shapes issue 16 chain instructions per outer iteration, so the
// per-work-item op budget and the two readings stay comparable.
//
// A third shape races beside those two: the same affine chains with b
// uniform -- one value in every component -- and, for fp32/fp16, 128 chain
// instructions per trip.  Both are for Alchemist, which this backend mostly
// runs on.  At SIMD32 a mad whose three sources share a register bank pays for
// the conflict, and a uniform b caps that at one half of a mad; and these
// loops are pinned rolled (#pragma unroll 1), so at 16 a trip the counter is
// a tenth of the instructions issued.  It races rather than replacing the
// second shape because, in its place on Intel's CPU runtime (Threadripper
// 3955WX), it read float2/float4 at 291/701 GFLOPS against 783/1546 and cost
// double2 and half2-half8 30-54%, while lifting float16 and double4-16 by
// 38-90%: SYCL's vectors compile differently enough there that neither form
// wins everywhere.
//
// A fourth races wherever the device offers a sub-group of 16: the second
// shape's per-lane b at the third shape's depth, pinned to 16 lanes.  Vulkan
// and OpenCL time their affine chain at that width too, because at SIMD32 an
// Alchemist fp32 value spans four registers in both banks and the allocator
// lays the three sources of a mad out to collide; at SIMD16 they mostly do
// not.  On an Arc A380 (driver 8993), at the width the compiler picks, mp read
// 3.42 TFLOPS with the second shape and 3.89 with the third, and pinned to 16
// it read 4.60; float and float2 went from 4.08-4.12 to 4.85-4.88.  fp16 is
// where oneAPI parts company with the other two: their fp16 pinned to 16 runs
// at its fp32 rate, but here the pinned build read 9.50 against 9.75 at the
// compiler's width and won at half8, 9.37 against 7.79, so nothing on that
// card drops it.  The widths race as an xpupeak::FormRace that drops only a
// clear loser (include/common/form_race.h), as in those two backends.
template <int W> struct AffineChains { static constexpr int N = (W == 1) ? 4 : (W == 2) ? 2 : 1; };

static bool offersSubGroup16(const oneapi_device_info_t &info)
{
  return std::find(info.subGroupSizes.begin(), info.subGroupSizes.end(), (size_t)16) !=
         info.subGroupSizes.end();
}

// Four-chain affine, for the families whose accumulator round-trips through a
// narrow type once per outer iteration (mp, bf16).  The chains earn their keep:
// with one chain, mp on an Intel CPU runtime measured 373.1 against 373.8, a
// dead wash, while the four-chain float path on the same device went 396 ->
// 1552 GFLOPS.
//
// Four chains do cost four conversions per round against the squaring build's
// one, which is why both families run a 128-instruction inner loop rather than
// MAD_16.  Amortised over 16 that was 25% uncounted instruction overhead, and
// on Alchemist it is not a shape you can decline -- the squaring build, which
// needs only one conversion, is the one the three-distinct-source rule halves
// there.  An Arc A380 read mp at 2.78 TFLOPS against 4.89 for fp32 (57%) at
// MAD_16, where an RTX 5060, free to take the squaring build, sat at 88%.
// Over 128 the same four conversions cost ~3%.
#define MAD_G_AFF4(a, b)     x0 = sycl::fma(a, x0, b); x1 = sycl::fma(a, x1, b); \
                             x2 = sycl::fma(a, x2, b); x3 = sycl::fma(a, x3, b);
#define MAD_16_AFF4(a, b)    MAD_G_AFF4(a, b) MAD_G_AFF4(a, b) \
                             MAD_G_AFF4(a, b) MAD_G_AFF4(a, b)

// What every kernel of one test is launched with.
struct ComputeRun
{
  OneapiPeak &peak;
  OneapiDevice &dev;
  logger::TestScope &test;
  uint64_t totalThreads;
  uint32_t blockSize;
  uint32_t workPerWI;
  unsigned int targetTimeUs, forced;

  // The rate `shape` reaches, or 0 when it failed to launch.
  float rateOf(const OneapiPeak::KernelSubmitter &shape) const
  {
    const float us = peak.runKernel(dev, shape, targetTimeUs, forced);
    return us > 0.0f ? xpupeak_oneapi::computeFlops(totalThreads, workPerWI, us) : 0.0f;
  }
};

// Time a second shape against the squaring chain's rate: its own, or 0 when it
// failed to launch or the fold guard rejects it.  A failure here is not an
// error -- the squaring chain already produced a reading.
static float raceShape(const ComputeRun &run, const char *label, float squaring,
                       const OneapiPeak::KernelSubmitter &shape, const char *what)
{
  const float rate = run.rateOf(shape);
  if (rate <= 0.0f)
    return 0.0f;
  XPUPEAK_VLOG("%s: %s %.1f flops\n", label, what, rate);
  if (rate > squaring * MAX_ALT_CHAIN_RATIO)
  {
    XPUPEAK_VLOG("%s: %s %.1fx faster -- rejecting it as a compiler fold\n",
                 label, what, rate / squaring);
    return 0.0f;
  }
  return rate;
}

// Per-family kernel-name tags (SYCL needs a unique type per parallel_for).
namespace { struct SpTag; struct HpTag; struct DpTag; }
template <typename Tag, typename T, int W> class compute_fp_vec_kernel;
template <typename Tag, typename T, int W> class compute_fp_aff_kernel;
template <typename Tag, typename T, int W> class compute_fp_affu_kernel;
template <typename Tag, typename T, int W> class compute_fp_aff16_kernel;

// A work-item of the affine shapes: AffineChains<W>::N chains of x_k = a*x_k + b,
// `STEPS` chain instructions a trip over all of them, with b per lane or uniform.
// Stores the sum of every lane of every chain.
//
// Seeds in T arithmetic only: a double here would pull in the fp64 aspect and
// make the kernel fail to launch on devices without fp64 (e.g. Intel Arc).
//
// Inlined by force: left to itself DPC++ calls it from some kernels, and unrolls
// it otherwise than it does the kernel's own code.
template <typename T, int W, int STEPS, bool UNIFORM_B>
[[gnu::always_inline]] static inline void affineChains(sycl::nd_item<1> it, T A, int iters, T *out)
{
  using VecT = sycl::vec<T, W>;
  constexpr int NCHAIN = AffineChains<W>::N;
  VecT xs[NCHAIN], a, perLane;
  #pragma unroll
  for (int k = 0; k < W; k++)
  {
    a[k] = (T)it.get_local_id(0) + (T)k;
    if constexpr (!UNIFORM_B) perLane[k] = a[k] + (T)2;
  }
  const VecT uniform(A + (T)2);
  const VecT &b = UNIFORM_B ? uniform : perLane;
  // Chain n starts a whole vector width past chain n-1, not one past.
  // Two scalar chains that start on the same value stay bitwise
  // identical forever, and a compiler that scalarises the vector then
  // CSEs one away, inflating the reading by NCHAIN/(NCHAIN-1).  At
  // W=2 a +n spacing gives xs[0] = (A, A+1) and xs[1] = (A+1, A+2).
  #pragma unroll
  for (int n = 0; n < NCHAIN; n++)
  {
    #pragma unroll
    for (int k = 0; k < W; k++) xs[n][k] = A + (T)k + (T)(n * W);
  }

  #pragma unroll 1
  for (int i = 0; i < iters; i++)
  {
    #pragma unroll
    for (int m = 0; m < STEPS / NCHAIN; m++)
    {
      #pragma unroll
      for (int n = 0; n < NCHAIN; n++) xs[n] = sycl::fma(a, xs[n], b);
    }
  }

  VecT r = xs[0];
  #pragma unroll
  for (int n = 1; n < NCHAIN; n++) r += xs[n];
  T acc = (T)0;
  #pragma unroll
  for (int k = 0; k < W; k++) acc += r[k];
  out[it.get_global_id(0)] = acc;
}

// One vector-width variant of an FP compute test.  Builds sycl::vec<T,W>
// with distinct per-lane seeds (so the compiler can't collapse the vector to
// a scalar broadcast), runs the FMA dependency chain, reduces lanes into the
// output, times via runKernel, and emits the metric.  A, the seed, reaches the
// kernel as an argument, which the compiler cannot fold.  D is the uniform-b
// shape's MAD_16s per trip.  `widthRace` carries the sub-group race from one
// vector width to the next: form `false` is the compiler's width, `true` the
// pinned 16.
template <typename Tag, typename T, int W, int D>
static void runFpWidth(const ComputeRun &run, T *out, int baseIters, T A,
                       xpupeak::FormRace &widthRace)
{
  using VecT = sycl::vec<T, W>;
  const int iters  = std::max(baseIters / W, 1);
  const int itersD = std::max(baseIters / (W * D), 1);
  const sycl::nd_range<1> range(run.totalThreads, run.blockSize);

  auto submit = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_fp_vec_kernel<Tag, T, W>>(range,
        [=](sycl::nd_item<1> it) {
          VecT x, c;
          // Seeds in T arithmetic only, as in affineChains().
          #pragma unroll
          for (int k = 0; k < W; k++)
          {
            x[k] = A + (T)k;
            c[k] = (T)it.get_local_id(0) + (T)k;
          }
          #pragma unroll 1
          for (int i = 0; i < iters; i++) { MAD_16(x, c) }
          VecT r = x;
          T acc = (T)0;
          #pragma unroll
          for (int k = 0; k < W; k++) acc += r[k];
          out[it.get_global_id(0)] = acc;
        });
    });
  };
  // Second shape: as many chain instructions a trip as the squaring one.
  auto submitAff = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_fp_aff_kernel<Tag, T, W>>(range,
        [=](sycl::nd_item<1> it) {
          affineChains<T, W, 16, false>(it, A, iters, out);
        });
    });
  };
  // Third shape: a uniform b, D MAD_16s a trip.
  auto submitAffU = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_fp_affu_kernel<Tag, T, W>>(range,
        [=](sycl::nd_item<1> it) {
          affineChains<T, W, 16 * D, true>(it, A, itersD, out);
        });
    });
  };
  // Fourth shape: the second's per-lane b at the third's depth, pinned to a
  // sub-group of 16.  Submitted only where the device offers 16.
  auto submitAff16 = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_fp_aff16_kernel<Tag, T, W>>(range,
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          affineChains<T, W, 16 * D, false>(it, A, itersD, out);
        });
    });
  };

  const char *note = oneapiWidthNote(W);
  const Dims dims = {{Dim::Width, W}};
  // Its id is its dims' words (`x4`).
  const std::string id = xpupeak::readingId(dims, {Dim::Width});
  const char *label = id.c_str();
  const float squaring = run.rateOf(submit);
  if (squaring <= 0.0f)
  {
    run.test.skip(id, ResultStatus::Error, "kernel launch failed", note, dims);
    return;
  }

  XPUPEAK_VLOG("%s: squaring chain %.1f flops\n", label, squaring);
  const bool sg16 = offersSubGroup16(run.dev.info);
  double raced[2] = {0.0, 0.0};
  if (widthRace.runs(false))
  {
    raced[0] = raceShape(run, label, squaring, submitAff, "alt chain");
    raced[0] = std::max<double>(raced[0], raceShape(run, label, squaring, submitAffU,
                                                    "uniform-b alt chain"));
  }
  if (sg16 && widthRace.runs(true))
    raced[1] = raceShape(run, label, squaring, submitAff16, "alt chain at sub-group 16");
  const float value = std::max(squaring, (float)std::max(raced[0], raced[1]));

  if (sg16)
  {
    if (widthRace.runs(true) && raced[1] <= 0.0)
      widthRace.drop(true);
    if (widthRace.runs(false) && widthRace.runs(true))
    {
      widthRace.dropTrailing(raced);
      if (!widthRace.runs(false) || !widthRace.runs(true))
        XPUPEAK_VLOG("%s: alt chain at the %s sub-group trails by %.1fx -- dropped from here\n",
                     label, widthRace.runs(true) ? "compiler's" : "16",
                     widthRace.runs(true) ? raced[1] / raced[0] : raced[0] / raced[1]);
    }
  }

  run.test.emit(id, value, note, dims);
}

// The output buffer of a compute test, one T per work-item, and what its kernels
// are launched with; `body` runs them.  False when there was no memory for it.
template <typename T, typename Body>
static bool withComputeRun(OneapiPeak &peak, OneapiDevice &dev, const benchmark_config_t &cfg,
                           logger::TestScope &test, uint32_t workPerWI, Body body)
{
  const uint32_t blockSize = 256;
  const uint32_t numBlocks = xpupeak_oneapi::pickComputeBlocks(dev.info, blockSize, blockSize,
                                                               sizeof(T));
  const ComputeRun run = {peak, dev, test, (uint64_t)numBlocks * blockSize, blockSize, workPerWI,
                          cfg.targetTimeUs, peak.forceIters ? peak.specifiedIters : 0};
  T *out = sycl::malloc_device<T>(run.totalThreads, dev.stream);
  if (!out)
    return false;
  body(run, out);
  sycl::free(out, dev.stream);
  return true;
}

// The {1,2,4,8,16} sweep of one FP family.  `unsupported` is why the device has
// none of it, or null.
template <typename Tag, typename T, int D>
static int runFpSweep(OneapiPeak &peak, OneapiDevice &dev, const benchmark_config_t &cfg,
                      logger::TestScope &test, const char *unsupported,
                      int baseIters, uint32_t workPerWI)
{
  if (unsupported)
  {
    oneapiSkipWidths(test, {1, 2, 4, 8, 16}, ResultStatus::Unsupported, unsupported);
    return 0;
  }
  const bool ran = withComputeRun<T>(peak, dev, cfg, test, workPerWI,
                                     [&](const ComputeRun &run, T *out) {
    const T A = (T)1.3;
    xpupeak::FormRace widthRace;
    runFpWidth<Tag, T, 1, D>(run, out, baseIters, A, widthRace);
    runFpWidth<Tag, T, 2, D>(run, out, baseIters, A, widthRace);
    runFpWidth<Tag, T, 4, D>(run, out, baseIters, A, widthRace);
    runFpWidth<Tag, T, 8, D>(run, out, baseIters, A, widthRace);
    // 16-wide keeps one MAD_16 a trip -- already 256 lane-FMAs -- like OpenCL's
    // float16, which as one straight-line trip Intel's CPU runtime stopped
    // vectorising across work-items.
    runFpWidth<Tag, T, 16, 1>(run, out, baseIters, A, widthRace);
  });
  if (!ran)
  {
    oneapiSkipWidths(test, {1, 2, 4, 8, 16}, ResultStatus::Error,
                     "Failed to allocate output buffer");
    return -1;
  }
  return 0;
}

// --------------------------------------------------------------------------
// Single, half and double precision — vector widths x1 / x2 / x4 / x8 / x16
// --------------------------------------------------------------------------
int OneapiPeak::runComputeSP(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"flops",
                        "Peak fp32 arithmetic rate of the device's ALUs, with no memory traffic.",
                        TestShape::Homogeneous, "vector width"};
  spec.dims = {{Dim::Dtype, DType::Fp32}};
  auto test = currentDeviceScope->beginTest(spec);
  return runFpSweep<SpTag, float, 8>(*this, dev, cfg, test, nullptr,
                                     /*baseIters=*/128, COMPUTE_FP_WORK_PER_WI);
}

int OneapiPeak::runComputeHP(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"flops",
                        "Peak fp16 arithmetic rate, with fp16 inputs and accumulator.",
                        TestShape::Homogeneous, "vector width"};
  spec.dims = {{Dim::Dtype, DType::Fp16}};
  auto test = currentDeviceScope->beginTest(spec);
  return runFpSweep<HpTag, sycl::half, 8>(
      *this, dev, cfg, test,
      dev.info.fp16Supported ? nullptr : "fp16 not supported by this oneAPI device",
      /*baseIters=*/128, COMPUTE_FP_WORK_PER_WI);
}

int OneapiPeak::runComputeDP(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec{"flops",
                        "Peak fp64 arithmetic rate.",
                        TestShape::Homogeneous, "vector width"};
  spec.dims = {{Dim::Dtype, DType::Fp64}};
  auto test = currentDeviceScope->beginTest(spec);
  return runFpSweep<DpTag, double, 1>(
      *this, dev, cfg, test,
      dev.info.fp64Supported ? nullptr : "fp64 not supported by this oneAPI device",
      /*baseIters=*/16, COMPUTE_DP_WORK_PER_WI);
}

// --------------------------------------------------------------------------
// The scalar families, whose fp32 accumulator round-trips through a Narrow type
// once per outer iteration: mp (sycl::half) and bf16.  16 trips of 128 fused
// mul-adds, 4096 ops/WI.
// --------------------------------------------------------------------------
template <typename Narrow> class compute_narrow_kernel;
template <typename Narrow> class compute_narrow_alt_kernel;
template <typename Narrow> class compute_narrow_altu_kernel;
template <typename Narrow> class compute_narrow_alt16_kernel;

// A kernel of the affine shapes, with b per work-item or uniform.  Stores the sum
// of its chains.
//
// A function object, not a function like affineChains(): bfloat16 converts
// through a reference, so a seed passed as a parameter is one more copy in
// private memory, where a member is read in place.
template <typename Narrow, bool UNIFORM_B>
struct NarrowAffineChains
{
  float A;
  float *out;

  void operator()(sycl::nd_item<1> it) const
  {
    float a = (float)(Narrow)(float)it.get_local_id(0);
    float b = a + 2.0f;
    float x0 = (float)(Narrow)A;
    if constexpr (UNIFORM_B) b = x0 + 2.0f;
    float x1 = x0 + 1.0f, x2 = x0 + 2.0f, x3 = x0 + 3.0f;
    #pragma unroll 1
    for (int i = 0; i < 16; i++) {
      // MAD_128 = 8 * MAD_16_AFF4 = 256 ops
      MAD_16_AFF4(a, b) MAD_16_AFF4(a, b) MAD_16_AFF4(a, b) MAD_16_AFF4(a, b)
      MAD_16_AFF4(a, b) MAD_16_AFF4(a, b) MAD_16_AFF4(a, b) MAD_16_AFF4(a, b)
      x0 = (float)(Narrow)x0; x1 = (float)(Narrow)x1;
      x2 = (float)(Narrow)x2; x3 = (float)(Narrow)x3;
    }
    out[it.get_global_id(0)] = (x0 + x1) + (x2 + x3);
  }
};

// The one row of such a family.  `unsupported` is why the device has none of
// it, or null.
template <typename Narrow>
static int runNarrow(OneapiPeak &peak, OneapiDevice &dev, const benchmark_config_t &cfg,
                     logger::TestScope &test, const char *unsupported)
{
  // Its one reading is the scalar width: `x1`.
  const Dims dims = {{Dim::Width, 1}};
  const std::string id = xpupeak::readingId(dims, {Dim::Width});
  if (unsupported)
  {
    test.skip(id, ResultStatus::Unsupported, unsupported, "", dims);
    return 0;
  }

  const bool ran = withComputeRun<float>(peak, dev, cfg, test, COMPUTE_FP_WORK_PER_WI,
                                         [&](const ComputeRun &run, float *out) {
    float A = 1.3f;   // not const: the seed has to reach the kernels as an argument
    const sycl::nd_range<1> range(run.totalThreads, run.blockSize);

    auto submit = [=](sycl::queue &q) -> sycl::event {
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<compute_narrow_kernel<Narrow>>(range,
          [=](sycl::nd_item<1> it) {
            float x = (float)(Narrow)A;
            float c = (float)(Narrow)(float)it.get_local_id(0);
            #pragma unroll 1
            for (int i = 0; i < 16; i++) {
              // MAD_128 = 8 * MAD_16 = 256 ops
              MAD_16(x, c) MAD_16(x, c) MAD_16(x, c) MAD_16(x, c)
              MAD_16(x, c) MAD_16(x, c) MAD_16(x, c) MAD_16(x, c)
              x = (float)(Narrow)x;
            }
            out[it.get_global_id(0)] = x;
          });
      });
    };
    const NarrowAffineChains<Narrow, false> altChain{A, out};
    auto submitAlt = [=](sycl::queue &q) -> sycl::event {
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<compute_narrow_alt_kernel<Narrow>>(range, altChain);
      });
    };
    auto submitAltU = [=](sycl::queue &q) -> sycl::event {
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<compute_narrow_altu_kernel<Narrow>>(
          range, NarrowAffineChains<Narrow, true>{A, out});
      });
    };
    auto submitAlt16 = [=](sycl::queue &q) -> sycl::event {
      return q.submit([&](sycl::handler &h) {
        h.parallel_for<compute_narrow_alt16_kernel<Narrow>>(range,
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { altChain(it); });
      });
    };

    const float squaring = run.rateOf(submit);
    if (squaring <= 0.0f)
    {
      test.skip(id, ResultStatus::Error, "kernel launch failed", "", dims);
      return;
    }
    // Every shape races, and the fastest reading the fold guard accepts wins.
    const char *label = id.c_str();
    XPUPEAK_VLOG("%s: squaring chain %.1f flops\n", label, squaring);
    float value = squaring;
    value = std::max(value, raceShape(run, label, squaring, submitAlt, "alt chain"));
    value = std::max(value, raceShape(run, label, squaring, submitAltU, "uniform-b alt chain"));
    if (offersSubGroup16(dev.info))
      value = std::max(value, raceShape(run, label, squaring, submitAlt16,
                                        "alt chain at sub-group 16"));
    test.emit(id, value, nullptr, dims);
  });
  if (!ran)
  {
    test.skip(id, ResultStatus::Error, "Failed to allocate output buffer", "", dims);
    return -1;
  }
  return 0;
}

int OneapiPeak::runComputeMP(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec =
    {"flops",
     "Peak rate of fp16 multiplies accumulated in fp32, without the matrix engine.",
     TestShape::Homogeneous, "vector width"};
  // The family's own accumulator is fp32, so the data type says it all.
  spec.dims = {{Dim::Dtype, DType::Fp16}};
  auto test = currentDeviceScope->beginTest(spec);
  return runNarrow<sycl::half>(
      *this, dev, cfg, test,
      dev.info.fp16Supported ? nullptr : "fp16 not supported by this oneAPI device");
}

// Gated by aspect probe; emulated on iGPUs without native bf16, hardware on
// Arc/PVC/Battlemage.
int OneapiPeak::runComputeBF16(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec =
    {"flops",
     "Peak rate of bf16 multiplies accumulated in fp32, without the matrix engine.  "
     "Devices without bf16 hardware emulate it, at a lower rate.",
     TestShape::Homogeneous, "vector width"};
  // bfloat16-compute's own accumulator is bf16: this one is fp32.
  spec.dims = {{Dim::Dtype, DType::Bf16}, {Dim::Acc, DType::Fp32}};
  auto test = currentDeviceScope->beginTest(spec);
#if __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
  return runNarrow<sycl::ext::oneapi::bfloat16>(
      *this, dev, cfg, test,
      dev.info.bf16Supported ? nullptr : "bf16 not supported by this oneAPI device");
#else
  return runNarrow<sycl::half>(
      *this, dev, cfg, test, "SYCL bfloat16 header not available in this oneAPI toolchain");
#endif
}

#endif // ENABLE_ONEAPI
