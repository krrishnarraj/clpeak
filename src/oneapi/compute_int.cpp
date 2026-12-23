#ifdef ENABLE_ONEAPI

#include "oneapi_peak.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <sycl/sycl.hpp>
#include <string>

using xpupeak::Dim; using xpupeak::DType;

namespace xpupeak_oneapi {
uint32_t pickComputeBlocks(const oneapi_device_info_t &info,
                           uint32_t blockSize, uint32_t outElemsPerBlock,
                           uint32_t elemSize);
float    computeFlops(uint64_t totalThreads, uint32_t workPerWI, float meanUs);
}

// No int8 dot-product test here.  SYCL has no intrinsic for the instruction:
// sycl::ext::oneapi::dot_acc is portable C++ in the header, four multiply-adds
// over a union of char[4], and IGC does not recognise it.  An Arc A380 read
// 1.83 TOPS through it where Vulkan reads 16.  A real one needs a device
// builtin under __SYCL_DEVICE_ONLY__ (IGC's __builtin_IB_dp4a_ss, or
// OpSDotAccSat by a __spirv_ declaration), for Intel GPUs alone.

// Integer MAD macros: shape mirrors compute_int32.hip exactly.  The alternating
// read/write builds a dependency chain so the loop can't be hoisted.
// Chain shape and why: see *The MAD chain* in include/common/kernel-rules.md.
// One IMAD_16 = 16 mul-adds = 32 int ops per lane.  Width-invariant total:
// width W runs baseIters/W iters * 32*W ops = baseIters*32 ops/WI.
// baseIters=128 -> 4096 (COMPUTE_FP_WORK_PER_WI, matches ROCm int32).
#define IMAD_4(x, c)  x = x * x + c; x = x * x + c; x = x * x + c; x = x * x + c;
#define IMAD_16(x, c) IMAD_4(x, c) IMAD_4(x, c) IMAD_4(x, c) IMAD_4(x, c)

// Second chain shape, raced against the one above: x_k = x_k * x_(k+1) + c
// over N accumulators.  Intel Alchemist halves a three-source mad whose source
// operands are not all distinct, and x = x*x + c reads {x, x, c}; rotating the
// multiplier through the other accumulators fixes that while staying
// quadratic, which the affine shape the FP families use is not.  That matters
// here and not there: an integer affine recurrence folds legally, because
// integer multiply and add really are associative and distributive.  Full
// rationale in *The second integer shape* in include/common/kernel-rules.md.
//
// N is 4 at width 1 and 2 above; rotating needs two accumulators minimum to
// stay quadratic.  Both shapes issue 16 chain instructions per outer
// iteration, so the two readings stay comparable.
template <int W> struct RotChains { static constexpr int N = (W == 1) ? 4 : 2; };

namespace { struct IntTag; }
template <typename Tag, int W> class compute_int_vec_kernel;
template <typename Tag, int W> class compute_int_rot_kernel;

template <typename Tag, int W>
static void runIntWidth(OneapiPeak &peak, OneapiDevice &dev,
                        logger::TestScope &test,
                        int *out, uint64_t totalThreads, uint32_t blockSize,
                        int baseIters, int scalarA, uint32_t workPerWI,
                        unsigned int targetTimeUs, unsigned int forced)
{
  using VecT = sycl::vec<int, W>;
  int iters = baseIters / W;
  if (iters < 1) iters = 1;
  const int A = scalarA;

  auto submit = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_int_vec_kernel<Tag, W>>(
        sycl::nd_range<1>(totalThreads, blockSize),
        [=](sycl::nd_item<1> it) {
          VecT x, c;
          #pragma unroll
          for (int k = 0; k < W; k++)
          {
            x[k] = A + k;
            c[k] = (int)it.get_local_id(0) + k;
          }
          #pragma unroll 1
          for (int i = 0; i < iters; i++) { IMAD_16(x, c) }
          int acc = 0;
          #pragma unroll
          for (int k = 0; k < W; k++) acc += x[k];
          out[it.get_global_id(0)] = acc;
        });
    });
  };

  constexpr int NCHAIN = RotChains<W>::N;
  auto submitRot = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<compute_int_rot_kernel<Tag, W>>(
        sycl::nd_range<1>(totalThreads, blockSize),
        [=](sycl::nd_item<1> it) {
          VecT xs[NCHAIN], c;
          #pragma unroll
          for (int k = 0; k < W; k++) c[k] = (int)it.get_local_id(0) + k;
          #pragma unroll
          for (int n = 0; n < NCHAIN; n++)
          {
            #pragma unroll
            for (int k = 0; k < W; k++) xs[n][k] = A + k + n;
          }

          #pragma unroll 1
          for (int i = 0; i < iters; i++)
          {
            #pragma unroll
            for (int m = 0; m < 16 / NCHAIN; m++)
            {
              #pragma unroll
              for (int n = 0; n < NCHAIN; n++)
                xs[n] = xs[n] * xs[(n + 1) % NCHAIN] + c;
            }
          }

          VecT r = xs[0];
          #pragma unroll
          for (int n = 1; n < NCHAIN; n++) r += xs[n];
          int acc = 0;
          #pragma unroll
          for (int k = 0; k < W; k++) acc += r[k];
          out[it.get_global_id(0)] = acc;
        });
    });
  };

  const char *note = oneapiWidthNote(W);
  const Dims dims = {{Dim::Width, W}};
  // Its id is its dims' words (`x8`, an 8-wide int32 vector).
  const std::string id = xpupeak::readingId(dims, {Dim::Width});
  const char *label = id.c_str();
  float us = peak.runKernel(dev, submit, targetTimeUs, forced);
  if (us <= 0.0f)
  {
    test.skip(id, ResultStatus::Error, "kernel launch failed", note, dims);
    return;
  }
  float value = xpupeak_oneapi::computeFlops(totalThreads, workPerWI, us);

  // Race the rotating chain and keep the faster reading.
  float rotUs = peak.runKernel(dev, submitRot, targetTimeUs, forced);
  if (rotUs > 0.0f)
  {
    float rotValue = xpupeak_oneapi::computeFlops(totalThreads, workPerWI, rotUs);
    XPUPEAK_VLOG("%s: squaring chain %.1f, alt chain %.1f ops\n", label, value, rotValue);
    if (rotValue > value * MAX_ALT_CHAIN_RATIO)
      XPUPEAK_VLOG("%s: alt chain %.1fx faster -- rejecting it as a compiler fold\n",
                   label, rotValue / value);
    else if (rotValue > value)
      value = rotValue;
  }

  test.emit(id, value, note, dims);
}

// --------------------------------------------------------------------------
// Integer compute (32-bit IMAD) — vector widths x1 / x2 / x4 / x8 / x16
// --------------------------------------------------------------------------
int OneapiPeak::runComputeInt32(OneapiDevice &dev, benchmark_config_t &cfg)
{
  logger::TestSpec spec =
    {"ops",
     "Peak 32-bit integer arithmetic rate.",
     TestShape::Homogeneous, "vector width"};
  // Its readings are vector widths of int32 (`x8`), as their dims say.
  spec.dims = {{Dim::Dtype, DType::Int32}};
  auto test = currentDeviceScope->beginTest(spec);

  const uint32_t blockSize = 256;
  uint32_t numBlocks = xpupeak_oneapi::pickComputeBlocks(dev.info, blockSize, blockSize, sizeof(int));
  uint64_t totalThreads = (uint64_t)numBlocks * blockSize;

  int *out = sycl::malloc_device<int>(totalThreads, dev.stream);
  if (!out)
  {
    for (uint32_t w : {1u, 2u, 4u, 8u, 16u})
      test.skip(xpupeak::readingId({{Dim::Width, w}}, {Dim::Width}), ResultStatus::Error,
                "Failed to allocate output buffer", oneapiWidthNote(w), {{Dim::Width, w}});
    return -1;
  }

  const int A = 3;
  const unsigned int forced = forceIters ? specifiedIters : 0;
  runIntWidth<IntTag, 1 >(*this, dev, test, out, totalThreads, blockSize, 128, A, COMPUTE_FP_WORK_PER_WI, cfg.targetTimeUs, forced);
  runIntWidth<IntTag, 2 >(*this, dev, test, out, totalThreads, blockSize, 128, A, COMPUTE_FP_WORK_PER_WI, cfg.targetTimeUs, forced);
  runIntWidth<IntTag, 4 >(*this, dev, test, out, totalThreads, blockSize, 128, A, COMPUTE_FP_WORK_PER_WI, cfg.targetTimeUs, forced);
  runIntWidth<IntTag, 8 >(*this, dev, test, out, totalThreads, blockSize, 128, A, COMPUTE_FP_WORK_PER_WI, cfg.targetTimeUs, forced);
  runIntWidth<IntTag, 16>(*this, dev, test, out, totalThreads, blockSize, 128, A, COMPUTE_FP_WORK_PER_WI, cfg.targetTimeUs, forced);

  sycl::free(out, dev.stream);
  return 0;
}

#endif // ENABLE_ONEAPI
