#if defined(ENABLE_CPU) && defined(__APPLE__)

// Apple Accelerate-framework GEMM tests: the sanctioned route to the matrix
// coprocessor Apple does not expose as an ISA (AMX on M1-M3, SME units on
// M4+; AVX on Intel Macs).  The per-ISA microbench rows in cpu_matrix.cpp
// probe only *architectural* engines (BFMMLA/SMMLA/SME), so on M1-M3 they
// report Unsupported while ~2/3 of the chip's CPU matrix throughput lives
// behind Accelerate -- these rows close that gap.
//
//   * Accelerate GEMM: cblas_sgemm / cblas_dgemm over a size sweep.  The
//     coprocessor has a real size cliff (fp64 peaks near N=512, fp32 near
//     N=2048, both sag at larger N), so the headline row is the sweep peak
//     and an "8k" row reports the large-N sustained rate.  Per-size results
//     go to stderr under --verbose.
//   * BNNS matmul: fp16 / bf16 via BNNSMatMul -- Accelerate's only public
//     reduced-precision GEMM.  BNNSMatMul is deprecated in favour of the
//     BNNSGraph API, but BNNSGraph consumes compiled model artifacts, which
//     a self-contained microbench can't ship; the direct call still routes
//     to the same kernels.  int8 has NO public matmul in BNNS (quantized
//     inference layers only) and is emitted as an Unsupported row.
//
// Accelerate threads internally, so these are single rows (no ST/MT split):
// the number is the library/coprocessor peak, not a per-core figure.
// bf16 note: on cores without hardware bf16 (M1) the library emulates and
// the row lands *below* the NEON fp32 rows -- honest, and it shows exactly
// what the API delivers on that part.

#include <cpu/cpu_peak.h>
#include <common/common.h>
#include "compute_common.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

namespace {

double nowUs()
{
  using clock = std::chrono::high_resolution_clock;
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
             clock::now().time_since_epoch()).count() / 1000.0;
}

// Best FLOPS over a few repetitions of one gemm() call (2*N^3 flops).
// GEMM calls are chunky and low-variance: 1 warmup, then rep until ~250 ms
// of timed work or 6 reps, whichever comes first (always >= 2).
template <class Fn>
double bestFlops(uint64_t n, Fn gemm)
{
  const double flops = 2.0 * (double)n * (double)n * (double)n;
  gemm();  // warmup (first call pays internal setup / thread spin-up)

  double best = 0.0, spentUs = 0.0;
  for (int r = 0; r < 6; r++)
  {
    double t0 = nowUs();
    gemm();
    double us = nowUs() - t0;
    spentUs += us;
    if (us > 0.0)
      best = std::max(best, flops / (us * 1e-6));
    if (r >= 1 && spentUs >= 250e3)
      break;
  }
  return best;
}

// Skip sizes whose three square buffers would not comfortably fit in RAM.
bool fitsInMem(uint64_t n, size_t elemBytes, uint64_t totalMemBytes)
{
  uint64_t need = 3ull * n * n * elemBytes;
  uint64_t cap  = totalMemBytes ? totalMemBytes / 4 : (2ull << 30);
  return need <= std::min(cap, 2ull << 30);
}

struct SweepResult {
  double peakFlops    = 0.0;   // best over the sweep
  uint64_t peakN       = 0;
  double largestFlops = 0.0;   // rate at the largest size that ran
  uint64_t largestN    = 0;
};

template <class RunSize>
SweepResult sweep(const std::vector<uint64_t> &sizes, size_t elemBytes,
                  uint64_t totalMemBytes, const char *label, RunSize runSize)
{
  SweepResult res;
  for (uint64_t n : sizes)
  {
    if (!fitsInMem(n, elemBytes, totalMemBytes))
      break;
    double g = runSize(n);
    if (g <= 0.0)
      continue;
    XPUPEAK_VLOG("  [accelerate] %s N=%llu: %.1f FLOPS\n", label,
                 (unsigned long long)n, g);
    if (g > res.peakFlops) { res.peakFlops = g; res.peakN = n; }
    res.largestFlops = g;
    res.largestN      = n;
  }
  return res;
}

} // namespace

int CpuPeak::runAppleBlas(benchmark_config_t &cfg)
{
  (void)cfg;
  // Each library is a test of the family, named by its variant.  The engine
  // under it (AMX, SME) is the processor's `engines` fact.

  // ---- Accelerate BLAS GEMM: fp32 + fp64 ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "Matrix-multiply speed through Apple's Accelerate library, the only way "
         "to reach the matrix coprocessor Apple ships but does not expose as "
         "instructions.  The library uses every core itself, so there is no "
         "single-thread row.",
         // Precision and problem size both vary, so no one noun heads the
         // column -- but none of the three readings stands for the others.
         TestShape::Heterogeneous, "", Direction::FromUnit, "Accelerate",
         {{Dim::Impl, dim::Impl::Accelerate}}});

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    SweepResult sp = sweep({256, 512, 1024, 2048, 4096, 8192}, sizeof(float),
                           info.totalMemBytes, "sgemm", [](uint64_t n) {
      std::vector<float> a(n * n, 1.0f), b(n * n, 0.5f), c(n * n, 0.0f);
      return bestFlops(n, [&] {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)n, (int)n, (int)n,
                    1.0f, a.data(), (int)n, b.data(), (int)n,
                    0.0f, c.data(), (int)n);
      });
    });

    // fp64 sweep stops at 4096: the fp64 peak sits at small N anyway and the
    // large sizes only add multi-second runtime at a known-sagging rate.
    SweepResult dp = sweep({256, 512, 1024, 2048, 4096}, sizeof(double),
                           info.totalMemBytes, "dgemm", [](uint64_t n) {
      std::vector<double> a(n * n, 1.0), b(n * n, 0.5), c(n * n, 0.0);
      return bestFlops(n, [&] {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)n, (int)n, (int)n,
                    1.0, a.data(), (int)n, b.data(), (int)n,
                    0.0, c.data(), (int)n);
      });
    });
#pragma clang diagnostic pop

    // Which N peaked is the AMX/SME size-cliff signature -- worth recording
    // when validating a new Apple part.
    XPUPEAK_VLOG("  [accelerate] peak sizes: sgemm N=%llu, dgemm N=%llu\n",
                 (unsigned long long)sp.peakN, (unsigned long long)dp.peakN);

    const char *spNote = "Best 32-bit result over a sweep of matrix sizes; the "
                         "coprocessor is fastest at one particular size.";
    const char *dpNote = "Best 64-bit result over the same size sweep.";
    // Each reading's dims name its data type, and the size it was best at.  A
    // sweep's peak is named by its data type alone, since the size it peaked
    // at is the machine's (`fp32`); the large-N row by its size as well
    // (`fp32 n8192`).
    const Dims spDims{{Dim::Dtype, DType::Fp32}, {Dim::ProblemSize, sp.peakN}};
    const Dims dpDims{{Dim::Dtype, DType::Fp64}, {Dim::ProblemSize, dp.peakN}};
    const Dims spFailed{{Dim::Dtype, DType::Fp32}};
    const Dims dpFailed{{Dim::Dtype, DType::Fp64}};
    if (sp.peakFlops > 0.0)
      test.emit(cpuReadingId(*this, spDims, {Dim::Dtype}), (float)sp.peakFlops, spNote, spDims);
    else
      test.skip(cpuReadingId(*this, spFailed, {Dim::Dtype}), ResultStatus::Error,
                "sgemm sweep failed", spNote, spFailed);
    // Large-N sustained row only when the 8k size actually ran (RAM-gated).
    if (sp.largestN >= 8192)
    {
      const Dims large{{Dim::Dtype, DType::Fp32}, {Dim::ProblemSize, sp.largestN}};
      test.emit(cpuReadingId(*this, large, {Dim::Dtype, Dim::ProblemSize}),
                (float)sp.largestFlops,
                "The 32-bit rate on 8192x8192 matrices -- what large, realistic "
                "problems actually sustain.",
                large);
    }
    if (dp.peakFlops > 0.0)
      test.emit(cpuReadingId(*this, dpDims, {Dim::Dtype}), (float)dp.peakFlops, dpNote, dpDims);
    else
      test.skip(cpuReadingId(*this, dpFailed, {Dim::Dtype}), ResultStatus::Error,
                "dgemm sweep failed", dpNote, dpFailed);
  }

  // ---- BNNS matmul: fp16 / bf16 (+ int8 unsupported row) ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "Matrix-multiply speed through Apple's BNNS library, the only public "
         "route to reduced-precision (16-bit) matrix maths on Apple Silicon.",
         TestShape::Heterogeneous, "data type", Direction::FromUnit, "BNNS",
         {{Dim::Impl, dim::Impl::Bnns}}});

    const char *fp16Note = "16-bit float inputs.";
    const char *bf16Note = "bfloat16 inputs, the AI-oriented 16-bit format.  On "
                           "chips with no bf16 hardware the library emulates it, "
                           "and the rate falls accordingly.";
    const char *int8Note = "8-bit whole-number inputs.";

    // Each reading is named by its data type: `fp16`, `bf16`, `int8`.
    auto idOf = [&](const Dims &d) { return cpuReadingId(*this, d, {Dim::Dtype}); };
    const Dims fp16Type{{Dim::Dtype, DType::Fp16}};
    const Dims bf16Type{{Dim::Dtype, DType::Bf16}};

    if (__builtin_available(macOS 13.0, iOS 16.0, *))
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      auto runBnns = [&](BNNSDataType dt, size_t elemBytes, const char *label)
                         -> SweepResult {
        SweepResult r = sweep({512, 1024, 2048, 4096}, elemBytes,
                              info.totalMemBytes, label, [&](uint64_t n) {
          std::vector<char> a(n * n * elemBytes, 0), b(n * n * elemBytes, 0),
                            c(n * n * elemBytes, 0);
          auto desc = [&](void *data) {
            BNNSNDArrayDescriptor d;
            std::memset(&d, 0, sizeof(d));
            d.layout    = BNNSDataLayoutRowMajorMatrix;
            d.size[0]   = n;
            d.size[1]   = n;
            d.data      = data;
            d.data_type = dt;
            return d;
          };
          BNNSNDArrayDescriptor da = desc(a.data()), db = desc(b.data()),
                                dc = desc(c.data());
          ssize_t ws = BNNSMatMulWorkspaceSize(false, false, 1.0f,
                                               &da, &db, &dc, nullptr);
          std::vector<char> wk(ws > 0 ? (size_t)ws : 0);
          void *wkp = wk.empty() ? nullptr : wk.data();
          if (BNNSMatMul(false, false, 1.0f, &da, &db, &dc, wkp, nullptr) != 0)
            return 0.0;
          return bestFlops(n, [&] {
            BNNSMatMul(false, false, 1.0f, &da, &db, &dc, wkp, nullptr);
          });
        });
        return r;
      };

      const SweepResult fp16 = runBnns(BNNSDataTypeFloat16, 2, "bnns fp16");
      if (fp16.peakFlops > 0.0)
      {
        const Dims d{{Dim::Dtype, DType::Fp16}, {Dim::ProblemSize, fp16.peakN}};
        test.emit(idOf(d), (float)fp16.peakFlops, fp16Note, d);
      }
      else
        test.skip(idOf(fp16Type), ResultStatus::Unsupported, "BNNSMatMul rejected fp16 operands",
                  fp16Note, fp16Type);

      const SweepResult bf16 = runBnns(BNNSDataTypeBFloat16, 2, "bnns bf16");
      if (bf16.peakFlops > 0.0)
      {
        const Dims d{{Dim::Dtype, DType::Bf16}, {Dim::ProblemSize, bf16.peakN}};
        test.emit(idOf(d), (float)bf16.peakFlops, bf16Note, d);
      }
      else
        test.skip(idOf(bf16Type), ResultStatus::Unsupported, "BNNSMatMul rejected bf16 operands",
                  bf16Note, bf16Type);
#pragma clang diagnostic pop
    }
    else
    {
      test.skip(idOf(fp16Type), ResultStatus::Unsupported,
                "BNNSMatMul needs macOS 13 / iOS 16", fp16Note, fp16Type);
      test.skip(idOf(bf16Type), ResultStatus::Unsupported,
                "BNNSMatMul needs macOS 13 / iOS 16", bf16Note, bf16Type);
    }

    // In the ops it would have been measured in, not the test's flops.
    logger::EmitOptions int8Opts;
    int8Opts.description = int8Note;
    int8Opts.unit        = "ops";
    int8Opts.dims        = {{Dim::Dtype, DType::Int8}};
    test.skip(idOf(int8Opts.dims), ResultStatus::Unsupported,
              "BNNS exposes no int8 GEMM (quantized inference layers only)", int8Opts);
  }

  return 0;
}

#endif // ENABLE_CPU && __APPLE__
