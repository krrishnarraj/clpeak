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
//   * BNNS matmul: fp16 / bf16 via the direct BNNSMatMul call, whose fp16
//     keeps its sums in fp32 (an M1 Pro answers within 300 ppm).
//   * BNNS int8: BNNSMatMul refuses it, so it goes through the fully connected
//     layer, int8 x int8 into int32 -- the same product, its weights the
//     transposed operand.  On an M1 Pro that runs AMX's integer instruction
//     (matint).  BNNSGraph takes int8 operands too, between dequantize and
//     quantize, but widens them: the multiply is the fp16 row's own matfp
//     loop, a tenth of its codes are off by one, and its 3.8 "TOPS" would be
//     fp16's rate under int8's name.  So it has no int8 row.
//   * BNNSGraph matmul: the API that replaces BNNSMatMul (macOS 15 / iOS 18),
//     and the fp16 path Core ML's CPU unit runs.  Its fp16 keeps its sums in
//     fp16 (about 10000 ppm), and runs at over twice the direct call's rate:
//     2.1 against 5.2 TFLOPS on an M1 Pro.  Two accumulators are two
//     measurements, so the rows stand side by side (`fp16`, `fp16 acc_fp16`)
//     and do not race.
//
// Accelerate threads internally -- all but the fully connected layer, which
// bnnsInt8() drives from several threads -- so these are single rows (no ST/MT
// split): the number is the library/coprocessor peak, not a per-core figure.
// bf16 note: on cores without hardware bf16 (M1) the library emulates and
// the row lands *below* the NEON fp32 rows -- honest, and it shows exactly
// what the API delivers on that part.

#include "cpu_peak.h"
#include <common/common.h>
#include "compute_common.h"

#include <common/answer_check.h>
#include <common/float_formats.h>

#include <Accelerate/Accelerate.h>
#include <Availability.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <unistd.h>
#include <vector>

// BNNSGraph is in the SDK from macOS 15 / iOS 18.
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
#define XPUPEAK_HAVE_BNNSGRAPH 1
#endif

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

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// The rate of an N x N int8 matmul through BNNS's fully connected layer, 0
// when it did not run as integers (`error` says why).  The layer runs a batch
// on the thread that calls it, whatever n_threads says, and one thread keeps
// one AMX unit busy; there is one per cluster, so the rows are split over a
// few callers and the best count is taken (M1 Pro, two performance clusters:
// 1.4 TOPS from one, 2.8 from two, 2.9 from four, 2.6 from ten).
double bnnsInt8(uint64_t n, CpuThreadPool &pool, std::string &error)
{
  std::vector<int8_t> x(n * n), w(n * n);
  std::vector<int32_t> z(n * n, 0);
  for (uint64_t i = 0; i < n * n; i++)
  {
    x[i] = (int8_t)((int)((i * 7919) % 255) - 127);
    w[i] = (int8_t)((int)((i * 104729) % 251) - 125);
  }

  auto vec = [&](BNNSDataType t) {
    BNNSNDArrayDescriptor d;
    std::memset(&d, 0, sizeof(d));
    d.layout     = BNNSDataLayoutVector;
    d.size[0]    = n;
    d.data_type  = t;
    d.data_scale = 1.0f;
    return d;
  };
  BNNSLayerParametersFullyConnected params;
  std::memset(&params, 0, sizeof(params));
  params.i_desc = vec(BNNSDataTypeInt8);
  params.o_desc = vec(BNNSDataTypeInt32);
  params.w_desc = vec(BNNSDataTypeInt8);
  params.w_desc.layout  = BNNSDataLayoutRowMajorMatrix;
  params.w_desc.size[1] = n;
  params.w_desc.data    = w.data();
  params.activation.function = BNNSActivationFunctionIdentity;
  BNNSFilterParameters fp;
  std::memset(&fp, 0, sizeof(fp));
  fp.n_threads = 1;
  BNNSFilter layer = BNNSFilterCreateLayerFullyConnected(&params, &fp);
  if (!layer)
  {
    error = "BNNS takes no int8 fully connected layer on this machine";
    return 0.0;
  }

  double best = 0.0;
  std::atomic<int> failed{0};
  for (int callers = 1; callers <= pool.maxThreads(); callers *= 2)
  {
    const std::function<void(int)> body = [&](int t) {
      const uint64_t lo = n * t / callers, hi = n * (t + 1) / callers;
      if (BNNSFilterApplyBatch(layer, hi - lo, x.data() + lo * n, n, z.data() + lo * n, n) != 0)
        failed = 1;
    };
    const double rate = bestFlops(n, [&] { pool.run(callers, body); });
    XPUPEAK_VLOG("  [accelerate] bnns int8 N=%llu, %d callers: %.1f OPS\n",
                 (unsigned long long)n, callers, rate);
    best = std::max(best, rate);
  }
  BNNSFilterDestroy(layer);
  if (failed)
  {
    error = "BNNS did not run an int8 fully connected layer";
    return 0.0;
  }

  // An int32 sum is exact, so one element that is off was not added up as
  // integers (the operands are full-range, past what fp16 holds).
  for (uint64_t s = 0; s < 256; s++)
  {
    const uint64_t i = (s * 7907) % n, j = (s * 6101) % n;
    int32_t sum = 0;
    for (uint64_t k = 0; k < n; k++)
      sum += (int32_t)x[i * n + k] * (int32_t)w[j * n + k];
    if (sum != z[i * n + j])
    {
      error = "BNNS's int8 answer is not the exact integer sum, so it was not multiplied as integers";
      return 0.0;
    }
  }
  return best;
}
#pragma clang diagnostic pop

#ifdef XPUPEAK_HAVE_BNNSGRAPH

#define XPUPEAK_BNNSGRAPH_API API_AVAILABLE(macos(15.0), ios(18.0))

// An fp16 answer whose relative RMS error is past this kept its sums in fp16.
// The line sits between the two accumulators: rounding an exact sum to fp16
// once costs about 300 ppm at any size, and running the sum in fp16 cost
// 4400 ppm at N=512, growing with N to 22000 at N=4096 (M1 Pro).
constexpr double kFp16SumPpm = 1200.0;

// The compiler's and the executor's complaints, kept for the skip reason.
XPUPEAK_BNNSGRAPH_API
void bnnsGraphMessage(BNNSGraphMessageLevel level, const char *msg, const char *,
                      bnns_user_message_data_t *user)
{
  XPUPEAK_VLOG("  [bnnsgraph] %s\n", msg);
  if (level == BNNSGraphMessageLevelError && user && user->data)
    *static_cast<std::string *>(user->data) = msg;
}

// Compile an N x N fp16 matmul of two runtime operands.  BNNSGraph reads a
// compiled Core ML model, which is a directory holding its program as text
// (MIL); with no constant weights that text is the whole model, so it is
// written out, compiled (a few ms, into memory) and deleted here.  The text is
// the first MIL version, whose scalars are spelled `tensor<bool, []>`: the
// parser refuses the newer spelling under `program(1.0)`.
XPUPEAK_BNNSGRAPH_API
bnns_graph_t compileFp16Matmul(uint64_t n, std::string &error)
{
  bnns_graph_t graph{};
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path dir = fs::temp_directory_path(ec) /
                       ("xpupeak-bnns-" + std::to_string((int)getpid()) + ".mlmodelc");
  if (!ec)
    fs::create_directories(dir, ec);
  std::FILE *f = ec ? nullptr : std::fopen((dir / "model.mil").c_str(), "w");
  if (!f)
  {
    error = "cannot write a temporary model";
    return graph;
  }
  const std::string t = "tensor<fp16, [" + std::to_string(n) + ", " + std::to_string(n) + "]>";
  const std::string mil =
      "program(1.0)\n{\n"
      "  func main<ios16>(" + t + " x, " + t + " y) {\n"
      "    tensor<bool, []> no = const()[name = tensor<string, []>(\"no\"), "
      "val = tensor<bool, []>(false)];\n"
      "    " + t + " z = matmul(transpose_x = no, transpose_y = no, x = x, y = y)"
      "[name = tensor<string, []>(\"z\")];\n"
      "  } -> (z);\n}\n";
  const bool written = std::fwrite(mil.data(), 1, mil.size(), f) == mil.size();
  if (std::fclose(f) == 0 && written)
  {
    bnns_graph_compile_options_t opts = BNNSGraphCompileOptionsMakeDefault();
    bnns_user_message_data_t user{sizeof(error), &error};
    BNNSGraphCompileOptionsSetMessageLogCallback(opts, bnnsGraphMessage, &user);
    graph = BNNSGraphCompileFromFile(dir.c_str(), nullptr, opts);
    BNNSGraphCompileOptionsDestroy(opts);
    if (!graph.data && error.empty())
      error = "BNNSGraph did not compile an fp16 matmul";
  }
  else
    error = "cannot write a temporary model";
  fs::remove_all(dir, ec);
  return graph;
}

// The rate of an N x N fp16 matmul, 0 when it did not run (`error` says why),
// and its answer measured into `check`.
XPUPEAK_BNNSGRAPH_API
double bnnsGraphFp16(uint64_t n, xpupeak::AnswerCheck &check, std::string &error)
{
  bnns_graph_t graph = compileFp16Matmul(n, error);
  if (!graph.data)
    return 0.0;
  bnns_graph_context_t ctx = BNNSGraphContextMake(graph);
  double flops = 0.0;
  void *work = nullptr;
  const size_t page = (size_t)getpagesize();
  size_t workBytes = ctx.data ? BNNSGraphContextGetWorkspaceSize(ctx, nullptr) : SIZE_MAX;
  if (workBytes != SIZE_MAX)
    workBytes = (std::max<size_t>(workBytes, 1) + page - 1) / page * page;
  if (workBytes == SIZE_MAX || posix_memalign(&work, page, workBytes) != 0)
    error = "BNNSGraph gave no workspace for an fp16 matmul";
  else
  {
    // Few distinct values, both signs: sums that stay small next to their
    // terms' count, which is where an fp16 running sum shows its rounding.
    std::vector<uint16_t> x(n * n), y(n * n), z(n * n, 0);
    for (uint64_t i = 0; i < n * n; i++)
    {
      x[i] = xpupeak::floatToHalf((float)((i * 7919) % 17) / 16.0f - 0.5f);
      y[i] = xpupeak::floatToHalf((float)((i * 104729) % 13) / 12.0f - 0.5f);
    }
    bnns_graph_argument_t args[3] = {};
    auto bind = [&](const char *name, std::vector<uint16_t> &v) {
      const size_t at = BNNSGraphGetArgumentPosition(graph, nullptr, name);
      if (at >= 3)
        return false;
      args[at].data_ptr = v.data();
      args[at].data_ptr_size = v.size() * sizeof(uint16_t);
      return true;
    };
    int rc = BNNSGraphContextSetArgumentType(ctx, BNNSGraphArgumentTypePointer);
    if (rc == 0 && bind("x", x) && bind("y", y) && bind("z", z))
    {
      const double rate = bestFlops(n, [&] {
        rc |= BNNSGraphContextExecute(ctx, nullptr, 3, args, workBytes, (char *)work);
      });
      if (rc == 0)
        flops = rate;
    }
    if (flops <= 0.0)
      error = "BNNSGraph did not run an fp16 matmul";
    else
    {
      // A scattered sample of the answer against a double-precision sum.
      constexpr size_t kSamples = 256;
      float got[kSamples];
      double ref[kSamples];
      for (size_t s = 0; s < kSamples; s++)
      {
        const uint64_t i = (s * 7907) % n, j = (s * 6101) % n;
        double sum = 0.0;
        for (uint64_t k = 0; k < n; k++)
          sum += (double)xpupeak::halfToFloat(x[i * n + k]) *
                 (double)xpupeak::halfToFloat(y[k * n + j]);
        got[s] = xpupeak::halfToFloat(z[i * n + j]);
        ref[s] = sum;
      }
      xpupeak::judgeAnswer(check, got, ref, kSamples,
                           {"BNNSGraph's", "gemm", "the double-precision reference",
                            "the double-precision reference"});
      XPUPEAK_VLOG("  [bnnsgraph] fp16 N=%llu answer: %.0f ppm\n", (unsigned long long)n, check.ppm);
    }
  }
  std::free(work);
  if (ctx.data)
    BNNSGraphContextDestroy(ctx);
  std::free(graph.data);
  return flops;
}

#endif // XPUPEAK_HAVE_BNNSGRAPH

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
         "Matrix-multiply speed through the direct calls of Apple's BNNS library, "
         "in 16-bit floats and 8-bit whole numbers.",
         TestShape::Heterogeneous, "data type", Direction::FromUnit, "BNNS",
         {{Dim::Impl, dim::Impl::Bnns}}});

    const char *fp16Note = "16-bit float inputs, the sums kept in 32 bits.";
    const char *bf16Note = "bfloat16 inputs, the AI-oriented 16-bit format.  On "
                           "chips with no bf16 hardware the library emulates it, "
                           "and the rate falls accordingly.";
    const char *int8Note = "8-bit whole-number inputs, summed in 32-bit whole numbers.";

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

    // In ops, not the test's flops.
    logger::EmitOptions int8Opts;
    int8Opts.description = int8Note;
    int8Opts.unit        = "ops";
    int8Opts.dims        = {{Dim::Dtype, DType::Int8}};
    const std::string int8Id = idOf(int8Opts.dims);
    std::string error;
    const SweepResult int8 = sweep({512, 1024, 2048, 4096}, 2, info.totalMemBytes, "bnns int8",
                                   [&](uint64_t n) { return bnnsInt8(n, *pool, error); });
    if (int8.peakFlops > 0.0)
    {
      int8Opts.dims.set({Dim::ProblemSize, int8.peakN});
      test.emit(int8Id, (float)int8.peakFlops, int8Opts);
    }
    else
      test.skip(int8Id, ResultStatus::Unsupported,
                error.empty() ? "BNNS ran no int8 matmul" : error, int8Opts);
  }

  // ---- BNNSGraph matmul: fp16 ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "16-bit matrix-multiply speed through BNNSGraph, the part of Apple's "
         "BNNS library that Core ML itself runs on the CPU.",
         TestShape::Homogeneous, "", Direction::FromUnit, "BNNSGraph",
         {{Dim::Impl, dim::Impl::Bnns}}});

    const Dims wanted{{Dim::Dtype, DType::Fp16}, {Dim::Acc, DType::Fp16}};
    const char *note = "16-bit float inputs, the sums kept in 16 bits too: faster than "
                       "32-bit sums, and less accurate.";
    auto skip = [&](ResultStatus status, const std::string &why) {
      test.skip(cpuReadingId(*this, wanted, {Dim::Dtype, Dim::Acc}), status, why, note, wanted);
    };

#ifdef XPUPEAK_HAVE_BNNSGRAPH
    if (__builtin_available(macOS 15.0, iOS 18.0, *))
    {
      // 1536 and 3072 too: the peak sits between the powers of two (M1 Pro:
      // 1536 runs a fifth faster than 1024 or 2048).
      std::string error;
      xpupeak::AnswerCheck best, wrong;
      double bestRate = 0.0;
      const SweepResult r = sweep({512, 1024, 1536, 2048, 3072, 4096}, sizeof(uint16_t),
                                  info.totalMemBytes, "bnnsgraph fp16", [&](uint64_t n) {
        xpupeak::AnswerCheck check;
        const double rate = bnnsGraphFp16(n, check, error);
        if (rate > 0.0 && check.wrong())
        {
          wrong = check;
          return 0.0;
        }
        if (rate > bestRate) { bestRate = rate; best = check; }
        return rate;
      });

      if (r.peakFlops > 0.0)
      {
        // Which accumulator ran is the library's choice, so the answer says
        // it: the reading is `fp16 acc_fp16` only where the sums were fp16.
        const bool narrow = best.ppm > kFp16SumPpm;
        Dims d{{Dim::Dtype, DType::Fp16}, {Dim::ProblemSize, r.peakN}};
        if (narrow)
          d.set({Dim::Acc, DType::Fp16});
        test.emit(cpuReadingId(*this, d, {Dim::Dtype, Dim::Acc}), (float)r.peakFlops,
                  narrow ? note : "16-bit float inputs, the sums kept in 32 bits.", d);
      }
      else if (wrong.wrong())
        skip(ResultStatus::Error, wrong.nonFinite
                 ? wrong.error
                 : "BNNSGraph's fp16 answer is wrong (" + std::to_string((long long)wrong.ppm) +
                       " ppm against the double-precision reference)");
      else
        skip(ResultStatus::Error, error.empty() ? "BNNSGraph ran no fp16 matmul" : error);
    }
    else
      skip(ResultStatus::Unsupported, "BNNSGraph needs macOS 15 / iOS 18");
#else
    skip(ResultStatus::Unsupported, "built with an SDK older than macOS 15 / iOS 18, which has no BNNSGraph");
#endif
  }

  return 0;
}

#endif // ENABLE_CPU && __APPLE__
