#ifdef ENABLE_ROCM

#include "rocm_peak.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <cstring>
#include <string>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

#ifdef XPUPEAK_ROCM_HAS_ROCBLAS
#include <rocblas/rocblas.h>
#include <hip/hip_fp16.h>
#include <common/dynlib.h>
#include <common/gemm_proof.h>
#include <memory>

using xpupeak::GemmAnswer; using xpupeak::GemmProbe;

// Optional rocBLAS loader -- rocBLAS is not part of the HIP runtime, so it is
// resolved at run time; if absent the GEMM benchmark is skipped and the rest of
// the ROCm backend still runs.  Function-pointer types come from the header via
// decltype; macros redirect the call sites so the body below is unchanged.
namespace {
struct RocblasApi
{
  void *lib = nullptr;
  decltype(&::rocblas_create_handle)  create_handle = nullptr;
  decltype(&::rocblas_destroy_handle) destroy_handle = nullptr;
  decltype(&::rocblas_set_stream)     set_stream = nullptr;
  decltype(&::rocblas_sgemm)          sgemm = nullptr;
  decltype(&::rocblas_dgemm)          dgemm = nullptr;
  decltype(&::rocblas_gemm_ex)        gemm_ex = nullptr;
  bool load();
};
RocblasApi g_rb;
bool RocblasApi::load()
{
  if (lib)
    return true;
  lib = xpupeak::dynOpen({"librocblas.so", "librocblas.so.4", "librocblas.so.3",
                          "rocblas.dll"});
  if (!lib)
    return false;
  bool ok = true;
#define XPUPEAK_RB_SYM(member, name)                                      \
  member = reinterpret_cast<decltype(member)>(xpupeak::dynSym(lib, name)); \
  ok = ok && (member != nullptr)
  XPUPEAK_RB_SYM(create_handle,  "rocblas_create_handle");
  XPUPEAK_RB_SYM(destroy_handle, "rocblas_destroy_handle");
  XPUPEAK_RB_SYM(set_stream,     "rocblas_set_stream");
  XPUPEAK_RB_SYM(sgemm,          "rocblas_sgemm");
  XPUPEAK_RB_SYM(dgemm,          "rocblas_dgemm");
  XPUPEAK_RB_SYM(gemm_ex,        "rocblas_gemm_ex");
#undef XPUPEAK_RB_SYM
  if (!ok)
  {
    // Forgotten, not unloaded: common/dynlib.h explains why no handle is
    // ever closed.
    lib = nullptr;
  }
  return ok;
}
} // namespace

#define rocblas_create_handle  g_rb.create_handle
#define rocblas_destroy_handle g_rb.destroy_handle
#define rocblas_set_stream     g_rb.set_stream
#define rocblas_sgemm          g_rb.sgemm
#define rocblas_dgemm          g_rb.dgemm
// rocBLAS's header defines rocblas_gemm_ex as a function-like macro; drop it so
// our object-like redirect to the loaded pointer takes over cleanly.
#undef rocblas_gemm_ex
#define rocblas_gemm_ex        g_rb.gemm_ex

namespace {

template <typename Fn>
double timeRocblas(hipStream_t stream, Fn fn, unsigned int n)
{
  hipEvent_t start = nullptr, stop = nullptr;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);

  (void)hipStreamSynchronize(stream);
  (void)hipEventRecord(start, stream);
  for (unsigned int i = 0; i < n; i++)
  {
    if (fn() != rocblas_status_success)
    {
      (void)hipEventDestroy(start);
      (void)hipEventDestroy(stop);
      return -1.0;
    }
  }
  (void)hipEventRecord(stop, stream);
  if (hipEventSynchronize(stop) != hipSuccess)
  {
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    return -1.0;
  }

  float ms = 0.0f;
  (void)hipEventElapsedTime(&ms, start, stop);
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  return (double)ms * 1000.0 / (double)n;
}

} // namespace
#endif

int RocmPeak::runRocblas(RocmDevice &dev, benchmark_config_t &)
{


  // One row per data type, its coordinates and, where its answer shows it, its
  // accumulator (common/gemm_proof.h).
  const Dims fp32Dims = {{Dim::Dtype, DType::Fp32}};
  const Dims fp64Dims = {{Dim::Dtype, DType::Fp64}};
  const Dims fp16Dims = {{Dim::Dtype, DType::Fp16}};
  const Dims bf16Dims = {{Dim::Dtype, DType::Bf16}};
  const Dims int8Dims = {{Dim::Dtype, DType::Int8}};
  // Its id is its data type (`bf16`), and its accumulator where that is not the
  // usual one (`fp16 acc_fp16`).
  auto rowId = [&](const Dims &dims)
  { return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc}, openFamily()); };

  logger::TestSpec spec{"flops",
                        "Peak GEMM rate through AMD's rocBLAS library, on a large square "
                        "problem.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "rocBLAS";
  spec.dims = {{Dim::Impl, dim::Impl::Rocblas}};
  auto test = currentDeviceScope->beginTest(spec);

  // A row's description, dims and unit, on every emit and skip path below.
  // `claim` is what its answer showed (GemmAnswer::claim); a row that has none
  // claims its operands alone.  The note stands beside a refusal too, so it says
  // nothing of what the kernel did.
  auto rowOpts = [&](DType type, const Dims &dims, const std::string &claim = std::string()) {
    logger::EmitOptions o;
    o.description = (claim.empty() ? std::string(xpupeak::toString(type)) + " operands" : claim) + ".";
    if (type == DType::Fp64)
      o.description += "  Consumer GPUs run it at a small fraction of their fp32 rate.";
    o.dims = dims;
    if (type == DType::Int8)
      o.unit = "ops";
    return o;
  };
  auto skipRow = [&](DType type, const Dims &dims, ResultStatus status, const std::string &why) {
    test.skip(rowId(dims), status, why, rowOpts(type, dims));
  };
  auto skipPhase = [&](ResultStatus status, const char *msg) {
    skipRow(DType::Fp32, fp32Dims, status, msg);
    skipRow(DType::Fp64, fp64Dims, status, msg);
    skipRow(DType::Fp16, fp16Dims, status, msg);
    skipRow(DType::Bf16, bf16Dims, status, msg);
    skipRow(DType::Int8, int8Dims, status, msg);
  };

#ifndef XPUPEAK_ROCM_HAS_ROCBLAS
  skipPhase(ResultStatus::Unsupported, "rocBLAS not found at configure time");
  return 0;
#else
  const uint32_t D = xpupeak::gemmDim(dev.info.numCUs, 128, dev.info.totalGlobalMem);
  const rocblas_int M = (rocblas_int)D;
  const rocblas_int N = (rocblas_int)D;
  const rocblas_int K = (rocblas_int)D;
  const double flops = 2.0 * (double)M * (double)N * (double)K;

  const size_t aBytes = (size_t)M * K * sizeof(double);
  const size_t bBytes = (size_t)K * N * sizeof(double);
  const size_t cBytes = (size_t)M * N * sizeof(double);

  // rocBLAS is an optional runtime dependency (not part of the HIP runtime).
  if (!g_rb.load())
  {
    skipPhase(ResultStatus::Unsupported, "rocBLAS library not found; GEMM skipped");
    return 0;
  }

  void *dA = nullptr, *dB = nullptr, *dC = nullptr;
  if (hipMalloc(&dA, aBytes) != hipSuccess ||
      hipMalloc(&dB, bBytes) != hipSuccess ||
      hipMalloc(&dC, cBytes) != hipSuccess)
  {
    skipPhase(ResultStatus::Error, "Failed to allocate GEMM buffers");
    if (dA) (void)hipFree(dA);
    if (dB) (void)hipFree(dB);
    if (dC) (void)hipFree(dC);
    return -1;
  }

  // Every row is timed on this fill; a row's check, which puts its own operands
  // there, puts it back.
  auto fillOperands = [&] {
    (void)hipMemsetAsync(dA, 0x3f, aBytes, dev.stream);
    (void)hipMemsetAsync(dB, 0x3f, bBytes, dev.stream);
  };
  fillOperands();
  (void)hipMemsetAsync(dC, 0, cBytes, dev.stream);

  rocblas_handle handle = nullptr;
  if (rocblas_create_handle(&handle) != rocblas_status_success)
  {
    skipPhase(ResultStatus::Error, "rocblas_create_handle failed");
    (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC);
    return -1;
  }
  (void)rocblas_set_stream(handle, dev.stream);

  // Run `gemmFn` once on the operands of the row's probe.  They are the row's
  // own size and go in the row's own buffers, so the device holds nothing more
  // for it; the host holds one buffer, for A, B and the product in turn.
  auto checkAnswer = [&](DType type, const Dims &dims, auto gemmFn) -> GemmAnswer {
    const GemmProbe probe("rocBLAS", xpupeak::toString(type), dims, M, K, N);
    const DType product = type == DType::Int8 ? DType::Int32 : type;
    std::string why;
    const std::unique_ptr<unsigned char[]> host = probe.hostBuffer(product, why);

    auto ran = [&](hipError_t r) {
      if (r != hipSuccess && why.empty())
        why = std::string("HIP refused it: ") + hipGetErrorString(r);
      return r == hipSuccess;
    };
    // On the gemm's own stream, and waited for: dev.stream is non-blocking, so
    // it does not wait for a copy made outside it, and on CUDA a matmul launched
    // right after one read operands that had not all landed (cuda_blas.cpp).
    auto copy = [&](void *to, const void *from, size_t bytes, hipMemcpyKind way) {
      if (why.empty() && ran(hipMemcpyAsync(to, from, bytes, way, dev.stream)))
        (void)ran(hipStreamSynchronize(dev.stream));
    };
    if (host)
    {
      probe.writeA(host.get(), 1, M);
      copy(dA, host.get(), probe.aBytes(), hipMemcpyHostToDevice);
      probe.writeB(host.get(), K, 1);
      copy(dB, host.get(), probe.bBytes(), hipMemcpyHostToDevice);
    }
    if (why.empty())
    {
      const rocblas_status s = gemmFn();
      if (s != rocblas_status_success)
        why = "rocBLAS refused it with status " + std::to_string((int)s);
      copy(host.get(), dC, probe.productBytes(product), hipMemcpyDeviceToHost);
    }
    const GemmAnswer answer =
        why.empty() ? probe.judge(xpupeak::ProductView::colMajor(host.get(), product, M, N)) : probe.unknown(why);
    answer.log("rocBLAS " + rowId(dims));
    if (host)
      fillOperands();
    return answer;
  };

  // Time one row's gemm, then look at its answer: rocBLAS has one kernel for a
  // call, so a refused answer leaves no other to time.
  auto runRow = [&](DType type, const Dims &dims, auto gemmFn) {
    const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
    double probeUs = timeRocblas(dev.stream, gemmFn, warm);
    if (probeUs <= 0.0)
    {
      skipRow(type, dims, ResultStatus::Error, "timing probe failed");
      return;
    }
    unsigned int iters = pickIters(probeUs, 5000000u,
                                   forceIters ? specifiedIters : 0);
    double meanUs = timeRocblas(dev.stream, gemmFn, iters);
    if (meanUs <= 0.0)
    {
      skipRow(type, dims, ResultStatus::Error, "rocBLAS GEMM failed");
      return;
    }
    const GemmAnswer answer = checkAnswer(type, dims, gemmFn);
    if (answer.refusal.empty())
      test.emit(rowId(answer.dims), (float)(flops * 1.0e6 / meanUs),
                rowOpts(type, answer.dims, answer.claim));
    else
      skipRow(type, dims, ResultStatus::Unsupported, answer.refusal);
  };

  {
    const float alpha32 = 1.0f, beta32 = 0.0f;
    runRow(DType::Fp32, fp32Dims, [&]() {
      return rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                           M, N, K, &alpha32,
                           (const float *)dA, M,
                           (const float *)dB, K,
                           &beta32,
                           (float *)dC, M);
    });

    const double alpha64 = 1.0, beta64 = 0.0;
    runRow(DType::Fp64, fp64Dims, [&]() {
      return rocblas_dgemm(handle, rocblas_operation_none, rocblas_operation_none,
                           M, N, K, &alpha64,
                           (const double *)dA, M,
                           (const double *)dB, K,
                           &beta64,
                           (double *)dC, M);
    });

    // fp16/bf16 both use gemm_ex with f32 *accumulate* (HPA). The native-format
    // accumulate (rocblas_hgemm etc.) does not map to the fast 16-bit x 16-bit
    // -> fp32 MFMA path and tops out far below peak; f32-compute reaches it.
    const float alphaf = 1.0f, betaf = 0.0f;
    if (dev.info.fp16Supported)
    {
      runRow(DType::Fp16, fp16Dims, [&]() {
        return rocblas_gemm_ex(handle, rocblas_operation_none, rocblas_operation_none,
                               M, N, K, &alphaf,
                               dA, rocblas_datatype_f16_r, M,
                               dB, rocblas_datatype_f16_r, K,
                               &betaf,
                               dC, rocblas_datatype_f16_r, M,
                               dC, rocblas_datatype_f16_r, M,
                               rocblas_datatype_f32_r,
                               rocblas_gemm_algo_standard, 0, 0);
      });
    }
    else
    {
      skipRow(DType::Fp16, fp16Dims, ResultStatus::Unsupported, "fp16 not supported by this ROCm device");
    }

    if (dev.info.bf16Supported)
    {
      runRow(DType::Bf16, bf16Dims, [&]() {
        return rocblas_gemm_ex(handle, rocblas_operation_none, rocblas_operation_none,
                               M, N, K, &alphaf,
                               dA, rocblas_datatype_bf16_r, M,
                               dB, rocblas_datatype_bf16_r, K,
                               &betaf,
                               dC, rocblas_datatype_bf16_r, M,
                               dC, rocblas_datatype_bf16_r, M,
                               rocblas_datatype_f32_r,
                               rocblas_gemm_algo_standard, 0, 0);
      });
    }
    else
    {
      skipRow(DType::Bf16, bf16Dims, ResultStatus::Unsupported, "bf16 not supported by this ROCm device");
    }
  }
  {
    // int8 x int8 -> int32 via gemm_ex (i8 in, i32 out + compute). No device-info
    // flag tracks int8 GEMM support, so we attempt it and let rocBLAS decide.
    // i8 GEMM wants K a multiple of 4; gemmDim()'s multiple of 256 satisfies
    // it.
    const int32_t alphaI = 1, betaI = 0;
    auto int8Gemm = [&]() {
      return rocblas_gemm_ex(handle, rocblas_operation_none, rocblas_operation_none,
                             M, N, K, &alphaI,
                             dA, rocblas_datatype_i8_r, M,
                             dB, rocblas_datatype_i8_r, K,
                             &betaI,
                             dC, rocblas_datatype_i32_r, M,
                             dC, rocblas_datatype_i32_r, M,
                             rocblas_datatype_i32_r,
                             rocblas_gemm_algo_standard, 0, 0);
    };
    // The launch status is returned synchronously, so an unsupported type combo
    // (rocblas_status_not_implemented) is distinguishable from a runtime error
    // here -- report it as Unsupported rather than Error.
    if (int8Gemm() != rocblas_status_success)
      skipRow(DType::Int8, int8Dims, ResultStatus::Unsupported,
              std::string("int8 GEMM not supported on ") + dev.info.archName);
    else
      runRow(DType::Int8, int8Dims, int8Gemm);
  }

  (void)rocblas_destroy_handle(handle);
  (void)hipFree(dA);
  (void)hipFree(dB);
  (void)hipFree(dC);
  return 0;
#endif
}

#endif // ENABLE_ROCM