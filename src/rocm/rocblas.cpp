#ifdef ENABLE_ROCM

#include <rocm/rocm_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <cstring>
#include <string>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

#ifdef XPUPEAK_ROCM_HAS_ROCBLAS
#include <rocblas/rocblas.h>
#include <hip/hip_fp16.h>
#include <common/dynlib.h>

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
#endif

namespace {

uint32_t pickRocblasGemmDim(const rocm_device_info_t &info)
{
  uint32_t cus = (uint32_t)(info.numCUs > 0 ? info.numCUs : 16);
  uint64_t D = 2048 + (uint64_t)cus * 128;
  D = (D + 255) & ~uint64_t(255);
  if (D < 2048)  D = 2048;
  if (D > 16384) D = 16384;

  uint64_t budget = info.totalGlobalMem ? info.totalGlobalMem / 4 : ((uint64_t)4 << 30);
  while (D > 1024 && 3ULL * D * D * 8 > budget)
    D /= 2;
  return (uint32_t)D;
}

#ifdef XPUPEAK_ROCM_HAS_ROCBLAS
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
#endif

} // namespace

int RocmPeak::runRocblas(RocmDevice &dev, benchmark_config_t &)
{


  // One note per dtype row, shared by every emit and skip path below.
  const char *fp32Note = "fp32 inputs and accumulator.";
  const char *fp64Note = "fp64 inputs and accumulator.  Consumer GPUs run it at a "
                         "small fraction of their fp32 rate.";
  const char *fp16Note = "fp16 inputs, fp32 accumulator.";
  const char *bf16Note = "bf16 inputs, fp32 accumulator.";
  const char *int8Note = "int8 inputs, int32 accumulator.";
  // And its coordinates.  fp16 and bf16 compute in fp32 (rocblas_datatype_f32_r
  // below), the usual accumulator, so they say none.
  const Dims fp32Dims = {{Dim::Dtype, DType::Fp32}};
  const Dims fp64Dims = {{Dim::Dtype, DType::Fp64}};
  const Dims fp16Dims = {{Dim::Dtype, DType::Fp16}};
  const Dims bf16Dims = {{Dim::Dtype, DType::Bf16}};
  const Dims int8Dims = {{Dim::Dtype, DType::Int8}};
  // Each row's id is its data type (`bf16`).
  const std::string fp32Id = xpupeak::readingId(fp32Dims, {Dim::Dtype, Dim::Acc});
  const std::string fp64Id = xpupeak::readingId(fp64Dims, {Dim::Dtype, Dim::Acc});
  const std::string fp16Id = xpupeak::readingId(fp16Dims, {Dim::Dtype, Dim::Acc});
  const std::string bf16Id = xpupeak::readingId(bf16Dims, {Dim::Dtype, Dim::Acc});
  const std::string int8Id = xpupeak::readingId(int8Dims, {Dim::Dtype, Dim::Acc});

  logger::TestSpec spec{"flops",
                        "Peak GEMM rate through AMD's rocBLAS library, on a large square "
                        "problem.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "rocBLAS";
  spec.dims = {{Dim::Impl, dim::Impl::Rocblas}};
  auto test = currentDeviceScope->beginTest(spec);

  auto blasOpts = [&](const char *note, const Dims &dims) {
    logger::EmitOptions o;
    if (note) o.description = note;
    o.dims = dims;
    return o;
  };
  auto intOpts = [&](const char *note, const Dims &dims) {
    logger::EmitOptions o = blasOpts(note, dims);
    o.unit = "ops";
    return o;
  };

#ifndef XPUPEAK_ROCM_HAS_ROCBLAS
  test.skip(fp32Id, ResultStatus::Unsupported, "rocBLAS not found at configure time",
            blasOpts(fp32Note, fp32Dims));
  test.skip(fp64Id, ResultStatus::Unsupported, "rocBLAS not found at configure time",
            blasOpts(fp64Note, fp64Dims));
  test.skip(fp16Id, ResultStatus::Unsupported, "rocBLAS not found at configure time",
            blasOpts(fp16Note, fp16Dims));
  test.skip(bf16Id, ResultStatus::Unsupported, "rocBLAS not found at configure time",
            blasOpts(bf16Note, bf16Dims));
  test.skip(int8Id, ResultStatus::Unsupported, "rocBLAS not found at configure time",
            intOpts(int8Note, int8Dims));
  return 0;
#else
  const uint32_t D = pickRocblasGemmDim(dev.info);
  const rocblas_int M = (rocblas_int)D;
  const rocblas_int N = (rocblas_int)D;
  const rocblas_int K = (rocblas_int)D;
  const double flops = 2.0 * (double)M * (double)N * (double)K;

  const size_t aBytes = (size_t)M * K * sizeof(double);
  const size_t bBytes = (size_t)K * N * sizeof(double);
  const size_t cBytes = (size_t)M * N * sizeof(double);

  auto skipPhase = [&](ResultStatus status, const char *msg) {
    test.skip(fp32Id, status, msg, blasOpts(fp32Note, fp32Dims));
    test.skip(fp64Id, status, msg, blasOpts(fp64Note, fp64Dims));
    test.skip(fp16Id, status, msg, blasOpts(fp16Note, fp16Dims));
    test.skip(bf16Id, status, msg, blasOpts(bf16Note, bf16Dims));
    test.skip(int8Id, status, msg, intOpts(int8Note, int8Dims));
  };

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

  (void)hipMemset(dA, 0x3f, aBytes);
  (void)hipMemset(dB, 0x3f, bBytes);
  (void)hipMemset(dC, 0, cBytes);

  rocblas_handle handle = nullptr;
  if (rocblas_create_handle(&handle) != rocblas_status_success)
  {
    skipPhase(ResultStatus::Error, "rocblas_create_handle failed");
    (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC);
    return -1;
  }
  (void)rocblas_set_stream(handle, dev.stream);

  auto runTimed = [&](const std::string &label, const char *note, const Dims &dims, auto gemmFn) {
    const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
    double probeUs = timeRocblas(dev.stream, gemmFn, warm);
    if (probeUs <= 0.0)
    {
      test.skip(label, ResultStatus::Error, "timing probe failed", blasOpts(note, dims));
      return;
    }
    unsigned int iters = pickIters(probeUs, 5000000u,
                                   forceIters ? specifiedIters : 0);
    double meanUs = timeRocblas(dev.stream, gemmFn, iters);
    if (meanUs <= 0.0)
    {
      test.skip(label, ResultStatus::Error, "rocBLAS GEMM failed", blasOpts(note, dims));
      return;
    }
    test.emit(label, (float)(flops * 1.0e6 / meanUs), blasOpts(note, dims));
  };

  {
    const float alpha32 = 1.0f, beta32 = 0.0f;
    runTimed(fp32Id, fp32Note, fp32Dims, [&]() {
      return rocblas_sgemm(handle, rocblas_operation_none, rocblas_operation_none,
                           M, N, K, &alpha32,
                           (const float *)dA, M,
                           (const float *)dB, K,
                           &beta32,
                           (float *)dC, M);
    });

    const double alpha64 = 1.0, beta64 = 0.0;
    runTimed(fp64Id, fp64Note, fp64Dims, [&]() {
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
      runTimed(fp16Id, fp16Note, fp16Dims, [&]() {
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
      test.skip(fp16Id, ResultStatus::Unsupported, "fp16 not supported by this ROCm device",
                blasOpts(fp16Note, fp16Dims));
    }

    if (dev.info.bf16Supported)
    {
      runTimed(bf16Id, bf16Note, bf16Dims, [&]() {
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
      test.skip(bf16Id, ResultStatus::Unsupported, "bf16 not supported by this ROCm device",
                blasOpts(bf16Note, bf16Dims));
    }
  }
  {
    // int8 x int8 -> int32 via gemm_ex (i8 in, i32 out + compute). No device-info
    // flag tracks int8 GEMM support, so we attempt it and let rocBLAS decide.
    // i8 GEMM wants K a multiple of 4; the 256-aligned dim from
    // pickRocblasGemmDim satisfies it.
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
    auto int8Wrapper = [&](const std::string &label, const char *note, const Dims &dims, auto fn) {
      const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
      double probeUs = timeRocblas(dev.stream, fn, warm);
      if (probeUs <= 0.0)
      {
        test.skip(label, ResultStatus::Error, "timing probe failed", intOpts(note, dims));
        return;
      }
      unsigned int iters = pickIters(probeUs, 5000000u,
                                     forceIters ? specifiedIters : 0);
      double meanUs = timeRocblas(dev.stream, fn, iters);
      if (meanUs <= 0.0)
      {
        test.skip(label, ResultStatus::Error, "rocBLAS GEMM failed", intOpts(note, dims));
        return;
      }
      test.emit(label, (float)(flops * 1.0e6 / meanUs), intOpts(note, dims));
    };
    if (int8Gemm() != rocblas_status_success)
      test.skip(int8Id, ResultStatus::Unsupported,
                std::string("int8 GEMM not supported on ") + dev.info.archName, intOpts(int8Note,
                            int8Dims));
    else
      int8Wrapper(int8Id, int8Note, int8Dims, int8Gemm);
  }

  (void)rocblas_destroy_handle(handle);
  (void)hipFree(dA);
  (void)hipFree(dB);
  (void)hipFree(dC);
  return 0;
#endif
}

#endif // ENABLE_ROCM