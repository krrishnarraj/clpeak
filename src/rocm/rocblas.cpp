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
#include <common/arith_proof.h>
#include <common/dynlib.h>
#include <common/host_resources.h>
#include <algorithm>
#include <memory>
#include <new>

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

// What a row may say once its answer was looked at.
struct Answer
{
  std::string claim;   // its description's first sentence
  std::string refusal; // why it is not published; empty where it is
  std::string summary; // for the log
  bool known = false;  // whether the probe could tell
  Dims dims;           // the row's, `acc` as the answer shows it
};

// The check a row's data type calls for (common/arith_proof.h).  rocBLAS picks
// the kernel, so what a row claims is read from the product of operands that
// other arithmetic gets wrong:
//   fp32, fp64   whether the operands kept their width, which can refuse it
//   int8         whether the sum is the exact integer one, which must be shown:
//                a check that could not be made refuses the row too
//   fp16, bf16   what type the products were added up in, which names `acc` and
//                the row's text, and refuses nothing
class RowProbe
{
public:
  RowProbe(DType type, const Dims &dims, int64_t m, int64_t k, int64_t n)
      : type_(type), dims_(dims), m_(m), k_(k), n_(n)
  {
    if (type == DType::Int8)
    {
      xpupeak::ExactSumSpec s;
      s.rows = m, s.depth = k, s.cols = n;
      sum_.reset(new xpupeak::ExactSumProbe(s));
    }
    else if (type == DType::Fp32 || type == DType::Fp64)
    {
      xpupeak::WidthSpec s;
      s.type = type, s.rows = m, s.depth = k, s.cols = n;
      width_.reset(new xpupeak::OperandWidthProbe(s));
    }
    else
    {
      xpupeak::AbsorbSpec s;
      s.act = s.weight = type, s.rows = m, s.depth = k, s.cols = n;
      total_.reset(new xpupeak::AbsorbProbe(s));
    }
  }

  const std::string &invalid() const
  {
    return sum_ ? sum_->invalid() : width_ ? width_->invalid() : total_->invalid();
  }

  // The operands, column-major and not transposed: A is M x K, B is K x N, and
  // the product, in the type below, M x N.
  size_t aBytes() const { return xpupeak::proofBytes(type_, (uint64_t)m_ * (uint64_t)k_); }
  size_t bBytes() const { return xpupeak::proofBytes(type_, (uint64_t)k_ * (uint64_t)n_); }
  size_t productBytes() const { return xpupeak::proofBytes(product(), (uint64_t)m_ * (uint64_t)n_); }
  void writeA(void *dst) const
  {
    if (sum_)
      sum_->writeA(dst, type_, 1, (size_t)m_);
    else if (width_)
      width_->writeA(dst, 1, (size_t)m_);
    else
      total_->writeA(dst, type_, 1, (size_t)m_);
  }
  void writeB(void *dst) const
  {
    if (sum_)
      sum_->writeB(dst, type_, (size_t)k_, 1);
    else if (width_)
      width_->writeB(dst, (size_t)k_, 1);
    else
      total_->writeB(dst, type_, (size_t)k_, 1);
  }

  Answer judge(const void *c) const
  {
    const auto view = xpupeak::ProductView::colMajor(c, product(), m_, n_);
    return sum_ ? read(sum_->judge(view)) : width_ ? read(width_->judge(view)) : read(total_->judge(view));
  }
  // For a probe that did not run.
  Answer unknown(const std::string &why) const
  {
    return total_ ? read(xpupeak::unknownTotal(why))
                  : read(xpupeak::unproven(sum_ ? xpupeak::Probe::ExactSum : xpupeak::Probe::OperandWidth, why));
  }

private:
  DType product() const { return sum_ ? DType::Int32 : type_; }

  Answer read(const xpupeak::ArithProof &p) const
  {
    const std::string name = xpupeak::toString(type_);
    Answer a;
    a.dims = dims_;
    a.refusal = sum_ ? xpupeak::unprovenReason(p, "rocBLAS's", name) : xpupeak::refutedReason(p, "rocBLAS's", name);
    a.summary = xpupeak::proofSummary(p);
    a.known = p.proven() || p.refuted();
    a.claim = name + " operands";
    // A total that lost 2^-20 beside 1 would have failed fp32's check, and
    // 2^-40 fp64's, so theirs is as wide as the operands.  An int8 sum that is
    // proven is one an fp32 total cannot hold.
    if (p.proven())
      a.claim += sum_ ? ", int32 accumulator" : " and accumulator";
    return a;
  }
  Answer read(const xpupeak::TotalProof &t) const
  {
    Answer a;
    a.dims = dims_;
    a.summary = xpupeak::proofSummary(t);
    a.known = t.total != xpupeak::Total::Unknown;
    a.claim = xpupeak::totalClause(t, xpupeak::toString(type_));
    if (a.known)
      a.dims.set({Dim::Acc, xpupeak::totalAcc(t, type_)});
    return a;
  }

  DType type_;
  Dims dims_;
  int64_t m_, k_, n_;
  // One of the three.
  std::unique_ptr<xpupeak::OperandWidthProbe> width_;
  std::unique_ptr<xpupeak::AbsorbProbe> total_;
  std::unique_ptr<xpupeak::ExactSumProbe> sum_;
};
#endif

} // namespace

int RocmPeak::runRocblas(RocmDevice &dev, benchmark_config_t &)
{


  // One row per data type, its coordinates and, where its answer shows it, its
  // accumulator (RowProbe).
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
  // `claim` is what its answer showed (Answer::claim); a row that has none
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
  const uint32_t D = pickRocblasGemmDim(dev.info);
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
  auto checkAnswer = [&](const RowProbe &probe, const std::string &label, auto gemmFn) -> Answer {
    const size_t hostBytes = std::max({probe.aBytes(), probe.bBytes(), probe.productBytes()});
    std::unique_ptr<unsigned char[]> host;
    std::string why = probe.invalid();
    if (why.empty() && hostBytes <= xpupeak::memoryBudget(2ULL << 30))
      host.reset(new (std::nothrow) unsigned char[hostBytes]);
    if (why.empty() && !host)
      why = "the host has no room for its operands";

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
    const bool touched = why.empty();
    if (touched)
    {
      probe.writeA(host.get());
      copy(dA, host.get(), probe.aBytes(), hipMemcpyHostToDevice);
      probe.writeB(host.get());
      copy(dB, host.get(), probe.bBytes(), hipMemcpyHostToDevice);
    }
    if (why.empty())
    {
      const rocblas_status s = gemmFn();
      if (s != rocblas_status_success)
        why = "rocBLAS refused it with status " + std::to_string((int)s);
      copy(host.get(), dC, probe.productBytes(), hipMemcpyDeviceToHost);
    }
    const Answer answer = why.empty() ? probe.judge(host.get()) : probe.unknown(why);
    if (answer.known && answer.refusal.empty())
      XPUPEAK_VLOG("rocBLAS %s: %s\n", label.c_str(), answer.summary.c_str());
    else
      XPUPEAK_LOG(Info, "rocBLAS %s: %s", label.c_str(), answer.summary.c_str());
    if (touched)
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
    const Answer answer = checkAnswer(RowProbe(type, dims, M, K, N), rowId(dims), gemmFn);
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