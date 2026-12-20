#ifdef ENABLE_ROCM

// hipBLASLt-based FP8 GEMM peak benchmark.
//
// rocBLAS (rocblas.cpp) covers fp32/fp64/fp16; FP8 GEMM on MI300 is the domain
// of hipBLASLt, which carries the tuned fp8 (e4m3/e5m2 fnuz) matmul kernels.
// This mirrors the CUDA cuBLASLt runner (cuda_blas.cpp): ask the library for
// its top-K algo candidates, race them, run the fastest over a 5 s budget, then
// look at its answer (RowProbe, below). Transfers are excluded; only the matmul
// window is timed via hipEvents. Result is the "achievable" FP8 GEMM peak that
// sits next to the raw mfma_fp8 microbench (mfma.cpp).

#include "rocm_peak.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <common/dynlib.h>   // must stay at file scope (defines namespace xpupeak)

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

#ifdef XPUPEAK_ROCM_HAS_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#include <common/arith_proof.h>
#include <common/console_mute.h>
#include <common/host_resources.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <vector>
#endif

namespace {

// Same square-GEMM sizing as rocblas.cpp / cuda_blas.cpp: scale with the
// compute budget, clamp to [2048, 16384], 256-aligned, capped to 1/4 VRAM.
uint32_t pickGemmDim(const rocm_device_info_t &info)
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

#ifdef XPUPEAK_ROCM_HAS_HIPBLASLT
// Optional hipBLASLt loader -- not part of the HIP runtime, so it is resolved at
// run time; if absent the FP8 GEMM benchmark is skipped.  Function-pointer types
// come from the header via decltype; macros redirect the call sites unchanged.
struct HipblasLtApi
{
  void *lib = nullptr;
  decltype(&::hipblasLtCreate)                       Create = nullptr;
  decltype(&::hipblasLtDestroy)                      Destroy = nullptr;
  decltype(&::hipblasLtMatmul)                       Matmul = nullptr;
  decltype(&::hipblasLtMatmulAlgoGetHeuristic)       AlgoGetHeuristic = nullptr;
  decltype(&::hipblasLtMatmulDescCreate)             DescCreate = nullptr;
  decltype(&::hipblasLtMatmulDescDestroy)            DescDestroy = nullptr;
  decltype(&::hipblasLtMatmulDescSetAttribute)       DescSetAttribute = nullptr;
  decltype(&::hipblasLtMatmulPreferenceCreate)       PrefCreate = nullptr;
  decltype(&::hipblasLtMatmulPreferenceDestroy)      PrefDestroy = nullptr;
  decltype(&::hipblasLtMatmulPreferenceSetAttribute) PrefSetAttribute = nullptr;
  decltype(&::hipblasLtMatrixLayoutCreate)           LayoutCreate = nullptr;
  decltype(&::hipblasLtMatrixLayoutDestroy)          LayoutDestroy = nullptr;
  bool load();
};
static HipblasLtApi g_hlt;
bool HipblasLtApi::load()
{
  if (lib)
    return true;
  lib = xpupeak::dynOpen({"libhipblaslt.so", "libhipblaslt.so.0", "hipblaslt.dll"});
  if (!lib)
    return false;
  bool ok = true;
#define XPUPEAK_HLT_SYM(member, name)                                     \
  member = reinterpret_cast<decltype(member)>(xpupeak::dynSym(lib, name)); \
  ok = ok && (member != nullptr)
  XPUPEAK_HLT_SYM(Create,           "hipblasLtCreate");
  XPUPEAK_HLT_SYM(Destroy,          "hipblasLtDestroy");
  XPUPEAK_HLT_SYM(Matmul,           "hipblasLtMatmul");
  XPUPEAK_HLT_SYM(AlgoGetHeuristic, "hipblasLtMatmulAlgoGetHeuristic");
  XPUPEAK_HLT_SYM(DescCreate,       "hipblasLtMatmulDescCreate");
  XPUPEAK_HLT_SYM(DescDestroy,      "hipblasLtMatmulDescDestroy");
  XPUPEAK_HLT_SYM(DescSetAttribute, "hipblasLtMatmulDescSetAttribute");
  XPUPEAK_HLT_SYM(PrefCreate,       "hipblasLtMatmulPreferenceCreate");
  XPUPEAK_HLT_SYM(PrefDestroy,      "hipblasLtMatmulPreferenceDestroy");
  XPUPEAK_HLT_SYM(PrefSetAttribute, "hipblasLtMatmulPreferenceSetAttribute");
  XPUPEAK_HLT_SYM(LayoutCreate,     "hipblasLtMatrixLayoutCreate");
  XPUPEAK_HLT_SYM(LayoutDestroy,    "hipblasLtMatrixLayoutDestroy");
#undef XPUPEAK_HLT_SYM
  if (!ok)
  {
    // Forgotten, not unloaded: common/dynlib.h explains why no handle is
    // ever closed.
    lib = nullptr;
  }
  return ok;
}

#define hipblasLtCreate                       g_hlt.Create
#define hipblasLtDestroy                      g_hlt.Destroy
#define hipblasLtMatmul                       g_hlt.Matmul
#define hipblasLtMatmulAlgoGetHeuristic       g_hlt.AlgoGetHeuristic
#define hipblasLtMatmulDescCreate             g_hlt.DescCreate
#define hipblasLtMatmulDescDestroy            g_hlt.DescDestroy
#define hipblasLtMatmulDescSetAttribute       g_hlt.DescSetAttribute
#define hipblasLtMatmulPreferenceCreate       g_hlt.PrefCreate
#define hipblasLtMatmulPreferenceDestroy      g_hlt.PrefDestroy
#define hipblasLtMatmulPreferenceSetAttribute g_hlt.PrefSetAttribute
#define hipblasLtMatrixLayoutCreate           g_hlt.LayoutCreate
#define hipblasLtMatrixLayoutDestroy          g_hlt.LayoutDestroy

// hipBLASLt has no "is this dtype supported on this device?" capability query;
// the only arch-agnostic answer is to ask hipblasLtMatmulAlgoGetHeuristic and
// treat zero algorithms as Unsupported. But the heuristic doesn't conclude
// quietly: on parts without the hardware its Tensile/rocRoller internals print
// per-candidate diagnostics straight to the console while walking instruction
// tables (e.g. FP4 on gfx942: pages of "Warning: Latency not found" and
// rocRoller XCC FatalError lines), bypassing the HIPBLASLT_LOG_* mechanism.
// hipBLASLt is muted through xpupeak::ScopedConsoleMute (common/console_mute.h)
// while querying algorithms: its Tensile/rocRoller internals print
// per-candidate diagnostics straight to the console (e.g. FP4 on gfx942:
// pages of "Warning: Latency not found" and rocRoller XCC FatalError lines),
// bypassing the HIPBLASLT_LOG_* mechanism.  The returned status and algo
// count still tell the truth.

// Run `n` hipblasLtMatmul calls between an event pair; return mean us/iter.
double timeHipblasLt(hipStream_t stream, hipblasLtHandle_t lt,
                     hipblasLtMatmulDesc_t opDesc,
                     const void *alpha, const void *A, hipblasLtMatrixLayout_t Adesc,
                                        const void *B, hipblasLtMatrixLayout_t Bdesc,
                     const void *beta,  const void *C, hipblasLtMatrixLayout_t Cdesc,
                                              void *D, hipblasLtMatrixLayout_t Ddesc,
                     const hipblasLtMatmulAlgo_t *algo,
                     void *workspace, size_t workspaceSize,
                     unsigned int n)
{
  hipEvent_t start = nullptr, stop = nullptr;
  if (hipEventCreate(&start) != hipSuccess || hipEventCreate(&stop) != hipSuccess)
  {
    if (start) (void)hipEventDestroy(start);
    if (stop)  (void)hipEventDestroy(stop);
    return -1.0;
  }

  (void)hipStreamSynchronize(stream);
  (void)hipEventRecord(start, stream);
  for (unsigned int i = 0; i < n; i++)
  {
    if (hipblasLtMatmul(lt, opDesc, alpha, A, Adesc, B, Bdesc,
                        beta, C, Cdesc, D, Ddesc,
                        algo, workspace, workspaceSize, stream) != HIPBLAS_STATUS_SUCCESS)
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

// The type a row's dims name under `key`, or `otherwise` without one.
DType dimType(const Dims &dims, Dim key, DType otherwise)
{
  const DimValue *v = dims.find(xpupeak::toString(key));
  DType t;
  return v && xpupeak::fromString(v->str(), t) ? t : otherwise;
}

// What a row may say once its answer was looked at.
struct Answer
{
  std::string claim;   // its description's first sentence
  std::string summary; // for the log
  bool known = false;  // whether the probe could tell
  Dims dims;           // the row's, `acc` as the answer shows it
};

// hipBLASLt picks the kernel, so what a row says of the type its products were
// added up in is read from a product: that of operands a 16-bit total gets
// wrong (common/arith_proof.h, AbsorbProbe).  It refuses no row: a total that
// is not the one asked for is named by `acc` instead.
class RowProbe
{
public:
  // `operands` is the operands' name in the row's text.  Its types, and so
  // their encodings (FNUZ or OCP), are the ones the row's dims name.
  RowProbe(const Dims &dims, const std::string &operands, int64_t m, int64_t k, int64_t n)
      : dims_(dims), operands_(operands), total_(spec(dims, m, k, n)) {}

  const std::string &invalid() const { return total_.invalid(); }

  // The operands' bytes, and the operands as the TN matmul stores them, K
  // contiguous in both: A as K x M and B as K x N, column-major.
  size_t aBytes() const { return bytes(total_.spec().act, total_.spec().rows); }
  size_t bBytes() const { return bytes(total_.spec().weight, total_.spec().cols); }
  void writeA(void *dst) const { total_.writeA(dst, total_.spec().act, (size_t)total_.spec().depth, 1); }
  void writeB(void *dst) const { total_.writeB(dst, total_.spec().weight, (size_t)total_.spec().depth, 1); }

  // mxfp4's block scales (B's where `ofB`), UE8M0 (an exponent alone, bias
  // 127), one per block of 32 along K and then along the vectors, which is how
  // hipblaslt.h describes them.  No card here has run it: were they laid out
  // another way, the large values would not cancel and the total would read
  // unknown, never narrow.
  std::vector<uint8_t> scales(bool ofB) const
  {
    const int64_t vectors = ofB ? total_.spec().cols : total_.spec().rows;
    const int64_t blocks = total_.spec().depth / total_.blockSize();
    std::vector<uint8_t> s((size_t)(vectors * blocks));
    for (int64_t v = 0; v < vectors; v++)
      for (int64_t b = 0; b < blocks; b++)
        s[(size_t)(v * blocks + b)] =
            (uint8_t)(std::ilogb(ofB ? total_.bScale(v, b) : total_.aScale(b)) + 127);
    return s;
  }

  // The answer in an M x N bf16 product.
  Answer judge(const void *product) const
  {
    return read(total_.judge(xpupeak::ProductView::colMajor(product, DType::Bf16, total_.spec().rows,
                                                            total_.spec().cols)));
  }
  // For a probe that did not run.
  Answer unknown(const std::string &why) const { return read(xpupeak::unknownTotal(why)); }

private:
  static xpupeak::AbsorbSpec spec(const Dims &dims, int64_t m, int64_t k, int64_t n)
  {
    xpupeak::AbsorbSpec s;
    s.act = dimType(dims, Dim::Dtype, DType::Fp8E4m3Fnuz);
    s.weight = dimType(dims, Dim::Weights, s.act);
    s.rows = m, s.depth = k, s.cols = n;
    return s;
  }
  size_t bytes(DType t, int64_t vectors) const
  {
    return xpupeak::proofBytes(t, (uint64_t)vectors * (uint64_t)total_.spec().depth);
  }
  Answer read(const xpupeak::TotalProof &t) const
  {
    Answer a;
    a.dims = dims_;
    a.summary = xpupeak::proofSummary(t);
    a.known = t.total != xpupeak::Total::Unknown;
    a.claim = xpupeak::totalClause(t, operands_);
    if (a.known)
      a.dims.set({Dim::Acc, xpupeak::totalAcc(t, total_.spec().act)});
    return a;
  }

  Dims dims_;
  std::string operands_;
  xpupeak::AbsorbProbe total_;
};
#endif // XPUPEAK_ROCM_HAS_HIPBLASLT

} // namespace

int RocmPeak::runHipblasLt(RocmDevice &dev, benchmark_config_t &)
{
  logger::TestSpec spec{"flops",
                        "Peak fp8 and fp4 GEMM rate through AMD's hipBLASLt library, on a large "
                        "square problem.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "hipBLASLt";
  spec.dims = {{Dim::Impl, dim::Impl::Hipblaslt}};
  // 2: the race used to time each algorithm's first launch, and so its
  // kernel's loading, and could settle on a slower one, as cuBLASLt's did
  // (cuda_blas.cpp).
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // A row's words: its operands' name, which its description opens with, and a
  // sentence to follow what the check found, or "".  The sentence stands
  // beside a skip too, so it says nothing of what the kernel did.
  struct RowText
  {
    const char *operands;
    const char *note;
  };
  const RowText e4m3Text = {"fp8 E4M3 FNUZ", "E4M3 has more precision than E5M2, and less range."};
  // E5M2 x E5M2 is not what runs: B stays E4M3 (see the calls below).
  const RowText e5m2Text = {"fp8 E5M2 x E4M3 FNUZ", ""};
  const RowText mxf4Text = {"block-scaled fp4 E2M1", "Every 32 values share one scale (OCP MX)."};
  // And its coordinates.  The fp8 rows ask for the FNUZ encodings on every
  // arch, so that is what they measure where they run; e5m2's B operand, the
  // weights, stays E4M3.
  const Dims e4m3Dims = {{Dim::Dtype, DType::Fp8E4m3Fnuz}};
  const Dims e5m2Dims = {{Dim::Dtype, DType::Fp8E5m2Fnuz}, {Dim::Weights, DType::Fp8E4m3Fnuz}};
  const Dims mxf4Dims = {{Dim::Dtype, DType::Mxfp4}};
  // A row's id is its data type (`fp8_e4m3fnuz`), and its accumulator where
  // that is not the usual one; e5m2's weights are another fp8 encoding, which
  // its dims say (`fp8_e5m2fnuz`).
  auto rowId = [&](const Dims &dims)
  { return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc}, openFamily()); };
  // A row's description and dims, on every emit and skip path below.  `claim`
  // is what its answer showed (Answer::claim); a row that has none claims its
  // operands alone.
  auto rowOpts = [&](const RowText &text, const Dims &dims, const std::string &claim = std::string())
  {
    logger::EmitOptions o;
    o.description = (claim.empty() ? std::string(text.operands) + " operands" : claim) + "." +
                    (*text.note ? "  " : "") + text.note;
    o.dims = dims;
    return o;
  };
  auto skipRow = [&](const RowText &text, const Dims &dims, ResultStatus status, const std::string &why)
  { test.skip(rowId(dims), status, why, rowOpts(text, dims)); };

#ifndef XPUPEAK_ROCM_HAS_HIPBLASLT
  skipRow(e4m3Text, e4m3Dims, ResultStatus::Unsupported, "hipBLASLt not found at configure time");
  skipRow(e5m2Text, e5m2Dims, ResultStatus::Unsupported, "hipBLASLt not found at configure time");
  skipRow(mxf4Text, mxf4Dims, ResultStatus::Unsupported, "hipBLASLt not found at configure time");
  return 0;
#else
  // hipBLASLt is an optional runtime dependency (not part of the HIP runtime).
  if (!g_hlt.load())
  {
    skipRow(e4m3Text, e4m3Dims, ResultStatus::Unsupported, "hipBLASLt library not found; GEMM skipped");
    skipRow(e5m2Text, e5m2Dims, ResultStatus::Unsupported, "hipBLASLt library not found; GEMM skipped");
    return 0;
  }

  const uint32_t D = pickGemmDim(dev.info);
  const int64_t M = (int64_t)D, N = (int64_t)D, K = (int64_t)D;
  const double flops = 2.0 * (double)M * (double)N * (double)K;

  // fp8 inputs (1 byte), fp32 compute, bf16 output -- the dtype combo MI300's
  // fp8 GEMM peak is quoted against. Worst-case buffer is the bf16 C (2 bytes).
  const size_t abBytes = (size_t)M * K;            // 1 byte/elem fp8
  const size_t cBytes  = (size_t)M * N * sizeof(uint16_t);
  const size_t wsBytes = 256ULL * 1024 * 1024;     // 256 MB workspace

  void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dWS = nullptr;
  if (hipMalloc(&dA, abBytes) != hipSuccess ||
      hipMalloc(&dB, abBytes) != hipSuccess ||
      hipMalloc(&dC, cBytes)  != hipSuccess ||
      hipMalloc(&dWS, wsBytes) != hipSuccess)
  {
    skipRow(e4m3Text, e4m3Dims, ResultStatus::Error, "Failed to allocate GEMM buffers");
    skipRow(e5m2Text, e5m2Dims, ResultStatus::Error, "Failed to allocate GEMM buffers");
    if (dA) (void)hipFree(dA);
    if (dB) (void)hipFree(dB);
    if (dC) (void)hipFree(dC);
    if (dWS) (void)hipFree(dWS);
    return -1;
  }
  // 0x38 is 0.5 in e4m3 fnuz; the value is irrelevant for throughput.  Once
  // for all rows, and again after a row's check put its own operands there:
  // every row is timed on this fill.
  auto fillOperands = [&]
  {
    (void)hipMemsetAsync(dA, 0x38, abBytes, dev.stream);
    (void)hipMemsetAsync(dB, 0x38, abBytes, dev.stream);
  };
  fillOperands();
  (void)hipMemsetAsync(dC, 0, cBytes, dev.stream);

  hipblasLtHandle_t lt = nullptr;
  if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
  {
    skipRow(e4m3Text, e4m3Dims, ResultStatus::Error, "hipblasLtCreate failed");
    skipRow(e5m2Text, e5m2Dims, ResultStatus::Error, "hipblasLtCreate failed");
    (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC); (void)hipFree(dWS);
    return -1;
  }

  const float alpha = 1.0f, beta = 0.0f;

  // One row's matmul once its descriptors are built, with a block-scaled row's
  // scale tensors and their size.
  struct Matmul
  {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    void *scaleA = nullptr, *scaleB = nullptr;
    size_t scaleABytes = 0, scaleBBytes = 0;
  };
  auto destroyDescriptors = [](Matmul &mm)
  {
    if (mm.op) (void)hipblasLtMatmulDescDestroy(mm.op);
    if (mm.a)  (void)hipblasLtMatrixLayoutDestroy(mm.a);
    if (mm.b)  (void)hipblasLtMatrixLayoutDestroy(mm.b);
    if (mm.c)  (void)hipblasLtMatrixLayoutDestroy(mm.c);
  };
  // Build `mm`'s descriptors; false where hipBLASLt refuses, with nothing left
  // to destroy.  TN layout (op(A)=T, op(B)=N) keeps K contiguous for both
  // operands, matching the fp8 MFMA load pattern -- same choice as the cuBLASLt
  // fp8 path.  Stored A is K x M (col-major) for the T op; B is K x N; C is
  // M x N.
  auto createDescriptors = [&](Matmul &mm, hipDataType aType, hipDataType bType)
  {
    if (hipblasLtMatmulDescCreate(&mm.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&mm.a, aType, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&mm.b, bType, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&mm.c, HIP_R_16BF, M, N, M) != HIPBLAS_STATUS_SUCCESS)
    {
      destroyDescriptors(mm);
      return false;
    }
    const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
    (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    return true;
  };
  auto timeMatmul = [&](const Matmul &mm, const hipblasLtMatmulAlgo_t &algo, unsigned int iters)
  {
    return timeHipblasLt(dev.stream, lt, mm.op, &alpha, dA, mm.a, dB, mm.b, &beta, dC, mm.c, dC, mm.c,
                         &algo, dWS, wsBytes, iters);
  };

  // Run the row's probe once with `algo`.  The operands are the row's own size
  // and go in the row's own buffers, so the device holds nothing more for it;
  // the host holds one buffer, for A, B and the product in turn.  A probe that
  // could not run only leaves the total unnamed.
  auto checkAnswer = [&](const RowProbe &probe, const Matmul &mm, const std::string &label,
                         const hipblasLtMatmulAlgo_t &algo) -> Answer
  {
    const size_t hostBytes = std::max({probe.aBytes(), probe.bBytes(), cBytes});
    std::unique_ptr<unsigned char[]> host;
    std::string why = probe.invalid();
    if (why.empty() && hostBytes <= xpupeak::memoryBudget(2ULL << 30))
      host.reset(new (std::nothrow) unsigned char[hostBytes]);
    if (why.empty() && !host)
      why = "the host has no room for its operands";

    auto ran = [&](hipError_t r)
    {
      if (r != hipSuccess && why.empty())
        why = std::string("HIP refused it: ") + hipGetErrorString(r);
      return r == hipSuccess;
    };
    // On the matmul's own stream, and waited for: dev.stream is non-blocking,
    // so it does not wait for a copy made outside it, and on CUDA a matmul
    // launched right after one read operands that had not all landed
    // (cuda_blas.cpp).
    auto copy = [&](void *to, const void *from, size_t bytes, hipMemcpyKind way)
    {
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
      for (bool ofB : {false, true})
        if (void *to = ofB ? mm.scaleB : mm.scaleA)
        {
          const std::vector<uint8_t> scales = probe.scales(ofB);
          copy(to, scales.data(), scales.size(), hipMemcpyHostToDevice);
        }
    }
    if (why.empty())
    {
      const hipblasStatus_t s = hipblasLtMatmul(lt, mm.op, &alpha, dA, mm.a, dB, mm.b, &beta, dC, mm.c,
                                                dC, mm.c, &algo, dWS, wsBytes, dev.stream);
      if (s != HIPBLAS_STATUS_SUCCESS)
        why = "hipBLASLt refused it with status " + std::to_string((int)s);
      copy(host.get(), dC, cBytes, hipMemcpyDeviceToHost);
    }
    const Answer answer = why.empty() ? probe.judge(host.get()) : probe.unknown(why);
    if (answer.known)
      XPUPEAK_VLOG("hipBLASLt %s: %s\n", label.c_str(), answer.summary.c_str());
    else
      XPUPEAK_LOG(Info, "hipBLASLt %s: %s", label.c_str(), answer.summary.c_str());

    if (touched)
    {
      fillOperands();
      // 0x7F = 1.0 in UE8M0.
      if (mm.scaleA) (void)hipMemsetAsync(mm.scaleA, 0x7F, mm.scaleABytes, dev.stream);
      if (mm.scaleB) (void)hipMemsetAsync(mm.scaleB, 0x7F, mm.scaleBBytes, dev.stream);
    }
    return answer;
  };

  // Race the algorithms hipBLASLt offers for `mm`, time the fastest, look at its
  // answer and emit the row.  The answer comes last, so that a check that went
  // wrong costs the row nothing.
  auto runMatmul = [&](const RowText &text, const Dims &dims, const Matmul &mm)
  {
    const std::string label = rowId(dims);

    const int kCandidates = 8;
    hipblasLtMatmulPreference_t pref = nullptr;
    (void)hipblasLtMatmulPreferenceCreate(&pref);
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));

    std::vector<hipblasLtMatmulHeuristicResult_t> heurs(kCandidates);
    int returnedResults = 0;
    hipblasStatus_t hs;
    {
      xpupeak::ScopedConsoleMute mute;
      hs = hipblasLtMatmulAlgoGetHeuristic(
          lt, mm.op, mm.a, mm.b, mm.c, mm.c,
          pref, kCandidates, heurs.data(), &returnedResults);
    }
    (void)hipblasLtMatmulPreferenceDestroy(pref);

    if (hs != HIPBLAS_STATUS_SUCCESS || returnedResults == 0)
    {
      skipRow(text, dims, ResultStatus::Unsupported,
              "no " + label + " GEMM algorithm for this device (" + dev.info.archName + ")");
      return;
    }

    // Measured algo selection, keeping the fastest.  An algorithm's first
    // launch is untimed: it also pays for loading the kernel, which on cuBLASLt
    // cost more than the matmul, differed between algorithms and decided the
    // race (cuda_blas.cpp).
    const unsigned int raceIters = 3;
    int bestIdx = -1;
    double bestUs = 0.0;
    for (int i = 0; i < returnedResults; i++)
    {
      if (timeMatmul(mm, heurs[i].algo, 1) <= 0.0)
        continue;
      const double us = timeMatmul(mm, heurs[i].algo, raceIters);
      if (us > 0.0 && (bestIdx < 0 || us < bestUs)) { bestUs = us; bestIdx = i; }
    }
    if (bestIdx < 0)
    {
      skipRow(text, dims, ResultStatus::Error, "all candidate algos failed");
      return;
    }
    const hipblasLtMatmulAlgo_t &best = heurs[bestIdx].algo;

    const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
    double probeUs = timeMatmul(mm, best, warm);
    if (probeUs <= 0.0)
    {
      skipRow(text, dims, ResultStatus::Error, "timing probe failed");
      return;
    }

    unsigned int iters = pickIters(probeUs, 5000000u, forceIters ? specifiedIters : 0);
    double meanUs = timeMatmul(mm, best, iters);
    if (meanUs <= 0.0)
    {
      skipRow(text, dims, ResultStatus::Error, "hipBLASLt GEMM failed");
      return;
    }
    const Answer answer = checkAnswer(RowProbe(dims, text.operands, M, K, N), mm, label, best);
    test.emit(rowId(answer.dims), (float)(flops * 1.0e6 / meanUs),
              rowOpts(text, answer.dims, answer.claim));
  };

  auto runVariant = [&](const RowText &text, const Dims &dims, hipDataType aType, hipDataType bType)
  {
    Matmul mm;
    if (!createDescriptors(mm, aType, bType))
    {
      skipRow(text, dims, ResultStatus::Error, "descriptor create failed");
      return;
    }
    runMatmul(text, dims, mm);
    destroyDescriptors(mm);
  };

  // gfx942 fp8 is the fnuz encoding. E4M3 x E4M3 is the canonical path;
  // E5M2 x E4M3 measures a path that includes an E5M2 input (same hardware
  // rate -- any asymmetry is library algo coverage, mirroring cuda_blas.cpp).
  runVariant(e4m3Text, e4m3Dims, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ);
  runVariant(e5m2Text, e5m2Dims, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ);

#if defined(XPUPEAK_HIPBLASLT_HAS_FP4)
  // mxfp4: block-scaled 4-bit GEMM (OCP MX, 32-element UE8M0 scales) on gfx950 /
  // MI350 -- the same dtype the mfma_mxfp4 microbench measures. Both operands are
  // HIP_R_4F_E2M1 (4 bits/elem, so they fit the fp8-sized dA/dB), output is bf16,
  // compute + scale are fp32. The timed runs bind neutral (==1.0) per-block scale
  // tensors; their values affect numerics, not throughput.
  {
    Matmul mm;
    mm.scaleABytes = (size_t)M * K; // upper bound, 1 byte/scale
    mm.scaleBBytes = (size_t)K * N;
    if (hipMalloc(&mm.scaleA, mm.scaleABytes) != hipSuccess ||
        hipMalloc(&mm.scaleB, mm.scaleBBytes) != hipSuccess)
      skipRow(mxf4Text, mxf4Dims, ResultStatus::Error, "scale buffer alloc failed");
    else
    {
      (void)hipMemsetAsync(mm.scaleA, 0x7F, mm.scaleABytes, dev.stream); // 0x7F = 1.0 in UE8M0
      (void)hipMemsetAsync(mm.scaleB, 0x7F, mm.scaleBBytes, dev.stream);
      if (!createDescriptors(mm, HIP_R_4F_E2M1, HIP_R_4F_E2M1))
        skipRow(mxf4Text, mxf4Dims, ResultStatus::Error, "descriptor create failed");
      else
      {
        const hipblasLtMatmulMatrixScale_t scaleMode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &mm.scaleA, sizeof(mm.scaleA));
        (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &mm.scaleB, sizeof(mm.scaleB));
        (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        (void)hipblasLtMatmulDescSetAttribute(mm.op, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        runMatmul(mxf4Text, mxf4Dims, mm);
        destroyDescriptors(mm);
      }
    }
    if (mm.scaleA) (void)hipFree(mm.scaleA);
    if (mm.scaleB) (void)hipFree(mm.scaleB);
  }
#else
  skipRow(mxf4Text, mxf4Dims, ResultStatus::Unsupported,
          "block-scaled FP4 GEMM API not in this hipBLASLt (needs gfx950 / recent ROCm)");
#endif // XPUPEAK_HIPBLASLT_HAS_FP4

  (void)hipblasLtDestroy(lt);
  (void)hipFree(dA);
  (void)hipFree(dB);
  (void)hipFree(dC);
  (void)hipFree(dWS);
  return 0;
#endif // XPUPEAK_ROCM_HAS_HIPBLASLT
}

#endif // ENABLE_ROCM
