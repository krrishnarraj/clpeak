#ifdef ENABLE_ROCM

// hipBLASLt-based FP8 GEMM peak benchmark.
//
// rocBLAS (rocblas.cpp) covers fp32/fp64/fp16; FP8 GEMM on MI300 is the domain
// of hipBLASLt, which carries the tuned fp8 (e4m3/e5m2 fnuz) matmul kernels.
// This mirrors the CUDA cuBLASLt runner (cuda_blas.cpp): ask the library for
// its top-K algo candidates, time a short probe on each, then run the measured
// fastest over a 5 s budget. Transfers are excluded; only the matmul window is
// timed via hipEvents. Result is the "achievable" FP8 GEMM peak that sits next
// to the raw mfma_fp8 microbench (mfma.cpp).

#include <rocm/rocm_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <common/dynlib.h>   // must stay at file scope (defines namespace xpupeak)

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

#ifdef XPUPEAK_ROCM_HAS_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#include <common/console_mute.h>
#include <cstdio>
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
  auto test = currentDeviceScope->beginTest(spec);

  // One note per dtype row, shared by every emit and skip path below.
  const char *e4m3Note = "fp8 E4M3 FNUZ inputs (more precision, less range), "
                         "fp32 accumulator.";
  // E5M2 x E5M2 is not what runs: B stays E4M3 (see runVariant below).
  const char *e5m2Note = "fp8 E5M2 x E4M3 inputs (FNUZ), fp32 accumulator.";
  const char *mxf4Note = "fp4 E2M1 inputs, one shared scale per 32 values (OCP "
                         "MX), fp32 accumulator.";
  // And its coordinates.  The fp8 rows ask for the FNUZ encodings on every
  // arch, so that is what they measure where they run; e5m2's B operand, the
  // weights, stays E4M3.
  const Dims e4m3Dims = {{Dim::Dtype, DType::Fp8E4m3Fnuz}};
  const Dims e5m2Dims = {{Dim::Dtype, DType::Fp8E5m2Fnuz}, {Dim::Weights, DType::Fp8E4m3Fnuz}};
  const Dims mxf4Dims = {{Dim::Dtype, DType::Mxfp4}};
  // Each row's id is its data type (`fp8_e4m3fnuz`); e5m2's weights are
  // another fp8 encoding, which its dims say (`fp8_e5m2fnuz`).
  const std::string e4m3Id = xpupeak::readingId(e4m3Dims, {Dim::Dtype, Dim::Acc});
  const std::string e5m2Id = xpupeak::readingId(e5m2Dims, {Dim::Dtype, Dim::Acc});
  const std::string mxf4Id = xpupeak::readingId(mxf4Dims, {Dim::Dtype, Dim::Acc});

#ifndef XPUPEAK_ROCM_HAS_HIPBLASLT
  test.skip(e4m3Id, ResultStatus::Unsupported, "hipBLASLt not found at configure time",
            e4m3Note, e4m3Dims);
  test.skip(e5m2Id, ResultStatus::Unsupported, "hipBLASLt not found at configure time",
            e5m2Note, e5m2Dims);
  test.skip(mxf4Id, ResultStatus::Unsupported, "hipBLASLt not found at configure time",
            mxf4Note, mxf4Dims);
  return 0;
#else
  // hipBLASLt is an optional runtime dependency (not part of the HIP runtime).
  if (!g_hlt.load())
  {
    test.skip(e4m3Id, ResultStatus::Unsupported, "hipBLASLt library not found; GEMM skipped",
              e4m3Note, e4m3Dims);
    test.skip(e5m2Id, ResultStatus::Unsupported, "hipBLASLt library not found; GEMM skipped",
              e5m2Note, e5m2Dims);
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
    test.skip(e4m3Id, ResultStatus::Error, "Failed to allocate GEMM buffers", e4m3Note,
              e4m3Dims);
    test.skip(e5m2Id, ResultStatus::Error, "Failed to allocate GEMM buffers", e5m2Note,
              e5m2Dims);
    if (dA) (void)hipFree(dA);
    if (dB) (void)hipFree(dB);
    if (dC) (void)hipFree(dC);
    if (dWS) (void)hipFree(dWS);
    return -1;
  }
  // 0x38 ~ 1.0 in e4m3 fnuz; value is irrelevant for throughput.
  (void)hipMemset(dA, 0x38, abBytes);
  (void)hipMemset(dB, 0x38, abBytes);
  (void)hipMemset(dC, 0, cBytes);

  hipblasLtHandle_t lt = nullptr;
  if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS)
  {
    test.skip(e4m3Id, ResultStatus::Error, "hipblasLtCreate failed", e4m3Note, e4m3Dims);
    test.skip(e5m2Id, ResultStatus::Error, "hipblasLtCreate failed", e5m2Note, e5m2Dims);
    (void)hipFree(dA); (void)hipFree(dB); (void)hipFree(dC); (void)hipFree(dWS);
    return -1;
  }

  const float alpha = 1.0f, beta = 0.0f;

  // TN layout (op(A)=T, op(B)=N) keeps K contiguous for both operands, matching
  // the fp8 MFMA load pattern -- same choice as the cuBLASLt fp8 path.
  auto runVariant = [&](const std::string &label, const char *note, const Dims &dims,
                        hipDataType aType, hipDataType bType)
  {
    hipblasLtMatmulDesc_t opDesc = nullptr;
    hipblasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;

    // Stored A is K x M (col-major) for the T op; B is K x N; C is M x N.
    if (hipblasLtMatmulDescCreate(&opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&Adesc, aType, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&Bdesc, bType, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&Cdesc, HIP_R_16BF, M, N, M) != HIPBLAS_STATUS_SUCCESS)
    {
      test.skip(label, ResultStatus::Error, "descriptor create failed", note, dims);
      if (opDesc) (void)hipblasLtMatmulDescDestroy(opDesc);
      if (Adesc)  (void)hipblasLtMatrixLayoutDestroy(Adesc);
      if (Bdesc)  (void)hipblasLtMatrixLayoutDestroy(Bdesc);
      if (Cdesc)  (void)hipblasLtMatrixLayoutDestroy(Cdesc);
      return;
    }

    const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
    (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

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
          lt, opDesc, Adesc, Bdesc, Cdesc, Cdesc,
          pref, kCandidates, heurs.data(), &returnedResults);
    }
    (void)hipblasLtMatmulPreferenceDestroy(pref);

    if (hs != HIPBLAS_STATUS_SUCCESS || returnedResults == 0)
    {
      test.skip(label, ResultStatus::Unsupported,
                std::string("no fp8 GEMM algorithm for this device (") + dev.info.archName + ")",
                note, dims);
      (void)hipblasLtMatmulDescDestroy(opDesc);
      (void)hipblasLtMatrixLayoutDestroy(Adesc);
      (void)hipblasLtMatrixLayoutDestroy(Bdesc);
      (void)hipblasLtMatrixLayoutDestroy(Cdesc);
      return;
    }

    // Measured algo selection: short probe on each candidate, keep the fastest.
    const unsigned int probeIters = 4;
    int bestIdx = -1;
    double bestProbeUs = 1e30;
    for (int i = 0; i < returnedResults; i++)
    {
      double t = timeHipblasLt(dev.stream, lt, opDesc,
          &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
          &heurs[i].algo, dWS, wsBytes, probeIters);
      if (t > 0.0 && t < bestProbeUs) { bestProbeUs = t; bestIdx = i; }
    }
    if (bestIdx < 0)
    {
      test.skip(label, ResultStatus::Error, "all candidate algos failed", note, dims);
      (void)hipblasLtMatmulDescDestroy(opDesc);
      (void)hipblasLtMatrixLayoutDestroy(Adesc);
      (void)hipblasLtMatrixLayoutDestroy(Bdesc);
      (void)hipblasLtMatrixLayoutDestroy(Cdesc);
      return;
    }

    const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
    double probeUs = timeHipblasLt(dev.stream, lt, opDesc,
        &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
        &heurs[bestIdx].algo, dWS, wsBytes, warm);
    if (probeUs <= 0.0)
    {
      test.skip(label, ResultStatus::Error, "timing probe failed", note, dims);
      (void)hipblasLtMatmulDescDestroy(opDesc);
      (void)hipblasLtMatrixLayoutDestroy(Adesc);
      (void)hipblasLtMatrixLayoutDestroy(Bdesc);
      (void)hipblasLtMatrixLayoutDestroy(Cdesc);
      return;
    }

    unsigned int iters = pickIters(probeUs, 5000000u, forceIters ? specifiedIters : 0);
    double meanUs = timeHipblasLt(dev.stream, lt, opDesc,
        &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
        &heurs[bestIdx].algo, dWS, wsBytes, iters);
    if (meanUs <= 0.0)
      test.skip(label, ResultStatus::Error, "hipBLASLt GEMM failed", note, dims);
    else
      test.emit(label, (float)(flops * 1.0e6 / meanUs), note, dims);

    (void)hipblasLtMatmulDescDestroy(opDesc);
    (void)hipblasLtMatrixLayoutDestroy(Adesc);
    (void)hipblasLtMatrixLayoutDestroy(Bdesc);
    (void)hipblasLtMatrixLayoutDestroy(Cdesc);
  };

  // gfx942 fp8 is the fnuz encoding. E4M3 x E4M3 is the canonical path;
  // E5M2 x E4M3 measures a path that includes an E5M2 input (same hardware
  // rate -- any asymmetry is library algo coverage, mirroring cuda_blas.cpp).
  runVariant(e4m3Id, e4m3Note, e4m3Dims, HIP_R_8F_E4M3_FNUZ, HIP_R_8F_E4M3_FNUZ);
  runVariant(e5m2Id, e5m2Note, e5m2Dims, HIP_R_8F_E5M2_FNUZ, HIP_R_8F_E4M3_FNUZ);

#if defined(XPUPEAK_HIPBLASLT_HAS_FP4)
  // mxfp4: block-scaled 4-bit GEMM (OCP MX, 32-element UE8M0 scales) on gfx950 /
  // MI350 -- the same dtype the mfma_mxfp4 microbench measures. Both operands are
  // HIP_R_4F_E2M1 (4 bits/elem, so they fit the fp8-sized dA/dB), output is bf16,
  // compute + scale are fp32. Neutral (==1.0) per-block scale tensors are bound;
  // their values affect numerics, not throughput.
  {
    const size_t scaleABytes = (size_t)M * K; // upper bound, 1 byte/scale
    const size_t scaleBBytes = (size_t)K * N;
    void *dSA = nullptr, *dSB = nullptr;
    if (hipMalloc(&dSA, scaleABytes) != hipSuccess ||
        hipMalloc(&dSB, scaleBBytes) != hipSuccess)
    {
      test.skip(mxf4Id, ResultStatus::Error, "scale buffer alloc failed", mxf4Note, mxf4Dims);
      if (dSA) (void)hipFree(dSA);
      if (dSB) (void)hipFree(dSB);
    }
    else
    {
      (void)hipMemset(dSA, 0x7F, scaleABytes); // 0x7F = 1.0 in UE8M0
      (void)hipMemset(dSB, 0x7F, scaleBBytes);

      hipblasLtMatmulDesc_t opDesc = nullptr;
      hipblasLtMatrixLayout_t Adesc = nullptr, Bdesc = nullptr, Cdesc = nullptr;
      bool ok = (hipblasLtMatmulDescCreate(&opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
                 hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_4F_E2M1, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
                 hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_4F_E2M1, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
                 hipblasLtMatrixLayoutCreate(&Cdesc, HIP_R_16BF, M, N, M) == HIPBLAS_STATUS_SUCCESS);
      if (!ok)
      {
        test.skip(mxf4Id, ResultStatus::Error, "descriptor create failed", mxf4Note, mxf4Dims);
      }
      else
      {
        const hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

        const hipblasLtMatmulMatrixScale_t scaleMode = HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dSA, sizeof(dSA));
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dSB, sizeof(dSB));
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        (void)hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));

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
              lt, opDesc, Adesc, Bdesc, Cdesc, Cdesc,
              pref, kCandidates, heurs.data(), &returnedResults);
        }
        (void)hipblasLtMatmulPreferenceDestroy(pref);

        if (hs != HIPBLAS_STATUS_SUCCESS || returnedResults == 0)
        {
          test.skip(mxf4Id, ResultStatus::Unsupported,
                    std::string("no mxfp4 GEMM algorithm for this device (") + dev.info.archName + ")",
                    mxf4Note, mxf4Dims);
        }
        else
        {
          const unsigned int probeIters = 4;
          int bestIdx = -1;
          double bestProbeUs = 1e30;
          for (int i = 0; i < returnedResults; i++)
          {
            double t = timeHipblasLt(dev.stream, lt, opDesc,
                &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
                &heurs[i].algo, dWS, wsBytes, probeIters);
            if (t > 0.0 && t < bestProbeUs) { bestProbeUs = t; bestIdx = i; }
          }
          if (bestIdx < 0)
          {
            test.skip(mxf4Id, ResultStatus::Error, "all candidate algos failed", mxf4Note,
                      mxf4Dims);
          }
          else
          {
            const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
            double probeUs = timeHipblasLt(dev.stream, lt, opDesc,
                &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
                &heurs[bestIdx].algo, dWS, wsBytes, warm);
            if (probeUs <= 0.0)
            {
              test.skip(mxf4Id, ResultStatus::Error, "timing probe failed", mxf4Note,
                        mxf4Dims);
            }
            else
            {
              unsigned int iters = pickIters(probeUs, 5000000u, forceIters ? specifiedIters : 0);
              double meanUs = timeHipblasLt(dev.stream, lt, opDesc,
                  &alpha, dA, Adesc, dB, Bdesc, &beta, dC, Cdesc, dC, Cdesc,
                  &heurs[bestIdx].algo, dWS, wsBytes, iters);
              if (meanUs <= 0.0)
                test.skip(mxf4Id, ResultStatus::Error, "hipBLASLt GEMM failed", mxf4Note,
                          mxf4Dims);
              else
                test.emit(mxf4Id, (float)(flops * 1.0e6 / meanUs), mxf4Note, mxf4Dims);
            }
          }
        }
      }
      if (opDesc) (void)hipblasLtMatmulDescDestroy(opDesc);
      if (Adesc)  (void)hipblasLtMatrixLayoutDestroy(Adesc);
      if (Bdesc)  (void)hipblasLtMatrixLayoutDestroy(Bdesc);
      if (Cdesc)  (void)hipblasLtMatrixLayoutDestroy(Cdesc);
      (void)hipFree(dSA);
      (void)hipFree(dSB);
    }
  }
#else
  test.skip(mxf4Id, ResultStatus::Unsupported,
            "block-scaled FP4 GEMM API not in this hipBLASLt (needs gfx950 / recent ROCm)",
            mxf4Note, mxf4Dims);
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
