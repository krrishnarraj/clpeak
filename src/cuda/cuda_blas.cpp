#ifdef ENABLE_CUDA

// cuBLASLt-based GEMM peak benchmark.
//
// Uses NVIDIA's high-level cuBLASLt matmul API rather than hand-written WMMA
// to reach close to the vendor-advertised TFLOPS / TOPS.  H2D / D2H transfers
// are excluded from timing; we measure only the kernel launch + execution
// window via cuEvents.
//
// Note on GeForce parts (measured on an RTX 5060, sm_120):
// NVIDIA runs tensor-core math with an fp32 accumulator at half the rate of
// an fp16 one, as product segmentation vs the datacenter dies (B100 / B200),
// which run both alike.  The cap is on the accumulator, not the input type --
// at equal accumulators fp16 and bf16 match (wmma: 42.6 both) -- and it sets
// this test's ratios:
//   * fp16 asks for CUBLAS_COMPUTE_16F, so it runs at the full rate (79).
//   * bf16 has no fp16-accumulate mode, so it always pays the cap: 1/2 fp16.
//   * tf32 is tensor-core only (the ALUs have no tf32 op) and accumulates in
//     fp32: half the capped fp16 rate, 21, which merely coincides with the
//     FP32 ALU peak.  The fp32 row is the real SGEMM on the ALUs (15).
//   * fp8 asks for CUBLAS_COMPUTE_32F and reads 2x fp16: near the
//     fp16-accumulate mma.sync ceiling (167), not the fp32-accumulate one
//     (85, wmma_fp8_e4m3.cu).  Its totals are wide all the same: at every
//     distance along K, in all eight algorithms cuBLASLt offers, E4M3's carry
//     65536 + 2^-6, where fp16 cannot hold the 65536 alone.  E5M2 x E4M3's
//     and nvfp4's carry 32768 + 2^-3.  How these kernels outrun the raw
//     instruction is not known, but a rate is no evidence of an accumulator:
//     every row's answer is checked instead (RowProbe, below).
// This is intentional, not a kernel-selection bug -- the numbers are at peak
// once the dtype/algo combo is correct.  Don't try to "fix" bf16 ~ 1/2 fp16
// on these cards.  It is also why fp16 through a framework that keeps an fp32
// accumulator -- ONNX Runtime's CUDA provider does by default -- reads at the
// bf16 row's rate, not the fp16 row's.

#include "cuda_peak.h"
#include <cublasLt.h>
#include <common/arith_proof.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <common/dynlib.h>
#include <common/host_resources.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <new>
#include <sstream>
#include <vector>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

// ---------------------------------------------------------------------------
// Optional cuBLASLt loader.  cuBLASLt is not part of the NVIDIA driver, so it
// is resolved at run time; if absent the GEMM benchmark is skipped and the rest
// of the CUDA backend still runs with just the driver.  Function-pointer types
// are taken from the header via decltype (exact signatures), and macros redirect
// the existing call sites to the loaded pointers -- so the body below is
// unchanged.
// ---------------------------------------------------------------------------
namespace
{
    struct CublasLtApi
    {
        void *lib = nullptr;
        decltype(&::cublasLtCreate) Create = nullptr;
        decltype(&::cublasLtDestroy) Destroy = nullptr;
        decltype(&::cublasLtMatmul) Matmul = nullptr;
        decltype(&::cublasLtMatmulAlgoGetHeuristic) AlgoGetHeuristic = nullptr;
        decltype(&::cublasLtMatmulDescCreate) DescCreate = nullptr;
        decltype(&::cublasLtMatmulDescDestroy) DescDestroy = nullptr;
        decltype(&::cublasLtMatmulDescSetAttribute) DescSetAttribute = nullptr;
        decltype(&::cublasLtMatmulPreferenceCreate) PrefCreate = nullptr;
        decltype(&::cublasLtMatmulPreferenceDestroy) PrefDestroy = nullptr;
        decltype(&::cublasLtMatmulPreferenceSetAttribute) PrefSetAttribute = nullptr;
        decltype(&::cublasLtMatrixLayoutCreate) LayoutCreate = nullptr;
        decltype(&::cublasLtMatrixLayoutDestroy) LayoutDestroy = nullptr;
        bool load();
    };
    CublasLtApi g_lt;
    bool CublasLtApi::load()
    {
        if (lib)
            return true;
        lib = xpupeak::dynOpen({"libcublasLt.so", "libcublasLt.so.13",
                                "libcublasLt.so.12", "libcublasLt.so.11",
                                "cublasLt64_13.dll", "cublasLt64_12.dll",
                                "cublasLt64_11.dll"});
        if (!lib)
            return false;
        bool ok = true;
#define XPUPEAK_LT_SYM(member, name)                                        \
    member = reinterpret_cast<decltype(member)>(xpupeak::dynSym(lib, name)); \
    ok = ok && (member != nullptr)
        XPUPEAK_LT_SYM(Create, "cublasLtCreate");
        XPUPEAK_LT_SYM(Destroy, "cublasLtDestroy");
        XPUPEAK_LT_SYM(Matmul, "cublasLtMatmul");
        XPUPEAK_LT_SYM(AlgoGetHeuristic, "cublasLtMatmulAlgoGetHeuristic");
        XPUPEAK_LT_SYM(DescCreate, "cublasLtMatmulDescCreate");
        XPUPEAK_LT_SYM(DescDestroy, "cublasLtMatmulDescDestroy");
        XPUPEAK_LT_SYM(DescSetAttribute, "cublasLtMatmulDescSetAttribute");
        XPUPEAK_LT_SYM(PrefCreate, "cublasLtMatmulPreferenceCreate");
        XPUPEAK_LT_SYM(PrefDestroy, "cublasLtMatmulPreferenceDestroy");
        XPUPEAK_LT_SYM(PrefSetAttribute, "cublasLtMatmulPreferenceSetAttribute");
        XPUPEAK_LT_SYM(LayoutCreate, "cublasLtMatrixLayoutCreate");
        XPUPEAK_LT_SYM(LayoutDestroy, "cublasLtMatrixLayoutDestroy");
#undef XPUPEAK_LT_SYM
        if (!ok)
        {
            // Forgotten, not unloaded: common/dynlib.h explains why no handle is
            // ever closed.
            lib = nullptr;
        }
        return ok;
    }
} // namespace

#define cublasLtCreate g_lt.Create
#define cublasLtDestroy g_lt.Destroy
#define cublasLtMatmul g_lt.Matmul
#define cublasLtMatmulAlgoGetHeuristic g_lt.AlgoGetHeuristic
#define cublasLtMatmulDescCreate g_lt.DescCreate
#define cublasLtMatmulDescDestroy g_lt.DescDestroy
#define cublasLtMatmulDescSetAttribute g_lt.DescSetAttribute
#define cublasLtMatmulPreferenceCreate g_lt.PrefCreate
#define cublasLtMatmulPreferenceDestroy g_lt.PrefDestroy
#define cublasLtMatmulPreferenceSetAttribute g_lt.PrefSetAttribute
#define cublasLtMatrixLayoutCreate g_lt.LayoutCreate
#define cublasLtMatrixLayoutDestroy g_lt.LayoutDestroy

namespace
{

    // ---------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------

    const char *cuErrStrLocal(CUresult r)
    {
        const char *s = nullptr;
        cuGetErrorString(r, &s);
        return s ? s : "unknown CUDA error";
    }

#define CU_TRY(call)                                                                         \
    do                                                                                       \
    {                                                                                        \
        CUresult _r = (call);                                                                \
        if (_r != CUDA_SUCCESS)                                                              \
        {                                                                                    \
            XPUPEAK_VLOG("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cuErrStrLocal(_r)); \
            return -1;                                                                       \
        }                                                                                    \
    } while (0)

#define LT_TRY(call)                                                                          \
    do                                                                                        \
    {                                                                                         \
        cublasStatus_t _s = (call);                                                           \
        if (_s != CUBLAS_STATUS_SUCCESS)                                                      \
        {                                                                                     \
            XPUPEAK_VLOG("cuBLASLt error at %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
            return -1;                                                                        \
        }                                                                                     \
    } while (0)

    // Pick a square GEMM dim that scales with the device's compute budget so
    // small / large GPUs land in similar wall-clock windows.  Same shape as the
    // Metal version: 2048 + numSMs*256, clamped to [2048, 16384], 256-aligned,
    // then capped to 25% of VRAM (worst-case fp32 = 4 bytes / element).
    uint32_t pickGemmDim(const cuda_device_info_t &info)
    {
        uint32_t sms = (uint32_t)(info.numSMs > 0 ? info.numSMs : 16);
        uint64_t D = 2048 + (uint64_t)sms * 256;
        D = (D + 255) & ~uint64_t(255);
        if (D < 2048)
            D = 2048;
        if (D > 16384)
            D = 16384;

        uint64_t budget = info.totalGlobalMem ? info.totalGlobalMem / 4 : ((uint64_t)4 << 30);
        // Worst-case element size is fp64 = 8 bytes (DGEMM); shrink D if the
        // 3*D*D*8 footprint won't fit in 1/4 VRAM.
        while (D > 1024 && 3ULL * D * D * 8 > budget)
            D /= 2;
        return (uint32_t)D;
    }

    // One-shot timing helper: run `n` cublasLtMatmul calls between an event pair.
    // Returns mean per-iter time in microseconds (or <0 on error).
    double timeCublasLt(cublasLtHandle_t lt, CUstream stream,
                        cublasLtMatmulDesc_t opDesc,
                        const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                        const void *B, cublasLtMatrixLayout_t Bdesc,
                        const void *beta, const void *C, cublasLtMatrixLayout_t Cdesc,
                        void *D, cublasLtMatrixLayout_t Ddesc,
                        const cublasLtMatmulAlgo_t *algo,
                        void *workspace, size_t workspaceSize,
                        unsigned int n)
    {
        CUevent start = nullptr, stop = nullptr;
        cuEventCreate(&start, CU_EVENT_DEFAULT);
        cuEventCreate(&stop, CU_EVENT_DEFAULT);

        cuStreamSynchronize(stream);
        cuEventRecord(start, stream);
        for (unsigned int i = 0; i < n; i++)
        {
            cublasStatus_t s = cublasLtMatmul(lt, opDesc,
                                              alpha, A, Adesc, B, Bdesc,
                                              beta, C, Cdesc, D, Ddesc,
                                              algo, workspace, workspaceSize, stream);
            if (s != CUBLAS_STATUS_SUCCESS)
            {
                cuEventDestroy(start);
                cuEventDestroy(stop);
                XPUPEAK_VLOG("cublasLtMatmul failed: status=%d\n", (int)s);
                return -1.0;
            }
        }
        cuEventRecord(stop, stream);
        cuEventSynchronize(stop);

        float ms = 0;
        cuEventElapsedTime(&ms, start, stop);
        cuEventDestroy(start);
        cuEventDestroy(stop);
        return (double)ms * 1000.0 / (double)n; // -> microseconds / iter
    }

    // The type a row's dims name under `key`, or `otherwise` without one.
    DType dimType(const Dims &dims, Dim key, DType otherwise)
    {
        const DimValue *v = dims.find(xpupeak::toString(key));
        DType t;
        return v && xpupeak::fromString(v->str(), t) ? t : otherwise;
    }

    // The type a product comes back in.
    DType productType(cudaDataType_t t)
    {
        switch (t)
        {
        case CUDA_R_64F: return DType::Fp64;
        case CUDA_R_16F: return DType::Fp16;
        case CUDA_R_16BF: return DType::Bf16;
        case CUDA_R_32I: return DType::Int32;
        default: return DType::Fp32;
        }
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

    // The check a row's data type calls for (common/arith_proof.h).  cuBLASLt
    // picks the kernel, so what a row claims is read from the product of
    // operands that other arithmetic gets wrong:
    //   fp32, fp64, tf32   whether the operands kept their width
    //   int8, int4         whether the sum is the exact integer one, which must
    //                      be shown: a check that could not be made refuses the
    //                      row too
    //   every other        what type the products were added up in
    // Only the first two can refuse a row: a total that is not the one asked
    // for is named by `acc` instead.
    class RowProbe
    {
    public:
        // `operands` is the operands' name in the row's text.
        RowProbe(const Dims &dims, const std::string &operands, int64_t m, int64_t k, int64_t n)
            : dims_(dims), operands_(operands), a_(dimType(dims, Dim::Dtype, DType::Fp32)),
              b_(dimType(dims, Dim::Weights, a_)), m_(m), k_(k), n_(n)
        {
            if (xpupeak::isInteger(a_))
            {
                xpupeak::ExactSumSpec s;
                s.act = a_, s.weight = b_, s.rows = m, s.depth = k, s.cols = n;
                sum_.reset(new xpupeak::ExactSumProbe(s));
            }
            else if (a_ == DType::Fp32 || a_ == DType::Fp64 || a_ == DType::Tf32)
            {
                xpupeak::WidthSpec s;
                s.type = a_, s.rows = m, s.depth = k, s.cols = n;
                width_.reset(new xpupeak::OperandWidthProbe(s));
            }
            else
            {
                xpupeak::AbsorbSpec s;
                s.act = a_, s.weight = b_, s.rows = m, s.depth = k, s.cols = n;
                total_.reset(new xpupeak::AbsorbProbe(s));
            }
        }

        const std::string &invalid() const
        {
            return sum_ ? sum_->invalid() : width_ ? width_->invalid() : total_->invalid();
        }

        // The larger operand's bytes, and the operands, column-major: B as
        // K x N, A as K x M where it is transposed (`tn`) and M x K otherwise.
        size_t operandBytes() const { return std::max(aBytes(), bBytes()); }
        size_t aBytes() const { return xpupeak::proofBytes(a_, (uint64_t)m_ * (uint64_t)k_); }
        size_t bBytes() const { return xpupeak::proofBytes(b_, (uint64_t)k_ * (uint64_t)n_); }
        void writeA(void *dst, bool tn) const
        {
            const size_t row = tn ? (size_t)k_ : 1, depth = tn ? 1 : (size_t)m_;
            if (sum_)
                sum_->writeA(dst, a_, row, depth);
            else if (width_)
                width_->writeA(dst, row, depth);
            else
                total_->writeA(dst, a_, row, depth);
        }
        void writeB(void *dst) const
        {
            if (sum_)
                sum_->writeB(dst, b_, (size_t)k_, 1);
            else if (width_)
                width_->writeB(dst, (size_t)k_, 1);
            else
                total_->writeB(dst, b_, (size_t)k_, 1);
        }

        // A block-scaled operand's scales (B's where `ofB`), as cuBLASLt reads
        // them: in tiles of 128 vectors by 4 scales, tile after tile along K
        // and then along the vectors, the last of either padded.  In a tile's
        // 512 bytes the four groups of 32 vectors are interleaved: vector v's
        // four scales are at 16 * (v % 32) + 4 * (v / 32).
        //
        // cublasLt.h says only that there is one scale per block.  This was
        // read off an RTX 5060 (CUDA 13.4) with nvfp4 scales that each spell
        // out their own offset, for A and for B, at 4864 and at 4160 vectors.
        // mxfp4's are taken to lie alike, which no card here can show; where
        // they did not, the large values would not cancel and the total would
        // read unknown, not narrow.
        std::vector<uint8_t> scales(bool ofB) const
        {
            const int64_t vectors = ofB ? n_ : m_, blocks = k_ / total_->blockSize();
            const size_t tiles = (size_t)(blocks + 3) / 4;
            std::vector<uint8_t> s((size_t)(vectors + 127) / 128 * tiles * 512, scaleByte(1.0));
            for (int64_t v = 0; v < vectors; v++)
                for (int64_t b = 0; b < blocks; b++)
                    s[((size_t)(v / 128) * tiles + (size_t)(b / 4)) * 512 +
                      (size_t)(v % 32 * 16 + v % 128 / 32 * 4 + b % 4)] =
                        scaleByte(ofB ? total_->bScale(v, b) : total_->aScale(b));
            return s;
        }
        // 1.0 and the like in the row's scale type: UE4M3 (e4m3, bias 7) for
        // nvfp4, UE8M0 (an exponent alone, bias 127) for mxfp4.
        uint8_t scaleByte(double v) const
        {
            return a_ == DType::Nvfp4 ? xpupeak::floatToFp8E4M3((float)v) : (uint8_t)(std::ilogb(v) + 127);
        }

        Answer judge(const void *product, cudaDataType_t type) const
        {
            const auto view = xpupeak::ProductView::colMajor(product, productType(type), m_, n_);
            return sum_ ? read(sum_->judge(view)) : width_ ? read(width_->judge(view)) : read(total_->judge(view));
        }
        // For a probe that did not run.
        Answer unknown(const std::string &why) const
        {
            return total_ ? read(xpupeak::unknownTotal(why))
                          : read(xpupeak::unproven(sum_ ? xpupeak::Probe::ExactSum : xpupeak::Probe::OperandWidth, why));
        }

    private:
        Answer read(const xpupeak::ArithProof &p) const
        {
            Answer a;
            a.dims = dims_;
            const std::string name = xpupeak::toString(a_);
            a.refusal = sum_ ? xpupeak::unprovenReason(p, "cuBLASLt's", name)
                             : xpupeak::refutedReason(p, "cuBLASLt's", name);
            a.summary = xpupeak::proofSummary(p);
            a.known = p.proven() || p.refuted();
            a.claim = operands_ + " operands";
            // A total that lost 2^-20 beside 1 would have failed fp32's check,
            // and 2^-40 fp64's, so theirs is as wide as the operands.  An
            // exact integer sum shows an int32 total only where it is one an
            // fp32 total cannot hold, which int4's never are.
            if (p.proven() && sum_ && sum_->pastFp32())
                a.claim += ", int32 accumulator";
            else if (p.proven() && width_ && a_ != DType::Tf32)
                a.claim += " and accumulator";
            return a;
        }
        Answer read(const xpupeak::TotalProof &t) const
        {
            Answer a;
            a.dims = dims_;
            a.summary = xpupeak::proofSummary(t);
            a.known = t.total != xpupeak::Total::Unknown;
            a.claim = xpupeak::totalClause(t, operands_);
            if (a.known)
                a.dims.set({Dim::Acc, xpupeak::totalAcc(t, a_)});
            return a;
        }

        Dims dims_;
        std::string operands_;
        DType a_, b_;
        int64_t m_, k_, n_;
        // One of the three.
        std::unique_ptr<xpupeak::OperandWidthProbe> width_;
        std::unique_ptr<xpupeak::AbsorbProbe> total_;
        std::unique_ptr<xpupeak::ExactSumProbe> sum_;
    };

} // namespace

int CudaPeak::runCublas(CudaDevice &dev, benchmark_config_t &cfg)
{
    (void)cfg;
    // cuBLASLt is an optional runtime dependency (not part of the driver).
    if (!g_lt.load())
    {
        logger::TestSpec spec{"flops",
                              "Peak GEMM rate through NVIDIA's cuBLASLt library, on a large "
                              "square problem.",
                              TestShape::Heterogeneous, "data type"};
        spec.variant = "cuBLASLt";
        spec.dims = {{Dim::Impl, dim::Impl::Cublaslt}};
        spec.revision = 2; // as below
        auto t = currentDeviceScope->beginTest(spec);
        const Dims fp32Dims = {{Dim::Dtype, DType::Fp32}};
        t.skip(xpupeak::readingId(fp32Dims, {Dim::Dtype}), ResultStatus::Unsupported,
               "cuBLASLt library not found; GEMM skipped", "", fp32Dims);
        logger::EmitOptions o; o.unit = "ops"; o.dims = {{Dim::Dtype, DType::Int8}};
        t.skip(xpupeak::readingId(o.dims, {Dim::Dtype}), ResultStatus::Unsupported,
               "cuBLASLt library not found; GEMM skipped", o);
        return 0;
    }

    const uint32_t D = pickGemmDim(dev.info);
    const uint32_t M = D, N = D, K = D;
    const double flops_per_iter = 2.0 * (double)M * (double)N * (double)K;

    // Layout per variant: fp32 (CUDA cores) uses NN; tensor-core dtypes use TN
    // because that keeps the K axis contiguous for both A and B, matching the
    // MMA load pattern.
    std::stringstream dimStr;
    dimStr << M << "x" << N << "x" << K;

    // -----------------------------------------------------------------------
    // Allocate persistent buffers (A, B, C, workspace).  Worst-case input
    // size is fp64 = 8 bytes/elem (DGEMM); smaller dtypes alias the same
    // buffers.  All sizes are bytes for fp64.
    // -----------------------------------------------------------------------
    const size_t aBytes = (size_t)M * K * sizeof(double);
    const size_t bBytes = (size_t)K * N * sizeof(double);
    const size_t cBytes = (size_t)M * N * sizeof(double);
    const size_t wsBytes = 256ULL * 1024 * 1024; // 256 MB workspace

    CUdeviceptr dA = 0, dB = 0, dC = 0, dWS = 0;
    if (cuMemAlloc(&dA, aBytes) != CUDA_SUCCESS ||
        cuMemAlloc(&dB, bBytes) != CUDA_SUCCESS ||
        cuMemAlloc(&dC, cBytes) != CUDA_SUCCESS ||
        cuMemAlloc(&dWS, wsBytes) != CUDA_SUCCESS)
    {
        log->note("  Failed to allocate device buffers\n");
        if (dA)
            cuMemFree(dA);
        if (dB)
            cuMemFree(dB);
        if (dC)
            cuMemFree(dC);
        if (dWS)
            cuMemFree(dWS);
        return -1;
    }

    // Fill A, B with non-zero garbage (excluded from timing).  cuMemsetD32
    // is the fastest device-side fill that sticks with reasonable bit pattern;
    // 0x3f800000 == fp32 1.0f, so the GEMM produces deterministic finite output.
    // Once for all rows, and again after a row's check put its own operands
    // there: every row is timed on this fill.
    auto fillOperands = [&]
    {
        cuMemsetD32Async(dA, 0x3f800000, aBytes / 4, dev.stream);
        cuMemsetD32Async(dB, 0x3f800000, bBytes / 4, dev.stream);
    };
    fillOperands();
    cuMemsetD8Async(dC, 0, cBytes, dev.stream);

    // -----------------------------------------------------------------------
    // cuBLASLt handle
    // -----------------------------------------------------------------------
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS)
    {
        log->note("  cublasLtCreate failed\n");
        cuMemFree(dA);
        cuMemFree(dB);
        cuMemFree(dC);
        cuMemFree(dWS);
        return -1;
    }

    logger::TestScope *blasTest = nullptr;

    // A row's id is its data type, and its accumulator where that is not the
    // usual one (`fp16 acc_fp16`); a row's weights, where they are another
    // encoding of the same width, are its dims' to say (`fp8_e5m2`).
    auto rowId = [&](const Dims &dims)
    { return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc}, openFamily()); };

    // A row's words: its operands' name, which its description opens with, and
    // a sentence to follow what the check found, or "".  The sentence stands
    // beside a refusal too, so it says nothing of what the kernel did.
    struct RowText
    {
        const char *operands;
        const char *note;
    };
    // A row's description, dims and unit, on every emit and skip path below.
    // `claim` is what its answer showed (Answer::claim); a row that has none
    // claims its operands alone.
    auto rowOpts = [&](const RowText &text, const Dims &dims, const std::string &claim = std::string())
    {
        logger::EmitOptions o;
        o.description = (claim.empty() ? std::string(text.operands) + " operands" : claim) + "." +
                        (*text.note ? "  " : "") + text.note;
        o.dims = dims;
        if (xpupeak::isInteger(dimType(dims, Dim::Dtype, DType::Fp32)))
            o.unit = "ops";
        return o;
    };

    // One row's matmul once its descriptors are built; the caller destroys
    // them.  alpha's and beta's widths are scaleType's.
    struct Matmul
    {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        cudaDataType_t cType = CUDA_R_32F;
        const void *alpha = nullptr, *beta = nullptr;
        bool tn = true;
        // A block-scaled row's scale tensors and their size.
        CUdeviceptr scaleA = 0, scaleB = 0;
        size_t scaleABytes = 0, scaleBBytes = 0;
    };
    auto timeMatmul = [&](const Matmul &mm, const cublasLtMatmulAlgo_t &algo, unsigned int iters)
    {
        return timeCublasLt(lt, dev.stream, mm.op,
                            mm.alpha, (void *)dA, mm.a, (void *)dB, mm.b,
                            mm.beta, (void *)dC, mm.c, (void *)dC, mm.c,
                            &algo, (void *)dWS, wsBytes, iters);
    };

    // Run the row's probe once with each algorithm of `order`, the fastest
    // first, until one's answer is not refused, and leave that one at the front
    // of `order`; with none left `order` is empty and the answer is the
    // fastest's.  The operands are the row's own size and go in the row's own
    // buffers, so the device holds nothing more for it; the host holds one
    // buffer, for A, B and the product in turn.  A probe that could not run
    // refuses an integer row, whose sum must be shown, and no float one.
    auto checkAnswer = [&](const RowProbe &probe, const Matmul &mm, const std::string &label,
                           const cublasLtMatmulHeuristicResult_t *heurs, std::vector<int> &order) -> Answer
    {
        const size_t productBytes = xpupeak::proofBytes(productType(mm.cType), (uint64_t)M * N);
        const size_t hostBytes = std::max(probe.operandBytes(), productBytes);
        std::unique_ptr<unsigned char[]> host;
        std::string why = probe.invalid();
        if (why.empty() && hostBytes <= xpupeak::memoryBudget(2ULL << 30))
            host.reset(new (std::nothrow) unsigned char[hostBytes]);
        if (why.empty() && !host)
            why = "the host has no room for its operands";

        auto failed = [&](CUresult r)
        {
            if (r != CUDA_SUCCESS && why.empty())
                why = std::string("CUDA refused it: ") + cuErrStrLocal(r);
            return r != CUDA_SUCCESS;
        };
        // On the matmul's own stream, and waited for.  cuMemcpyHtoD can return
        // once the host's copy is staged, and dev.stream, which is non-blocking,
        // does not wait for it to land: a matmul launched right after one read
        // the end of nvfp4's scales as they were before it.
        auto upload = [&](CUdeviceptr to, const void *from, size_t bytes)
        {
            if (!failed(cuMemcpyHtoDAsync(to, from, bytes, dev.stream)))
                failed(cuStreamSynchronize(dev.stream));
        };
        const bool touched = why.empty();
        if (touched)
        {
            probe.writeA(host.get(), mm.tn);
            upload(dA, host.get(), probe.aBytes());
            probe.writeB(host.get());
            upload(dB, host.get(), probe.bBytes());
            for (bool ofB : {false, true})
                if (const CUdeviceptr to = ofB ? mm.scaleB : mm.scaleA)
                {
                    const std::vector<uint8_t> scales = probe.scales(ofB);
                    upload(to, scales.data(), scales.size());
                }
        }

        Answer answer;
        for (bool fastest = true; !order.empty(); fastest = false)
        {
            if (why.empty())
            {
                const cublasStatus_t s = cublasLtMatmul(lt, mm.op, mm.alpha, (void *)dA, mm.a, (void *)dB, mm.b,
                                                        mm.beta, (void *)dC, mm.c, (void *)dC, mm.c,
                                                        &heurs[order.front()].algo, (void *)dWS, wsBytes, dev.stream);
                if (s != CUBLAS_STATUS_SUCCESS)
                    why = "cuBLASLt refused it with status " + std::to_string((int)s);
                else if (!failed(cuStreamSynchronize(dev.stream)))
                    failed(cuMemcpyDtoH(host.get(), dC, productBytes));
            }
            const Answer got = why.empty() ? probe.judge(host.get(), mm.cType) : probe.unknown(why);
            if (got.known && got.refusal.empty())
                XPUPEAK_VLOG("cuBLASLt %s, algorithm %d: %s\n", label.c_str(), order.front(), got.summary.c_str());
            else
                XPUPEAK_LOG(Info, "cuBLASLt %s, algorithm %d: %s", label.c_str(), order.front(), got.summary.c_str());
            const bool stands = got.refusal.empty();
            if (fastest || stands)
                answer = got;
            if (stands)
                break;
            // What kept one algorithm's check from running keeps the others'
            // from it.
            if (!got.known)
                order.clear();
            else
                order.erase(order.begin());
        }

        if (touched)
        {
            fillOperands();
            if (mm.scaleA)
                cuMemsetD8Async(mm.scaleA, probe.scaleByte(1.0), mm.scaleABytes, dev.stream);
            if (mm.scaleB)
                cuMemsetD8Async(mm.scaleB, probe.scaleByte(1.0), mm.scaleBBytes, dev.stream);
        }
        return answer;
    };

    // Race the algorithms cuBLASLt offers for `mm`, check the fastest one's
    // answer, time it and emit the row.
    auto runMatmul = [&](const RowText &text, const Dims &dims, const Matmul &mm) -> int
    {
        const std::string label = rowId(dims);

        // Heuristic: ask cuBLASLt for its top-K algo candidates.  The top-1
        // result is an estimator pick, not a measured pick; for some dtypes
        // (notably bf16 on RTX 5060 sm_120) the estimator's top algo is ~50%
        // slower than the measured-best.  We request K candidates, run a
        // short timing pass on each, and use the measured fastest for the
        // full timing run.
        const int kCandidates = 8;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref,
                                             CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));

        cublasLtMatmulHeuristicResult_t heurs[kCandidates] = {};
        int returnedResults = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt, mm.op, mm.a, mm.b, mm.c, mm.c,
            pref, kCandidates, heurs, &returnedResults);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs != CUBLAS_STATUS_SUCCESS || returnedResults == 0)
        {
            blasTest->skip(label, ResultStatus::Unsupported,
                           std::string("unsupported on ") + dev.info.archName, rowOpts(text, dims));
            return 0;
        }

        // Measured algo selection.  An algorithm's first launch is untimed: it
        // also pays for loading the kernel, which on the fast dtypes costs more
        // than the matmul and is each algorithm's own (RTX 5060, int8: one that
        // sustains 149 TOPS raced at 54 with it counted).  Three launches
        // after it rank them as 2.5 s of each does, and the four stay well under
        // a second for all K on a fast dtype.  Skip candidates that fail to
        // launch (CUBLAS_STATUS not SUCCESS within timeCublasLt -- it returns a
        // negative time).
        const unsigned int raceIters = 3;
        double raceUs[kCandidates] = {};
        std::vector<int> order;
        for (int i = 0; i < returnedResults; i++)
        {
            if (timeMatmul(mm, heurs[i].algo, 1) <= 0.0)
                continue;
            raceUs[i] = timeMatmul(mm, heurs[i].algo, raceIters);
            if (raceUs[i] > 0.0)
                order.push_back(i);
        }
        if (order.empty())
        {
            blasTest->skip(label, ResultStatus::Error, "all candidate algos failed", rowOpts(text, dims));
            return -1;
        }
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return raceUs[x] < raceUs[y]; });

        const Answer answer = checkAnswer(RowProbe(dims, text.operands, M, K, N), mm, label, heurs, order);
        if (order.empty())
        {
            blasTest->skip(label, ResultStatus::Unsupported, answer.refusal, rowOpts(text, dims));
            return 0;
        }
        const cublasLtMatmulAlgo_t &best = heurs[order.front()].algo;

        unsigned int warmup = warmupCount > 0 ? warmupCount : 2;
        double per_iter_us = timeMatmul(mm, best, warmup);
        if (per_iter_us <= 0.0)
        {
            blasTest->skip(label, ResultStatus::Error, "timing probe failed", rowOpts(text, dims));
            return -1;
        }

        // BLAS uses a 5 s budget (vs 250 ms for shader-path tests) -- cuBLAS
        // GEMMs aren't subject to the watchdog rules that drive the shader
        // budget, and the longer window stabilises tensor-core throughput.
        unsigned int iters = pickIters(per_iter_us, 5000000u,
                                       forceIters ? specifiedIters : 0);
        double mean_us = timeMatmul(mm, best, iters);

        double rate = flops_per_iter * 1.0e6 / mean_us;
        blasTest->emit(rowId(answer.dims), (float)rate, rowOpts(text, answer.dims, answer.claim));
        return 0;
    };

    auto destroyDescriptors = [&](Matmul &mm)
    {
        if (mm.op)
            cublasLtMatmulDescDestroy(mm.op);
        if (mm.a)
            cublasLtMatrixLayoutDestroy(mm.a);
        if (mm.b)
            cublasLtMatrixLayoutDestroy(mm.b);
        if (mm.c)
            cublasLtMatrixLayoutDestroy(mm.c);
    };
    // Build `mm`'s descriptors and set which operand is transposed; false where
    // cuBLASLt refuses, with nothing left to destroy.
    //
    // TN (TRANSA=T, TRANSB=N) puts the K axis on the contiguous side of
    // both stored A and stored B -- the MMA load pattern tensor-core
    // kernels are tuned around.  Stored A is K x M col-major, B is K x N
    // col-major.  NN is kept for fp32 because cuBLASLt's CUDA-core fp32
    // kernels are better tuned for the NN layout (TN measured ~50% slower
    // for fp32 on RTX 5060).
    auto createDescriptors = [&](Matmul &mm, cudaDataType_t aType, cudaDataType_t bType,
                                 cublasComputeType_t computeType, cudaDataType_t scaleType)
    {
        const uint64_t Arows = mm.tn ? K : M;
        const uint64_t Acols = mm.tn ? M : K;
        if (cublasLtMatmulDescCreate(&mm.op, computeType, scaleType) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&mm.a, aType, Arows, Acols, Arows) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&mm.b, bType, K, N, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&mm.c, mm.cType, M, N, M) != CUBLAS_STATUS_SUCCESS)
        {
            destroyDescriptors(mm);
            return false;
        }
        cublasOperation_t opA = mm.tn ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        return true;
    };

    auto runVariantAB = [&](const RowText &text, const Dims &dims,
                            cudaDataType_t aType, cudaDataType_t bType,
                            cudaDataType_t cType,
                            cublasComputeType_t computeType,
                            cudaDataType_t scaleType,
                            const void *alphaPtr, const void *betaPtr,
                            bool useTN) -> int
    {
        Matmul mm;
        mm.cType = cType;
        mm.alpha = alphaPtr;
        mm.beta = betaPtr;
        mm.tn = useTN;
        if (!createDescriptors(mm, aType, bType, computeType, scaleType))
        {
            blasTest->skip(rowId(dims), ResultStatus::Error, "descriptor create failed", rowOpts(text, dims));
            return -1;
        }
        const int rc = runMatmul(text, dims, mm);
        destroyDescriptors(mm);
        return rc;
    };

    // -----------------------------------------------------------------------
    // Floating-point variants.  All share col-major NN layout; cuBLASLt's
    // heuristic picks the best algo per dtype.  Where a dtype isn't supported
    // by the device's compute capability the heuristic returns 0 results and
    // the runner prints "unsupported on sm_<cc>".
    // -----------------------------------------------------------------------

    // Convenience wrapper: most variants use the same dtype for A and B.
    auto runVariant = [&](const RowText &text, const Dims &dims,
                          cudaDataType_t abType, cudaDataType_t cType,
                          cublasComputeType_t computeType,
                          cudaDataType_t scaleType,
                          const void *alphaPtr, const void *betaPtr,
                          bool useTN) -> int
    {
        return runVariantAB(text, dims, abType, abType, cType, computeType,
                            scaleType, alphaPtr, betaPtr, useTN);
    };

    // Scale-type scalars.  Bit widths MUST match the cublasLtMatmul scaleType:
    //   * R_32F  -> float
    //   * R_16F  -> half (16-bit; we use uint16_t with the IEEE half bit
    //               pattern: 0x3c00 = 1.0, 0x0000 = 0.0)
    //   * R_32I  -> int32
    const float alpha32 = 1.0f, beta32 = 0.0f;
    const double alpha64 = 1.0, beta64 = 0.0;
    const uint16_t alpha16 = 0x3c00, beta16 = 0x0000;
    const int32_t alpha32i = 1, beta32i = 0;

#if defined(XPUPEAK_CUBLASLT_HAS_FP4)
    // Block-scaled FP4 GEMM (Blackwell, CUDA 12.8+).  Both operands are
    // CUDA_R_4F_E2M1 (4-bit e2m1) and carry a companion per-block scale tensor:
    //   * mxfp4 -> 1 UE8M0 scale per 32 elements (OCP MX)
    //   * nvfp4 -> 1 UE4M3 scale per 16 elements (NVIDIA NVFP4)
    // Output is bf16, compute + scale are fp32.  The timed runs bind neutral
    // (==1.0) scale tensors -- their values affect numerics, not throughput.
    // The scale buffers are over-allocated to the operand element count, many
    // times what cuBLASLt reads (RowProbe::scales).  TN layout, like the fp8
    // path.
    auto runVariantFp4 = [&](const RowText &text, const Dims &dims,
                             cublasLtMatmulMatrixScale_t scaleMode,
                             uint8_t neutralScaleByte) -> int
    {
        Matmul mm;
        mm.cType = CUDA_R_16BF;
        mm.alpha = &alpha32;
        mm.beta = &beta32;
        mm.scaleABytes = (size_t)M * K; // upper bound, 1 byte/scale
        mm.scaleBBytes = (size_t)K * N;
        auto freeScales = [&]
        {
            if (mm.scaleA)
                cuMemFree(mm.scaleA);
            if (mm.scaleB)
                cuMemFree(mm.scaleB);
        };
        if (cuMemAlloc(&mm.scaleA, mm.scaleABytes) != CUDA_SUCCESS ||
            cuMemAlloc(&mm.scaleB, mm.scaleBBytes) != CUDA_SUCCESS)
        {
            blasTest->skip(rowId(dims), ResultStatus::Error, "scale buffer alloc failed", rowOpts(text, dims));
            freeScales();
            return -1;
        }
        cuMemsetD8Async(mm.scaleA, neutralScaleByte, mm.scaleABytes, dev.stream);
        cuMemsetD8Async(mm.scaleB, neutralScaleByte, mm.scaleBBytes, dev.stream);

        if (!createDescriptors(mm, CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUBLAS_COMPUTE_32F, CUDA_R_32F))
        {
            blasTest->skip(rowId(dims), ResultStatus::Error, "descriptor create failed", rowOpts(text, dims));
            freeScales();
            return -1;
        }

        // Bind the per-block scale tensors + their mode for A and B.
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &mm.scaleA, sizeof(mm.scaleA));
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &mm.scaleB, sizeof(mm.scaleB));
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        cublasLtMatmulDescSetAttribute(mm.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));

        const int rc = runMatmul(text, dims, mm);
        destroyDescriptors(mm);
        freeScales();
        return rc;
    };
#endif // XPUPEAK_CUBLASLT_HAS_FP4

    // One test for all data types -- integer readings carry their own unit.
    logger::TestSpec spec{"flops",
                          "Peak GEMM rate through NVIDIA's cuBLASLt library, on a large "
                          "square problem.",
                          TestShape::Heterogeneous, "data type"};
    spec.variant = "cuBLASLt";
    spec.dims = {{Dim::Impl, dim::Impl::Cublaslt}};
    // 2: the race used to time each algorithm's first launch, and so its
    // kernel's loading, and could settle on a slower one (RTX 5060: int8 read
    // 133 TOPS against 153 since).
    spec.revision = 2;
    auto test = currentDeviceScope->beginTest(spec);
    blasTest = &test;

        // fp32: full-precision GEMM on CUDA cores.  NN layout -- TN measured ~50%
        // slower for fp32 on RTX 5060 because cuBLASLt's heuristic falls off the
        // tuned kernel set for fp32 + TN.  The tensor cores multiply fp32 only as
        // tf32, and a kernel that used them would fail the row's check.
        runVariant({"fp32", "The tensor cores take fp32 only as tf32, which is the tf32 row."},
                   {{Dim::Dtype, DType::Fp32}},
                   CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F,
                   CUDA_R_32F, &alpha32, &beta32, /*useTN=*/false);

        // fp64: DGEMM on CUDA cores (tensor-core fp64 acceleration kicks in
        // automatically on sm_80+; the heuristic picks the right algo).  NN
        // layout matches fp32 -- DGEMM kernels are tuned for that shape.
        runVariant({"fp64", "Consumer GPUs run it at a small fraction of their fp32 rate."},
                   {{Dim::Dtype, DType::Fp64}},
                   CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F,
                   CUDA_R_64F, &alpha64, &beta64, /*useTN=*/false);

        // tf32: fp32 inputs, but cuBLASLt internally rounds to TF32 and runs on
        // tensor cores (Ampere+).  Inputs/outputs stay fp32.  Some algorithms it
        // offers for this keep the operands at fp32 (one of eight on an RTX 5060,
        // the slowest); the row's check refuses those.
        if (dev.info.tf32GemmSupported)
            runVariant({"tf32", "They come in as fp32, for cuBLASLt to round."},
                       {{Dim::Dtype, DType::Tf32}},
                       CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32,
                       CUDA_R_32F, &alpha32, &beta32, /*useTN=*/true);

        // fp16: half inputs + half output + half compute.  scaleType is R_16F so
        // alpha/beta must be 16-bit half values, not float.
        if (dev.info.fp16Supported)
            // CUBLAS_COMPUTE_16F: an fp16 accumulator, not the usual fp32.
            runVariant({"fp16", ""},
                       {{Dim::Dtype, DType::Fp16}, {Dim::Acc, DType::Fp16}},
                       CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F,
                       CUDA_R_16F, &alpha16, &beta16, /*useTN=*/true);

        // bf16: bf16 inputs + fp32 output + fp32 compute (mixed-precision).
        // bf16 has no native accumulator format -- compute is always fp32.
        // R_32F output matches the dtype combo NVIDIA's published bf16 GEMM
        // peaks are quoted against.
        if (dev.info.bf16Supported)
            runVariant({"bf16", ""},
                       {{Dim::Dtype, DType::Bf16}},
                       CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F,
                       CUDA_R_32F, &alpha32, &beta32, /*useTN=*/true);

        // fp8: cuBLASLt's fp8 matmul requires TN layout; inputs are 1-byte fp8,
        // output is bf16, compute + scale are fp32.  Gated on cc >= 8.9
        // (Ada / Hopper / Blackwell).
        //
        // cuBLASLt does NOT support both A and B being E5M2 -- the heuristic
        // returns 0 results for that combo on every CUDA version we've tested
        // (incl. 13.2 on sm_120).  The supported pairs are:
        //     E4M3 x E4M3   -- canonical "training" fp8 path
        //     E4M3 x E5M2   -- mixed
        //     E5M2 x E4M3   -- mixed (typical inference: e5m2 activations,
        //                              e4m3 weights)
        // The second variant runs E5M2 x E4M3, its id `fp8_e5m2`, to measure
        // the throughput of fp8 paths that include an E5M2 input.  Hardware
        // throughput is the same as E4M3 x E4M3; the asymmetry comes from
        // cuBLASLt's algorithm coverage, not the tensor cores.
        if (dev.info.fp8MmaSupported)
        {
            runVariant({"fp8 E4M3", "E4M3 has more precision than E5M2, and less range."},
                       {{Dim::Dtype, DType::Fp8E4m3}},
                       CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F,
                       CUDA_R_32F, &alpha32, &beta32, /*useTN=*/true);
            // A is E5M2 and B E4M3: the activations' type and the weights'.
            runVariantAB({"fp8 E5M2 x E4M3", "cuBLASLt has no E5M2 x E5M2 GEMM."},
                         {{Dim::Dtype, DType::Fp8E5m2}, {Dim::Weights, DType::Fp8E4m3}},
                         CUDA_R_8F_E5M2, CUDA_R_8F_E4M3, CUDA_R_16BF,
                         CUBLAS_COMPUTE_32F, CUDA_R_32F,
                         &alpha32, &beta32, /*useTN=*/true);
        }

        // mxfp4 / nvfp4: block-scaled 4-bit GEMM on Blackwell tensor cores.
        // Same dtypes the wmma microbench measures (mxfp4 / nvfp4), so
        // gemm@cuBLASLt lines up against matrix-compute@WMMA / mma.sync.  Gated on
        // fp4GemmSupported (all Blackwell) rather than fp4MmaSupported (the
        // consumer-only raw-mma microbench): the library FP4 path runs on
        // datacenter sm_100/103 as well, and self-skips where it can't.
        // Declared outside the #if: both branches below use them.
        const RowText mxf4Text = {"block-scaled fp4 E2M1", "Every 32 values share one scale (OCP MX)."};
        const RowText nvf4Text = {"block-scaled fp4 E2M1", "Every 16 values share one scale (NVFP4)."};
        const Dims mxf4Dims = {{Dim::Dtype, DType::Mxfp4}};
        const Dims nvf4Dims = {{Dim::Dtype, DType::Nvfp4}};
#if defined(XPUPEAK_CUBLASLT_HAS_FP4)
        if (dev.info.fp4GemmSupported)
        {
            // 0x7F = 1.0 in UE8M0 (exponent-only, bias 127);
            // 0x38 = 1.0 in UE4M3 (e4m3, bias 7).
            runVariantFp4(mxf4Text, mxf4Dims,
                          CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, 0x7F);
            runVariantFp4(nvf4Text, nvf4Dims,
                          CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, 0x38);
        }
        else
        {
            blasTest->skip(rowId(mxf4Dims), ResultStatus::Unsupported,
                           std::string("FP4 tensor cores require Blackwell -- unsupported on ") +
                               dev.info.archName,
                           rowOpts(mxf4Text, mxf4Dims));
            blasTest->skip(rowId(nvf4Dims), ResultStatus::Unsupported,
                           std::string("FP4 tensor cores require Blackwell -- unsupported on ") +
                               dev.info.archName,
                           rowOpts(nvf4Text, nvf4Dims));
        }
#else
        blasTest->skip(rowId(mxf4Dims), ResultStatus::Unsupported,
                       "block-scaled FP4 GEMM API not in this cuBLASLt (needs CUDA 12.8+)",
                       rowOpts(mxf4Text, mxf4Dims));
        blasTest->skip(rowId(nvf4Dims), ResultStatus::Unsupported,
                       "block-scaled FP4 GEMM API not in this cuBLASLt (needs CUDA 12.8+)",
                       rowOpts(nvf4Text, nvf4Dims));
#endif

    // Integer variants -- same test, each reading carries its own unit (ops).

    // int8: 1-byte signed inputs, int32 accumulator + output, int32 compute
    // and scale.  cc >= 7.5 (Turing) for IMMA tensor cores.
    if (dev.info.int8GemmSupported)
        runVariant({"int8", ""},
                   {{Dim::Dtype, DType::Int8}},
                   CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I,
                   CUDA_R_32I, &alpha32i, &beta32i, /*useTN=*/true);

    // int4: packed 4-bit signed inputs, int32 accumulator + output.  cc >= 9.0
    // (Hopper) for the IMMA int4 path.  cuBLASLt may refuse this even when the
    // device's compute capability claims support -- the algo heuristic
    // returning 0 results is the canonical "unsupported" signal and we report
    // that line cleanly.
    if (dev.info.int4GemmSupported)
        runVariant({"int4", "cuBLASLt may refuse it even where the hardware claims it."},
                   {{Dim::Dtype, DType::Int4}},
                   CUDA_R_4I, CUDA_R_32I, CUBLAS_COMPUTE_32I,
                   CUDA_R_32I, &alpha32i, &beta32i, /*useTN=*/true);

    cublasLtDestroy(lt);
    cuMemFree(dA);
    cuMemFree(dB);
    cuMemFree(dC);
    cuMemFree(dWS);
    return 0;
}

#endif // ENABLE_CUDA
