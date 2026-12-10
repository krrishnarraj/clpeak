#ifndef XPUPEAK_CPU_KERNELS_IMPL_H
#define XPUPEAK_CPU_KERNELS_IMPL_H

// ===========================================================================
// Per-TU kernel aggregation.  This header is compiled once per feature TU
// (cpu_kernels_tu.cpp, built N times with different -m/-arch flags); it pulls in
// the kernel bodies -- grouped into cohesive headers under kernels/ -- and emits
// this TU's CpuKernelTable from whatever kernels its build flags enabled.
//
//   kernels/base_compute.h    fp32 / fp64 / int32 / int16 / int8 chains + streaming read
//                             (all TUs)
//   kernels/lowp_compute.h    fp16 / bf16-dot / mixed-precision / int8-dot / int16-dot
//                             / fp8-dot (NEON) / bf16-FMA
//   kernels/matrix_compute.h  AMX (int8/bf16/fp16/fp8) + NEON SMMLA/BFMMLA
//   kernels/crypto_compute.h  AES / SHA-256 / SHA-512 / CRC32-C
//   kernels/sve_compute.h     ARM SVE compute + SVE bf16/i8mm matrix + SVE fp8 dot
//   kernels/sme_compute.h     ARM SME ZA outer products + streaming-SVE vectors
//
// cpu_simd.h selects the base SIMD path from the TU's flags, and each advanced
// kernel is #if-gated on the compile-feature macros those flags define, so a
// given TU compiles in only the kernels it can run.  Everything lives in an
// anonymous namespace so each TU gets its own internal copy (no ODR clash, no
// cross-TU inlining).  To add a new TU: give it a kernel body in the matching
// kernels/ header (a new #if block + CPU_HAS_<X>/CPU_MAT_<X> define) and a table
// slot below; then register the TU in CMakeLists.txt + cpu_dispatch.cpp.
// ===========================================================================

#include "cpu_kernels.h"
#include "cpu_simd.h"

#include "kernels/base_compute.h"
#include "kernels/lowp_compute.h"
#include "kernels/matrix_compute.h"
#include "kernels/crypto_compute.h"
#include "kernels/sve_compute.h"
#include "kernels/sme_compute.h"

#ifndef XPUPEAK_ISA_NAME_STR
#define XPUPEAK_ISA_NAME_STR "scalar"
#endif

namespace xpupeak_cpu {
namespace {

using namespace cpu_simd;

// ---- Table builder (this TU's offered kernels) ----------------------------
static const CpuKernelTable *tuTable()
{
  static CpuKernelTable t = [] {
    CpuKernelTable t{};
    t.fp32  = {runFp32Chain,  (double)INNER * F32_NACC * F32_LANES * 2.0};
    t.fp32lat = {runFp32LatChain, (double)INNER * F32_LANES * 2.0};
    t.fp64  = {runFp64Chain,  (double)INNER * F64_NACC * F64_LANES * 2.0};
    t.int32 = {runInt32Chain, (double)INNER * I32_CHAINS * I32_LANES * 2.0};
#if defined(CPU_HAS_INT16_LANE_KERNEL) && (defined(__aarch64__) || defined(_M_ARM64))
    t.int16 = {runInt16Chain, (double)INNER * IL_NACC * I16L_LANES * 2.0};
#elif defined(CPU_HAS_INT16_LANE_KERNEL)
    t.int16 = {runInt16Chain, (double)INNER * I16L_NACC * I16L_LANES * 2.0};
#endif
#ifdef CPU_HAS_INT8_LANE_KERNEL
    t.int8  = {runInt8Chain,  (double)INNER * IL_NACC * I8L_LANES * 2.0};
#endif
    // Divide/sqrt: ops = one divide (or sqrt) per lane per step; the chain's
    // adds are uncounted filler.  intdiv is scalar (1 divide per step).
    t.div32  = {runFp32DivChain,  (double)INNER * DIV_NACC * F32_LANES};
    t.div64  = {runFp64DivChain,  (double)INNER * DIV_NACC * F64_LANES};
    t.sqrt32 = {runFp32SqrtChain, (double)INNER * DIV_NACC * F32_LANES};
    t.sqrt64 = {runFp64SqrtChain, (double)INNER * DIV_NACC * F64_LANES};
    t.intdiv = {runIntDivChain,   (double)INNER * IDIV_NACC};
    t.readsum   = readBufferChecksum;
    t.writefill = writeBufferFill;
    t.copybuf   = copyBufferVec;
#ifdef CPU_HAS_FP16_KERNEL
    t.fp16 = {runFp16Chain, (double)INNER * FP16_NACC * FP16_LANES * 2.0};
#endif
#ifdef CPU_HAS_BF16_KERNEL
    t.bf16 = {runBf16Chain, (double)INNER * BF16_NACC * BF16_FLOPS_PER_INSTR};
#endif
#ifdef CPU_HAS_MP_KERNEL
    t.mp = {runMpChain, (double)INNER * MP_NACC * MP_OPS_PER_STEP};
#endif
#ifdef CPU_HAS_INT8DP_KERNEL
    t.int8dp = {runInt8DpChain, (double)INNER * I8_NACC * I8_OPS_PER_INSTR};
#ifdef CPU_HAS_INT8DP_FORMS
    t.int8dp.form  = kInt8DpForm;
    t.int8dp.alts  = kInt8DpAlts;
    t.int8dp.nAlts = (int)(sizeof(kInt8DpAlts) / sizeof(kInt8DpAlts[0]));
#endif
#endif
#ifdef CPU_HAS_INT16DP_KERNEL
    t.int16dp = {runInt16DpChain, (double)INNER * I16_NACC * I16_OPS_PER_INSTR};
#endif
#ifdef CPU_HAS_FP8DP_KERNEL
    t.fp8dp = {runFp8DpChain, (double)INNER * FP8_NACC * FP8_OPS_PER_INSTR};
#endif
#ifdef CPU_MAT_INT8_KERNEL
    t.mat_int8 = {runMatInt8Chain, (double)INNER * MAT_I8_OPS_PER_K};
#endif
#ifdef CPU_MAT_FP_KERNEL
    t.mat_fp = {runMatFpChain, (double)INNER * MAT_FP_OPS_PER_K};
#endif
#ifdef CPU_MAT_FP16_KERNEL
    t.mat_fp16 = {runMatFp16Chain, (double)INNER * MAT_FP16_OPS_PER_K};
#endif
#ifdef CPU_MAT_FP8_KERNEL
    t.mat_fp8 = {runMatFp8Chain, (double)INNER * MAT_FP8_OPS_PER_K};
#endif
#ifdef CPU_HAS_BF16FMA_KERNEL
    t.bf16fma = {runBf16FmaChain, (double)INNER * BF16FMA_NACC * BF16FMA_LANES * 2.0};
#endif
    // Crypto/hash kernels: opsPerIter is BYTES per outer iteration (-> GB/s).
#ifdef CPU_HAS_AES_KERNEL
    t.aes = {runAesChain, (double)INNER * AES_NACC * AES_BLOCK_BYTES};
#endif
#ifdef CPU_HAS_VAES_KERNEL
    t.aes = {runVaesChain, (double)INNER * VAES_NACC * VAES_BLOCK_BYTES};
#endif
#ifdef CPU_HAS_SHA256_KERNEL
    t.sha256 = {runSha256Chain, (double)INNER * SHA256_NSTR * SHA256_BLOCK_BYTES};
#endif
#ifdef CPU_HAS_SHA512_KERNEL
    t.sha512 = {runSha512Chain, (double)INNER * SHA512_NSTR * SHA512_BLOCK_BYTES};
#endif
#ifdef CPU_HAS_CRC32C_KERNEL
    t.crc32c = {runCrc32cChain, (double)INNER * CRC_NACC * CRC_OP_BYTES};
#endif
    // SVE overrides (vector-length-agnostic; ops derived from the runtime VL).
    // These win over the NEON base/advanced kernels the SVE TUs also compile:
    // a +sve TU still carries the NEON f32v path, but we want the SVE variant.
#ifdef CPU_HAS_SVE_KERNELS
    {
      const double w = (double)svcntw();   // 32-bit lanes at the running VL
      const double d = (double)svcntd();   // 64-bit lanes
      // bytes -- only used by the bf16/i8mm matrix ops-per-instr below, which the
      // plain `sve` TU doesn't compile, so mark maybe_unused to avoid a warning.
      [[maybe_unused]] const double bcnt = (double)svcntb();
      t.sveVLBytes = (int)svcntb();
      t.fp32   = {runSveFp32Chain,   (double)INNER * SVE_NACC_FP  * w * 2.0};
      t.fp32lat = {runSveFp32LatChain, (double)INNER * w * 2.0};
      t.fp64   = {runSveFp64Chain,   (double)INNER * SVE_NACC_FP  * d * 2.0};
      t.int32  = {runSveInt32Chain,  (double)INNER * SVE_NACC_FP  * w * 2.0};
      t.int16  = {runSveInt16Chain,  (double)INNER * SVE_NACC_FP  * (double)svcnth() * 2.0};
      t.int8   = {runSveInt8Chain,   (double)INNER * SVE_NACC_FP  * (double)svcntb() * 2.0};
      t.int8dp = {runSveInt8DpChain, (double)INNER * SVE_NACC_DOT * w * 8.0};
      t.int16dp = {runSveInt16DpChain, (double)INNER * SVE_NACC_DOT * d * 8.0};
      t.div32  = {runSveFp32DivChain,  (double)INNER * SVE_NACC_DIV * w};
      t.div64  = {runSveFp64DivChain,  (double)INNER * SVE_NACC_DIV * d};
      t.sqrt32 = {runSveFp32SqrtChain, (double)INNER * SVE_NACC_DIV * w};
      t.sqrt64 = {runSveFp64SqrtChain, (double)INNER * SVE_NACC_DIV * d};
#ifdef CPU_HAS_SVE_BF16_KERNEL
      t.bf16   = {runSveBf16Chain,    (double)INNER * SVE_NACC_DOT * w * 4.0};
      t.mat_fp = {runSveMatBf16Chain, (double)INNER * SVE_NACC_DOT * bcnt * 2.0};
#endif
#ifdef CPU_HAS_SVE_I8MM_KERNEL
      t.mat_int8 = {runSveMatInt8Chain, (double)INNER * SVE_NACC_DOT * bcnt * 4.0};
#endif
#ifdef CPU_HAS_SVE_FP8DP_KERNEL
      t.fp8dp = {runSveFp8DpChain, (double)INNER * SVE_NACC_DOT * w * 8.0};
#endif
    }
#endif
    // SME (streaming-VL-agnostic; ops derived from the runtime *streaming* VL
    // via the svcnts* forms, which are readable from this non-streaming code).
    // Only ever reached when the running host has SME -- the dispatcher calls
    // this TU's accessor under an f.sme guard.  Per instruction: an outer
    // product updates a (SVL/esize)^2 ZA tile; widening forms do a 2-way
    // (bf16/fp16, SME2 int16) or 4-way (int8, I16I64 int16) dot per element.
    // x4 (or x8 for the 64-bit tiles) chained accumulator tiles per k-step,
    // mirroring the AMX 4-tile pattern.
#ifdef CPU_HAS_SME_KERNELS
    {
      const double w = (double)svcntsw();   // 32-bit lanes at the streaming VL
      const double d = (double)svcntsd();   // 64-bit lanes
      t.smeSVLBytes = (int)svcntsb();
      t.mat_fp32  = {runSmeMatFp32Chain, (double)INNER * 4.0 * w * w * 2.0};
      t.mat_fp    = {runSmeMatBf16Chain, (double)INNER * 4.0 * w * w * 4.0};
      t.mat_fp16  = {runSmeMatFp16Chain, (double)INNER * 4.0 * w * w * 4.0};
      t.mat_int8  = {runSmeMatInt8Chain, (double)INNER * 4.0 * w * w * 8.0};
      t.ssve_fp32 = {runSsveFp32Chain,   (double)INNER * SME_NACC_FP * w * 2.0};
      t.ssve_fp64 = {runSsveFp64Chain,   (double)INNER * SME_NACC_FP * d * 2.0};
      t.ssve_int16 = {runSsveInt16Chain, (double)INNER * SME_NACC_FP * (double)svcntsh() * 2.0};
      t.ssve_int8  = {runSsveInt8Chain,  (double)INNER * SME_NACC_FP * (double)svcntsb() * 2.0};
      // SDOT: four MACs (8 ops) per 32-bit (int8) or 64-bit (int16) lane.
      t.ssve_int8dp  = {runSsveInt8DpChain,  (double)INNER * SME_NACC_FP * w * 8.0};
      t.ssve_int16dp = {runSsveInt16DpChain, (double)INNER * SME_NACC_FP * d * 8.0};
#ifdef CPU_MAT_F64_KERNEL
      t.mat_fp64  = {runSmeMatFp64Chain, (double)INNER * 8.0 * d * d * 2.0};
#endif
      // int16: a 4-way dot (8 ops) per int64 element over 8 tiles, or SME2's
      // 2-way dot (4 ops) per int32 element over 4.
#ifdef CPU_MAT_I16I64_KERNEL
      t.mat_int16_i64 = {runSmeMatInt16I64Chain, (double)INNER * 8.0 * d * d * 8.0};
#endif
#ifdef CPU_MAT_I16_KERNEL
      t.mat_int16     = {runSmeMatInt16Chain,    (double)INNER * 4.0 * w * w * 4.0};
#endif
    }
#endif
    t.isaName = XPUPEAK_ISA_NAME_STR;
    return t;
  }();
  return &t;
}

} // anonymous namespace
} // namespace xpupeak_cpu

#endif // XPUPEAK_CPU_KERNELS_IMPL_H
