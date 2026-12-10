#ifndef XPUPEAK_CPU_KERN_LOWP_COMPUTE_H
#define XPUPEAK_CPU_KERN_LOWP_COMPUTE_H

#ifdef ENABLE_CPU

// ===========================================================================
// Low-/mixed-precision compute chains: fp16 FMA, bf16 dot, mixed-precision
// (fp16xfp16+fp32 FMLAL), int8 dot product, and the AVX10.2 native bf16 vector
// FMA.  Each kernel is #if-gated on a specific compile feature, so a dedicated
// feature TU enables exactly one path per dtype.  Guarded as a whole by
// XPUPEAK_CORE_ONLY (passed to MSVC cl.exe TUs, whose coarse /arch:AVX512 can't
// isolate sub-features) so a core-AVX-512 binary never emits VNNI/BF16/FP16 it
// might lack at runtime.  To add a new low-precision dtype: add its #if block +
// a CPU_HAS_<X>_KERNEL define here, then wire the slot in the table builder.
// ===========================================================================

#include "cpu_kernels.h"
#include "cpu_simd.h"

#include <cstring>

#ifndef XPUPEAK_CORE_ONLY

namespace xpupeak_cpu {
namespace {

// ---- FP16 native FMA -------------------------------------------------------
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define CPU_HAS_FP16_KERNEL 1
// Self-quadratic acc = acc + acc*acc, same shape (and rationale) as the NEON
// fp32/fp64 chains in base_compute.h: FMLA is destructive on the addend, so
// the affine acc*b+c form costs a MOV per FMLA on cores without move
// elimination (Neoverse/Oryon).  From acc0 in (-1,0) the value decays toward 0
// and freezes near ~-5e-4 in fp16 (once acc^2 < ulp/2) -- always normal.
static constexpr int FP16_LANES = 8, FP16_NACC = 16;
static double runFp16Chain(uint64_t outer)
{
  float16x8_t acc[FP16_NACC];
  volatile float vseed = -0.5f;
  const float seed = vseed;
  for (int j = 0; j < FP16_NACC; j++) acc[j] = vdupq_n_f16((float16_t)(seed + 0.01f * j));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < FP16_NACC; j++) acc[j] = vfmaq_f16(acc[j], acc[j], acc[j]);
    }
  float16x8_t s = acc[0];
  for (int j = 1; j < FP16_NACC; j++) s = vaddq_f16(s, acc[j]);
  float16_t tmp[8]; vst1q_f16(tmp, s);
  double r = 0.0; for (int k = 0; k < 8; k++) r += (double)tmp[k];
  return r;
}
#elif defined(__AVX512FP16__)
#define CPU_HAS_FP16_KERNEL 1
static constexpr int FP16_LANES = 32, FP16_NACC = 16;
static double runFp16Chain(uint64_t outer)
{
  __m512h acc[FP16_NACC];
  // Volatile-seed b and c exactly like the generic fp32/fp64 chains.  As
  // compile-time constants, -ffast-math closes the affine recurrence -- N
  // steps of acc = acc*b + c fold to acc*b^N + const -- deleting most of the
  // FMAs while opsPerIter still counts them.  Caught on a Granite Rapids Xeon
  // (Windows CI): the row read 729.9 GFLOPS ST, a fp16/fp32 ratio of 3.09x
  // against a hardware maximum of 2.00x, and above the 2x512-bit FMA ceiling
  // at every plausible clock.  The ARM fp16 chain dodges this a different way
  // (self-quadratic, no coefficients at all).
  volatile float vb = 0.9995f, vc = 0.001f;
  const __m512h b = _mm512_set1_ph((_Float16)vb);
  const __m512h c = _mm512_set1_ph((_Float16)vc);
  for (int j = 0; j < FP16_NACC; j++) acc[j] = _mm512_set1_ph((_Float16)(0.1f * (j + 1)));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < FP16_NACC; j++) acc[j] = _mm512_fmadd_ph(acc[j], b, c);
    }
  __m512h s = acc[0];
  for (int j = 1; j < FP16_NACC; j++) s = _mm512_add_ph(s, acc[j]);
  _Float16 tmp[32]; _mm512_storeu_ph(tmp, s);
  double r = 0.0; for (int k = 0; k < 32; k++) r += (double)tmp[k];
  return r;
}
#endif

// ---- BF16 dot --------------------------------------------------------------
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_BF16)
#define CPU_HAS_BF16_KERNEL 1
static constexpr int BF16_NACC = 16, BF16_FLOPS_PER_INSTR = 16;
static double runBf16Chain(uint64_t outer)
{
  float32x4_t acc[BF16_NACC];
  const bfloat16x4_t lo = vcvt_bf16_f32(vdupq_n_f32(1.0001f));
  const bfloat16x8_t a  = vcombine_bf16(lo, lo);
  const bfloat16x8_t b  = vcombine_bf16(lo, lo);
  for (int j = 0; j < BF16_NACC; j++) acc[j] = vdupq_n_f32(0.0f);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < BF16_NACC; j++) acc[j] = vbfdotq_f32(acc[j], a, b);
    }
  float32x4_t s = acc[0];
  for (int j = 1; j < BF16_NACC; j++) s = vaddq_f32(s, acc[j]);
  return (double)vaddvq_f32(s);
}
#elif defined(__AVX512BF16__)
#define CPU_HAS_BF16_KERNEL 1
static constexpr int BF16_NACC = 16, BF16_FLOPS_PER_INSTR = 64;
static double runBf16Chain(uint64_t outer)
{
  __m512 acc[BF16_NACC];
  const __m512bh a = _mm512_cvtne2ps_pbh(_mm512_set1_ps(1.0001f), _mm512_set1_ps(1.0001f));
  const __m512bh b = a;
  for (int j = 0; j < BF16_NACC; j++) acc[j] = _mm512_setzero_ps();
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < BF16_NACC; j++) acc[j] = _mm512_dpbf16_ps(acc[j], a, b);
    }
  __m512 s = acc[0];
  for (int j = 1; j < BF16_NACC; j++) s = _mm512_add_ps(s, acc[j]);
  return (double)_mm512_reduce_add_ps(s);
}
#endif

// ---- Mixed precision (fp16 mul -> fp32 acc, widening FMLA) ------------------
#if (defined(__ARM_FEATURE_FP16FML) || defined(__ARM_FEATURE_FP16_FML)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define CPU_HAS_MP_KERNEL 1
static constexpr int MP_NACC = 24, MP_OPS_PER_STEP = 16;  // 2 FMLAL x 4 lanes x (mul + add)
static double runMpChain(uint64_t outer)
{
  float32x4_t acc[MP_NACC];
  // FMLAL can only *add* to the fp32 accumulator (its operands are fp16), so a
  // pure-FMLAL chain `acc += m*b` is a LINEAR function of the iteration count and
  // -ffast-math closes it into `acc += N*m*b`, deleting every FMLAL -> a peak that
  // beats the impossible fp16 ceiling (mp must be <= ~0.5x fp16, FMLAL doing half
  // the flops/instr).  A live-operand recurrence, distinct per-chain coefficients,
  // and even an asm("+w") barrier all FAILED on the aarch64 server clang -- the
  // work stays *linear*, so it's always close-form-able.  The robust fix is the
  // fp16 chain's trick: feed the accumulator back as a MULTIPLICAND so the
  // recurrence is genuinely NONLINEAR (no closed form exists).
  //
  // It feeds back with no conversion.  The high 16 bits of an fp32 are its
  // bfloat16, and read as an fp16 they are an ordinary number (2.0f's read 2.0,
  // 1e-3f's ~0.8; Inf or NaN only from 2^121 up), so each FMLAL multiplies by
  // element 1 or 3 of its own accumulator's register -- the high halves of fp32
  // lanes 0 and 1 -- and the loop is FMLALs and nothing else.  Narrowing instead
  // (vcvt_f16_f32, which clang fills a vector with as FCVTN + FCVTN2) put two
  // uncounted conversions in every step, and a Cortex-X4 issues FCVTN once a
  // cycle on two of its four pipes: mp read 23 GFLOPS there against 101 fp32,
  // where FMLAL runs at the fp32 rate.
  //
  // Each source lane pulls itself back toward zero (negative self coefficient,
  // small positive cross term), so the values settle into a small orbit around
  // zero: normal, finite, and never frozen.
  //
  // 24 chains: an element operand gets no fast forwarding on the X4, and an fp32
  // result read as fp16 is a precision change besides, so a self-fed step costs
  // ~5 cycles and 16 chains would leave the four pipes a fifth idle.  The element
  // register must be v0-v15, so chains 16-23 read the lanes of chains 0-7 rather
  // than their own -- still values with no closed form.
  // Low half pairs with element 1 (lane 0's high bits), high half with element 3.
  static const float16_t kCoef[8] = {
      (float16_t)-0.0009765625f, (float16_t)0.0001220703125f, (float16_t)-0.00048828125f,
      (float16_t)0.000244140625f, (float16_t)0.0001220703125f, (float16_t)-0.0009765625f,
      (float16_t)0.00048828125f, (float16_t)-0.000244140625f};
  const float16x8_t c = vld1q_f16(kCoef);
  volatile float vseed = 0.75f;
  const float seed = vseed;
  for (int j = 0; j < MP_NACC; j++) acc[j] = vdupq_n_f32(seed + 0.01f * j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < MP_NACC; j++)
        acc[j] = vfmlalq_laneq_low_f16(acc[j], c, vreinterpretq_f16_f32(acc[j % 16]), 1);
      CPU_UNROLL_FULL
      for (int j = 0; j < MP_NACC; j++)
        acc[j] = vfmlalq_laneq_high_f16(acc[j], c, vreinterpretq_f16_f32(acc[j % 16]), 3);
    }
  float32x4_t s = acc[0];
  for (int j = 1; j < MP_NACC; j++) s = vaddq_f32(s, acc[j]);
  return (double)vaddvq_f32(s);
}
#endif

// ---- INT8 dot product ------------------------------------------------------
#if defined(__AVX512VNNI__)
#define CPU_HAS_INT8DP_KERNEL 1
static constexpr int I8_NACC = 16, I8_OPS_PER_INSTR = 128;
static double runInt8DpChain(uint64_t outer)
{
  __m512i acc[I8_NACC];
  const __m512i a = _mm512_set1_epi8((char)3);
  const __m512i b = _mm512_set1_epi8((char)5);
  for (int j = 0; j < I8_NACC; j++) acc[j] = _mm512_setzero_si512();
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I8_NACC; j++) acc[j] = _mm512_dpbusd_epi32(acc[j], a, b);
    }
  __m512i s = acc[0];
  for (int j = 1; j < I8_NACC; j++) s = _mm512_add_epi32(s, acc[j]);
  return (double)_mm512_reduce_add_epi32(s);
}
#elif defined(__AVXVNNI__)
#define CPU_HAS_INT8DP_KERNEL 1
static constexpr int I8_NACC = 12, I8_OPS_PER_INSTR = 64;
static double runInt8DpChain(uint64_t outer)
{
  __m256i acc[I8_NACC];
  const __m256i a = _mm256_set1_epi8((char)3);
  const __m256i b = _mm256_set1_epi8((char)5);
  for (int j = 0; j < I8_NACC; j++) acc[j] = _mm256_setzero_si256();
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I8_NACC; j++) acc[j] = _mm256_dpbusd_epi32(acc[j], a, b);
    }
  __m256i sAll = acc[0];
  for (int j = 1; j < I8_NACC; j++) sAll = _mm256_add_epi32(sAll, acc[j]);
  __m128i lo = _mm256_castsi256_si128(sAll);
  __m128i hi = _mm256_extracti128_si256(sAll, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return (double)_mm_cvtsi128_si32(lo);
}
#elif defined(__AVXVNNIINT8__)
// 256-bit AVX-VNNI-INT8: signed×signed int8 dot (VPDPBSSD).  Same throughput as
// AVX-VNNI's VPDPBUSD but a distinct ISA row (Zen 6, Lunar Lake, Arrow Lake+).
#define CPU_HAS_INT8DP_KERNEL 1
static constexpr int I8_NACC = 12, I8_OPS_PER_INSTR = 64;
static double runInt8DpChain(uint64_t outer)
{
  __m256i acc[I8_NACC];
  const __m256i a = _mm256_set1_epi8((char)3);
  const __m256i b = _mm256_set1_epi8((char)5);
  for (int j = 0; j < I8_NACC; j++) acc[j] = _mm256_setzero_si256();
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I8_NACC; j++) acc[j] = _mm256_dpbssd_epi32(acc[j], a, b);
    }
  __m256i sAll = acc[0];
  for (int j = 1; j < I8_NACC; j++) sAll = _mm256_add_epi32(sAll, acc[j]);
  __m128i lo = _mm256_castsi256_si128(sAll);
  __m128i hi = _mm256_extracti128_si256(sAll, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return (double)_mm_cvtsi128_si32(lo);
}
#elif defined(__ARM_FEATURE_DOTPROD)
#define CPU_HAS_INT8DP_KERNEL 1
#define CPU_HAS_INT8DP_FORMS 1
static constexpr int I8_NACC = 16, I8_OPS_PER_INSTR = 32;
// SDOT runs in four spellings, raced per reading (ChainVariant::alts).  A
// Cortex-X4 read 200 GOPS one-thread with the first against 802 for SMMLA,
// which does twice SDOT's work per instruction -- half the rate its
// optimization guide gives (both four a cycle, accumulate latency one), from a
// loop of nothing but SDOTs.  Nothing in the guide says which change of shape
// recovers it, so each runs:
//   - 16 accumulators, every dot multiplying the same two registers;
//   - 28 of them, should the latency be longer than listed;
//   - four a x four b registers, so no two dots of a step share both operands
//     and no four consecutive dots read one register;
//   - each dot multiplying its accumulator's own bytes (a bit-cast): operands
//     that change every step, like real data.
enum class I8Form { OnePair, Pairs16, Carried };
template <int NACC, I8Form F>
static double runInt8DpForm(uint64_t outer)
{
  int32x4_t acc[NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  int8x16_t a[4], b[4];
  for (int i = 0; i < 4; i++)
  {
    a[i] = vdupq_n_s8((int8_t)(seed + i));
    b[i] = vdupq_n_s8((int8_t)(seed + 2 + i));
  }
  for (int j = 0; j < NACC; j++) acc[j] = vdupq_n_s32(F == I8Form::Carried ? seed + j : 0);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < NACC; j++)
      {
        if (F == I8Form::OnePair)
          acc[j] = vdotq_s32(acc[j], a[0], b[0]);
        else if (F == I8Form::Pairs16)  // a Latin square over the 4 x 4 pairs
          acc[j] = vdotq_s32(acc[j], a[j & 3], b[((j & 3) + (j >> 2)) & 3]);
        else
          acc[j] = vdotq_s32(acc[j], vreinterpretq_s8_s32(acc[j]), b[0]);
      }
    }
  int32x4_t s = acc[0];
  for (int j = 1; j < NACC; j++) s = vaddq_s32(s, acc[j]);
  return (double)vaddvq_s32(s);
}
static double runInt8DpChain(uint64_t outer) { return runInt8DpForm<I8_NACC, I8Form::OnePair>(outer); }
static const char *const kInt8DpForm = "16 accumulators, one operand pair";
static const ChainVariant kInt8DpAlts[] = {
    {runInt8DpForm<28, I8Form::OnePair>, (double)INNER * 28 * I8_OPS_PER_INSTR,
     "28 accumulators, one operand pair"},
    {runInt8DpForm<I8_NACC, I8Form::Pairs16>, (double)INNER * I8_NACC * I8_OPS_PER_INSTR,
     "16 accumulators, 16 operand pairs"},
    {runInt8DpForm<24, I8Form::Carried>, (double)INNER * 24 * I8_OPS_PER_INSTR,
     "24 accumulators, operands from the accumulators"},
};
#endif

// ---- INT16 dot product (x86) ------------------------------------------------
// VPDPWSSD (2-way signed int16 dot -> int32) has shipped with VNNI since
// Cascade Lake / Alder Lake; AVX-VNNI-INT16 (Diamond Rapids, Nova Lake) adds
// the mixed-sign forms (VPDPWSUD etc.) as a separate CPUID feature.
//
// Unlike the int8 VPDPBUSD (opaque to the optimizer), clang MODELS the int16
// dot's semantics: with constant operands `acc += dot(a,b)` is linear in the
// iteration count and instcombine strength-reduced 4 unrolled 512-bit VPDPWSSD
// into 1 VPDPWSSD + 3 VPADDD (observed) -- the same collapse class as the ARM
// FMLAL `mp` chain.  Same fix: make the recurrence NONLINEAR by feeding the
// accumulator back as the multiplicand, `acc = dp(acc, acc, b)` (no closed
// form; int wraparound keeps it bounded and is well-defined for intrinsics),
// with a volatile-seeded initial acc so it can't constant-propagate.
#if defined(__AVX512VNNI__)
#define CPU_HAS_INT16DP_KERNEL 1
static constexpr int I16_NACC = 16, I16_OPS_PER_INSTR = 64;
static double runInt16DpChain(uint64_t outer)
{
  __m512i acc[I16_NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  const __m512i b = _mm512_set1_epi16(5);
  for (int j = 0; j < I16_NACC; j++) acc[j] = _mm512_set1_epi32(seed + j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I16_NACC; j++) acc[j] = _mm512_dpwssd_epi32(acc[j], acc[j], b);
    }
  __m512i s = acc[0];
  for (int j = 1; j < I16_NACC; j++) s = _mm512_add_epi32(s, acc[j]);
  return (double)_mm512_reduce_add_epi32(s);
}
#elif defined(__AVXVNNI__)
#define CPU_HAS_INT16DP_KERNEL 1
static constexpr int I16_NACC = 12, I16_OPS_PER_INSTR = 32;
static double runInt16DpChain(uint64_t outer)
{
  __m256i acc[I16_NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  const __m256i b = _mm256_set1_epi16(5);
  for (int j = 0; j < I16_NACC; j++) acc[j] = _mm256_set1_epi32(seed + j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I16_NACC; j++) acc[j] = _mm256_dpwssd_avx_epi32(acc[j], acc[j], b);
    }
  __m256i sAll = acc[0];
  for (int j = 1; j < I16_NACC; j++) sAll = _mm256_add_epi32(sAll, acc[j]);
  __m128i lo = _mm256_castsi256_si128(sAll);
  __m128i hi = _mm256_extracti128_si256(sAll, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return (double)_mm_cvtsi128_si32(lo);
}
#elif defined(__AVXVNNIINT16__)
// The AVX-VNNI-INT16 TU: mixed-sign VPDPWSUD (its distinct contribution --
// the ssd form already rides in the VNNI TUs above).  Same rate, own ISA row.
// GCC's avxvnniint16intrin.h names it _mm256_dpwsud_avx_epi32 (14 and later);
// clang has only Intel's bare name, which newer GCC also answers to but only
// through a macro in its AVX10.2 header -- GCC 14 has no such header.
#define CPU_HAS_INT16DP_KERNEL 1
#if defined(__clang__)
#define CPU_MM256_DPWSUD _mm256_dpwsud_epi32
#else
#define CPU_MM256_DPWSUD _mm256_dpwsud_avx_epi32
#endif
static constexpr int I16_NACC = 12, I16_OPS_PER_INSTR = 32;
static double runInt16DpChain(uint64_t outer)
{
  __m256i acc[I16_NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  const __m256i b = _mm256_set1_epi16(5);
  for (int j = 0; j < I16_NACC; j++) acc[j] = _mm256_set1_epi32(seed + j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I16_NACC; j++) acc[j] = CPU_MM256_DPWSUD(acc[j], acc[j], b);
    }
  __m256i sAll = acc[0];
  for (int j = 1; j < I16_NACC; j++) sAll = _mm256_add_epi32(sAll, acc[j]);
  __m128i lo = _mm256_castsi256_si128(sAll);
  __m128i hi = _mm256_extracti128_si256(sAll, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return (double)_mm_cvtsi128_si32(lo);
}
#endif

// ---- FP8 dot product (ARM FEAT_FP8DOT4) --------------------------------------
// Native fp8 4-way dot -> fp32 (FDOT), first shipped by NVIDIA Vera.  The fpm_t
// operand programs the FPMR format register.  Clang 21 writes it once per pass
// of the unrolled inner loop, then issues FP8_NACC x CPU_UNROLL_K back-to-back
// fdot (verified; the msr is not hoisted out of the loop).  The clangs without
// the ACLE macro below set it before every fdot, so the CMake probe demands the
// macro (see src/cpu/CMakeLists.txt).  Inputs are the nonzero constant 0x38
// (0.5 in e5m2, the format __arm_fpm_init() selects); throughput is
// format-independent, and like the int8/bf16 dot chains the intrinsic is opaque
// enough that the accumulate loop isn't scalar-evolved -- re-verify with
// objdump on new clangs.
#if defined(__ARM_FEATURE_FP8DOT4)
#define CPU_HAS_FP8DP_KERNEL 1
static constexpr int FP8_NACC = 16, FP8_OPS_PER_INSTR = 32;  // 4 lanes x (4 mul + 4 add)
static double runFp8DpChain(uint64_t outer)
{
  const fpm_t fpm = __arm_fpm_init();
  const mfloat8x16_t a = vreinterpretq_mf8_u8(vdupq_n_u8(0x38));
  const mfloat8x16_t b = a;
  float32x4_t acc[FP8_NACC];
  for (int j = 0; j < FP8_NACC; j++) acc[j] = vdupq_n_f32(0.0f);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < FP8_NACC; j++) acc[j] = vdotq_f32_mf8_fpm(acc[j], a, b, fpm);
    }
  float32x4_t s = acc[0];
  for (int j = 1; j < FP8_NACC; j++) s = vaddq_f32(s, acc[j]);
  return (double)vaddvq_f32(s);
}
#endif

// ---- AVX10.2 native bf16 vector FMA (full-rate, not a dot) ------------------
// Distinct from the AVX512-BF16 dot path: VFMADD*PBF16 does a real bf16 multiply-
// add at full 512-bit vector rate (32 lanes).  Same affine chain as fp16; b must
// not round to 1.0 in bf16 (0.98828 is exact and distinct).
#if defined(__AVX10_2_512__)
#define CPU_HAS_BF16FMA_KERNEL 1
static constexpr int BF16FMA_LANES = 32, BF16FMA_NACC = 16;
static double runBf16FmaChain(uint64_t outer)
{
  __m512bh acc[BF16FMA_NACC];
  const __m512bh b = _mm512_set1_pbh((__bf16)0.98828f);
  const __m512bh c = _mm512_set1_pbh((__bf16)0.0117f);
  for (int j = 0; j < BF16FMA_NACC; j++) acc[j] = _mm512_set1_pbh((__bf16)(0.1f * (j + 1)));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < BF16FMA_NACC; j++) acc[j] = _mm512_fmadd_pbh(acc[j], b, c);
    }
  __m512bh s = acc[0];
  for (int j = 1; j < BF16FMA_NACC; j++) s = _mm512_add_pbh(s, acc[j]);
  // Reduce via a raw bf16->fp32 widening (no cast intrinsic takes __m512bh whole).
  uint16_t tmp[32]; std::memcpy(tmp, &s, sizeof(tmp));
  double r = 0.0;
  for (int i = 0; i < 32; i++)
  { uint32_t u = (uint32_t)tmp[i] << 16; float f; std::memcpy(&f, &u, sizeof(f)); r += (double)f; }
  return r;
}
#endif

} // anonymous namespace
} // namespace xpupeak_cpu

#endif // XPUPEAK_CORE_ONLY

// ---- INT8 / INT16 dot product on x86 without VNNI ----------------------------
// Before VNNI an x86 dot product is a sequence of core instructions, so this
// block sits outside the XPUPEAK_CORE_ONLY guard (cl.exe's core-only TUs build
// it too), and it fills a slot only where no dot instruction above already did
// (the VNNI TUs keep theirs).
//
//   int16: PMADDWD (two 16-bit products summed into each 32-bit lane) + PADDD
//          into the accumulator -- the two instructions VPDPWSSD fuses.
//   int8:  PMADDUBSW (unsigned x signed byte pairs summed into 16 bits, which
//          SATURATE) + PMADDWD against ones (pairs of those into 32 bits) +
//          PADDD -- three instructions for what VPDPBUSD does in one.
//
// Ops are counted as the VNNI kernels count them -- int16 2 MACs = 4 ops per
// 32-bit lane, int8 4 MACs = 8 -- so the rows compare; PMADDWD's multiply by
// one is not arithmetic the dot needs, and is not counted.
//
// Shape: P product registers, each fed back through its own multiplies
// (p = PMADDWD(p, b); int8: p = PMADDWD(PMADDUBSW(p, b), ones)), summed into Q
// shared accumulators (q += p).  Every instruction stays on a loop-carried path
// and the recurrence has no closed form, so clang -- which models both
// instructions and would hoist them off constant operands -- cannot shrink it;
// b and the ones come from a volatile so no splat-constant rewrite applies.
// The split also suits the destructive two-operand SSE encodings: each
// instruction overwrites the register the next one reads, so the 128-bit loop
// needs no register copies (`acc += dot(acc, b)` would need a MOVDQA a step).
// P covers the multiplies' latency x throughput on the widest core (Intel: two
// a clock, 5 cycles each, int8 chaining two), Q the PADDD chains, all within
// 16 registers (32 for AVX-512).
//
// cl.exe defines __AVX2__ / __AVX512BW__ under /arch but no SSE macros: its
// SSE2 is _M_X64 (or _M_IX86_FP >= 2), and SSSE3 is safe only in its core-only
// tier TUs, which dispatch enters on SSE4.2 and up.  clang-cl defines the GNU
// macros and enforces target features, so it must come in through those.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER) && !defined(__clang__)
#define CPU_IDOT_MSVC 1
#endif
#if defined(__AVX512BW__)
#define CPU_IDOT_LANES 16
#elif defined(__AVX2__)
#define CPU_IDOT_LANES 8
#elif defined(__SSE2__) || \
    (defined(CPU_IDOT_MSVC) && (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
#define CPU_IDOT_LANES 4
#if defined(__SSSE3__) || (defined(CPU_IDOT_MSVC) && defined(XPUPEAK_CORE_ONLY))
#define CPU_IDOT_SSSE3 1
#endif
#endif
#endif

#if defined(CPU_IDOT_LANES) && \
    (!defined(CPU_HAS_INT16DP_KERNEL) || !defined(CPU_HAS_INT8DP_KERNEL))

namespace xpupeak_cpu {
namespace {

#if CPU_IDOT_LANES == 16
using idotv = __m512i;
CPU_SIMD_ALWAYS_INLINE idotv idot_set8(int x)  { return _mm512_set1_epi8((char)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set16(int x) { return _mm512_set1_epi16((short)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set32(int x) { return _mm512_set1_epi32(x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_madd(idotv a, idotv b)    { return _mm512_madd_epi16(a, b); }
CPU_SIMD_ALWAYS_INLINE idotv idot_maddubs(idotv a, idotv b) { return _mm512_maddubs_epi16(a, b); }
CPU_SIMD_ALWAYS_INLINE idotv idot_add(idotv a, idotv b)     { return _mm512_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE void  idot_store(int32_t *p, idotv a) { _mm512_storeu_si512((void *)p, a); }
#define CPU_IDOT_HAS_MADDUBS 1
static constexpr int I16_P = 20, I16_Q = 4, I8_P = 20, I8_Q = 4;
#elif CPU_IDOT_LANES == 8
using idotv = __m256i;
CPU_SIMD_ALWAYS_INLINE idotv idot_set8(int x)  { return _mm256_set1_epi8((char)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set16(int x) { return _mm256_set1_epi16((short)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set32(int x) { return _mm256_set1_epi32(x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_madd(idotv a, idotv b)    { return _mm256_madd_epi16(a, b); }
CPU_SIMD_ALWAYS_INLINE idotv idot_maddubs(idotv a, idotv b) { return _mm256_maddubs_epi16(a, b); }
CPU_SIMD_ALWAYS_INLINE idotv idot_add(idotv a, idotv b)     { return _mm256_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE void  idot_store(int32_t *p, idotv a) { _mm256_storeu_si256((__m256i *)p, a); }
#define CPU_IDOT_HAS_MADDUBS 1
// 15 of the 16 registers: P + Q + b (+ the ones for int8).
static constexpr int I16_P = 11, I16_Q = 3, I8_P = 11, I8_Q = 2;
#else
using idotv = __m128i;
CPU_SIMD_ALWAYS_INLINE idotv idot_set8(int x)  { return _mm_set1_epi8((char)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set16(int x) { return _mm_set1_epi16((short)x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_set32(int x) { return _mm_set1_epi32(x); }
CPU_SIMD_ALWAYS_INLINE idotv idot_madd(idotv a, idotv b)    { return _mm_madd_epi16(a, b); }
#if defined(CPU_IDOT_SSSE3)
CPU_SIMD_ALWAYS_INLINE idotv idot_maddubs(idotv a, idotv b) { return _mm_maddubs_epi16(a, b); }
#define CPU_IDOT_HAS_MADDUBS 1
#endif
CPU_SIMD_ALWAYS_INLINE idotv idot_add(idotv a, idotv b)     { return _mm_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE void  idot_store(int32_t *p, idotv a) { _mm_storeu_si128((__m128i *)p, a); }
static constexpr int I16_P = 11, I16_Q = 3, I8_P = 11, I8_Q = 2;
#if defined(__GNUC__) || defined(__clang__)
// clang reassociates the PADDDs into a shared accumulator into a tree, which
// the destructive two-operand encoding pays for with a MOVDQA per pair (21 in
// the 44 int8 steps of one unrolled pass, observed).  An empty asm on the
// accumulator after each add keeps the adds in order: each is PADDD q, p.
// The VEX/EVEX forms have a third operand and need no pin.
#define CPU_IDOT_PIN(v) __asm__("" : "+x"(v))
#endif
#endif
#ifndef CPU_IDOT_PIN
#define CPU_IDOT_PIN(v) ((void)0)
#endif

// Sums the Q accumulators and the P product registers into one int.
template <int P, int Q>
static double idotReduce(const idotv *p, const idotv *q)
{
  idotv s = q[0];
  for (int k = 1; k < Q; k++) s = idot_add(s, q[k]);
  for (int j = 0; j < P; j++) s = idot_add(s, p[j]);
  int32_t t[CPU_IDOT_LANES];
  idot_store(t, s);
  uint32_t r = 0;
  for (int i = 0; i < CPU_IDOT_LANES; i++) r += (uint32_t)t[i];
  return (double)(int32_t)r;
}

#if !defined(CPU_HAS_INT16DP_KERNEL)
#define CPU_HAS_INT16DP_KERNEL 1
// I16_NACC x I16_OPS_PER_INSTR = one step's ops: P PMADDWD + PADDD pairs.
static constexpr int I16_NACC = I16_P, I16_OPS_PER_INSTR = CPU_IDOT_LANES * 4;
static double runInt16DpChain(uint64_t outer)
{
  idotv p[I16_P], q[I16_Q];
  volatile int vseed = 3;
  const int seed = vseed;
  const idotv b = idot_set16(seed + 2);
  for (int j = 0; j < I16_P; j++) p[j] = idot_set32(seed + j);
  for (int k = 0; k < I16_Q; k++) q[k] = idot_set32(0);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I16_P; j++)
      {
        p[j] = idot_madd(p[j], b);
        q[j % I16_Q] = idot_add(q[j % I16_Q], p[j]);
        CPU_IDOT_PIN(q[j % I16_Q]);
      }
    }
  return idotReduce<I16_P, I16_Q>(p, q);
}
#endif

#if !defined(CPU_HAS_INT8DP_KERNEL) && defined(CPU_IDOT_HAS_MADDUBS)
#define CPU_HAS_INT8DP_KERNEL 1
// One step: P PMADDUBSW + PMADDWD + PADDD triples.  b is 3, so a byte pair sums
// to at most 2 x 255 x 3: the run never saturates, though the instruction would.
static constexpr int I8_NACC = I8_P, I8_OPS_PER_INSTR = CPU_IDOT_LANES * 8;
static double runInt8DpChain(uint64_t outer)
{
  idotv p[I8_P], q[I8_Q];
  volatile int vseed = 3;
  const int seed = vseed;
  const idotv b = idot_set8(seed);
  const idotv ones = idot_set16(seed - 2);
  for (int j = 0; j < I8_P; j++) p[j] = idot_set32(seed + j);
  for (int k = 0; k < I8_Q; k++) q[k] = idot_set32(0);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I8_P; j++)
      {
        p[j] = idot_madd(idot_maddubs(p[j], b), ones);
        q[j % I8_Q] = idot_add(q[j % I8_Q], p[j]);
        CPU_IDOT_PIN(q[j % I8_Q]);
      }
    }
  return idotReduce<I8_P, I8_Q>(p, q);
}
#endif

} // anonymous namespace
} // namespace xpupeak_cpu

#endif // CPU_IDOT_LANES

#endif // ENABLE_CPU
#endif // XPUPEAK_CPU_KERN_LOWP_COMPUTE_H
