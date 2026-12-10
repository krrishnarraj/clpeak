#ifndef XPUPEAK_CPU_SIMD_H
#define XPUPEAK_CPU_SIMD_H

// Backend-internal SIMD abstraction for the CPU compute kernels.  Each feature
// TU is compiled with its own -m/-arch flags (see src/cpu/CMakeLists.txt), so
// the widest vector ISA those flags enable is selected here at compile time,
// with a scalar fallback that always works.  Each "Vec" exposes set1 / fma /
// hsum and
// a lane count + a per-ISA accumulator count (NACC) chosen to (a) hide the FMA
// latency*throughput product and (b) stay within the architectural register
// file so the independent chains don't spill.

#include <cstdint>
#include <cmath>   // scalar-fallback sqrt for the divide/sqrt chains

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
// Only AArch64 uses the NEON kernels; 32-bit ARMv7 lacks fused-FMA / horizontal
// reduce intrinsics, so it uses the scalar fallback and needs no arm_neon.h.
// MSVC ARM64 defines _M_ARM64 (never __aarch64__) and ships the full AArch64
// ACLE in its arm_neon.h.
#include <arm_neon.h>
#endif

// Force full unrolling of the accumulator loop so the NACC independent chains
// live in distinct vector registers; otherwise they stay on the stack and the
// kernel becomes load/store bound at roughly half the FMA throughput.
#if defined(__clang__)
#define CPU_UNROLL_FULL _Pragma("clang loop unroll(full)")
// Unroll the hot iteration loop a few times so the loop-control branch isn't a
// scheduling bubble between back-to-back FMA groups (~13% on Firestorm).
#define CPU_UNROLL_K    _Pragma("clang loop unroll_count(4)")
#elif defined(__GNUC__)
#define CPU_UNROLL_FULL _Pragma("GCC unroll 32")
#define CPU_UNROLL_K    _Pragma("GCC unroll 4")
#else
#define CPU_UNROLL_FULL
#define CPU_UNROLL_K
#endif

// Every wrapper in this file is a one-line shim that MUST be inlined -- the
// compute chains measure hardware, and a call per operation measures the call.
// GCC does not reliably do it.  A CI codegen probe found `f64_div` emitted out
// of line (1 divide instruction in the whole TU against clang's 64), and after
// forcing just the div/sqrt shims it still called `f64_add` from inside the
// divider loop -- which also blocked `#pragma GCC unroll`, leaving 16 divides
// where clang emits 64.  The div/sqrt rows read ~22% of the hardware rate as a
// result.  Force the inline on all of them; they are all one-liners.
#if defined(_MSC_VER) && !defined(__clang__)
#define CPU_SIMD_ALWAYS_INLINE static __forceinline
#else
#define CPU_SIMD_ALWAYS_INLINE static inline __attribute__((always_inline))
#endif

namespace cpu_simd {

// Groups of NACC FMAs executed per outer iteration.  Large enough that one
// probe (iters=1) is a measurable slice; runWorkload's pickIters scales the
// timed batch to the target budget.
constexpr int INNER = 4096;

// ===========================================================================
// float32
// ===========================================================================
#if defined(__AVX512F__)
using f32v = __m512;
constexpr int F32_LANES = 16;
// 32 ZMM registers give headroom to hide FMA latency (same rationale as NEON);
// AVX2 below stays at 12 (only 16 YMM regs, and fp64 confirms 12 suffices).
constexpr int F32_NACC  = 24;
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return _mm512_set1_ps(a); }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return _mm512_loadu_ps(p); }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return _mm512_fmadd_ps(a, b, c); }
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return _mm512_add_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)           { return _mm512_reduce_add_ps(a); }
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
// MSVC enables the FMA intrinsics under /arch:AVX2 but never defines __FMA__
// (and every AVX2 CPU has FMA3), so accept AVX2 alone on MSVC.
using f32v = __m256;
constexpr int F32_LANES = 8;
constexpr int F32_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return _mm256_set1_ps(a); }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return _mm256_loadu_ps(p); }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return _mm256_fmadd_ps(a, b, c); }
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return _mm256_add_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)
{
  __m128 lo = _mm256_castps256_ps128(a);
  __m128 hi = _mm256_extractf128_ps(a, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}
#elif defined(__AVX__)
using f32v = __m256;
constexpr int F32_LANES = 8;
constexpr int F32_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return _mm256_set1_ps(a); }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return _mm256_loadu_ps(p); }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return _mm256_add_ps(_mm256_mul_ps(a, b), c); }
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return _mm256_add_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)
{
  __m128 lo = _mm256_castps256_ps128(a);
  __m128 hi = _mm256_extractf128_ps(a, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}
#elif defined(__SSE2__) || defined(_M_X64)
// MSVC never defines __SSE2__, but x86-64 always has SSE2 (this is the MSVC
// baseline/sse42 TU, which has no /arch:AVX2 so __AVX2__ is undefined above).
using f32v = __m128;
constexpr int F32_LANES = 4;
constexpr int F32_NACC  = 12;   // 16 XMM registers on x86-64
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return _mm_set1_ps(a); }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return _mm_loadu_ps(p); }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return _mm_add_ps(_mm_mul_ps(a, b), c); } // no FMA on SSE
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return _mm_add_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)
{
  __m128 t = _mm_add_ps(a, _mm_movehl_ps(a, a));
  t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 0x55));
  return _mm_cvtss_f32(t);
}
#elif defined(__aarch64__) || defined(_M_ARM64)
// AArch64 only: 32-bit ARMv7 NEON has no fused FMA (vfmaq_f32) and no
// horizontal reduce (vaddvq_f32), so armeabi-v7a falls through to scalar below.
using f32v = float32x4_t;
constexpr int F32_LANES = 4;
// Firestorm fp32 FMLA latency is ~6 cycles across 4 FP pipes, so ~24 in-flight
// accumulators are needed to saturate (NACC=16 left fp32 at ~62% of peak).
// NB: this assumes a compiler that schedules 24 independent chains well (clang
// does; GCC<=14 serialises them -- the root CMake prefers clang on Linux).
constexpr int F32_NACC  = 24;
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return vdupq_n_f32(a); }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return vld1q_f32(p); }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return vfmaq_f32(c, a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return vaddq_f32(a, b); }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)           { return vaddvq_f32(a); }
#else
using f32v = float;
constexpr int F32_LANES = 1;
constexpr int F32_NACC  = 8;
CPU_SIMD_ALWAYS_INLINE f32v f32_set(float a)            { return a; }
CPU_SIMD_ALWAYS_INLINE f32v f32_load(const float *p)    { return *p; }
CPU_SIMD_ALWAYS_INLINE f32v f32_fma(f32v a, f32v b, f32v c) { return a * b + c; }
CPU_SIMD_ALWAYS_INLINE f32v f32_add(f32v a, f32v b)     { return a + b; }
CPU_SIMD_ALWAYS_INLINE float f32_hsum(f32v a)           { return a; }
#endif

// ===========================================================================
// float64
// ===========================================================================
#if defined(__AVX512F__)
using f64v = __m512d;
constexpr int F64_LANES = 8;
constexpr int F64_NACC  = 24;   // 32 ZMM regs; hide FMA latency (see fp32)
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return _mm512_set1_pd(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return _mm512_fmadd_pd(a, b, c); }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return _mm512_add_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)          { return _mm512_reduce_add_pd(a); }
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
using f64v = __m256d;
constexpr int F64_LANES = 4;
constexpr int F64_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return _mm256_set1_pd(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return _mm256_fmadd_pd(a, b, c); }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return _mm256_add_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)
{
  __m128d lo = _mm256_castpd256_pd128(a);
  __m128d hi = _mm256_extractf128_pd(a, 1);
  lo = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_hadd_pd(lo, lo));
}
#elif defined(__AVX__)
using f64v = __m256d;
constexpr int F64_LANES = 4;
constexpr int F64_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return _mm256_set1_pd(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return _mm256_add_pd(_mm256_mul_pd(a, b), c); }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return _mm256_add_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)
{
  __m128d lo = _mm256_castpd256_pd128(a);
  __m128d hi = _mm256_extractf128_pd(a, 1);
  lo = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_hadd_pd(lo, lo));
}
#elif defined(__SSE2__) || defined(_M_X64)
using f64v = __m128d;
constexpr int F64_LANES = 2;
constexpr int F64_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return _mm_set1_pd(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return _mm_add_pd(_mm_mul_pd(a, b), c); }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return _mm_add_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)          { return _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a))); }
#elif defined(__aarch64__) || defined(_M_ARM64)
using f64v = float64x2_t;
constexpr int F64_LANES = 2;
constexpr int F64_NACC  = 24;   // same latency-hiding rationale as fp32
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return vdupq_n_f64(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return vfmaq_f64(c, a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return vaddq_f64(a, b); }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)          { return vaddvq_f64(a); }
#else
using f64v = double;
constexpr int F64_LANES = 1;
constexpr int F64_NACC  = 8;
CPU_SIMD_ALWAYS_INLINE f64v f64_set(double a)           { return a; }
CPU_SIMD_ALWAYS_INLINE f64v f64_fma(f64v a, f64v b, f64v c) { return a * b + c; }
CPU_SIMD_ALWAYS_INLINE f64v f64_add(f64v a, f64v b)     { return a + b; }
CPU_SIMD_ALWAYS_INLINE double f64_hsum(f64v a)          { return a; }
#endif

// ===========================================================================
// int32 (multiply-add; no integer FMA on x86 so it is mul + add = 2 ops)
// ===========================================================================
#if defined(__AVX512F__)
using i32v = __m512i;
constexpr int I32_LANES = 16;
constexpr int I32_NACC  = 24;   // vpmulld has high latency; extra accumulators help
CPU_SIMD_ALWAYS_INLINE i32v i32_set(int a)              { return _mm512_set1_epi32(a); }
CPU_SIMD_ALWAYS_INLINE i32v i32_madd(i32v a, i32v b, i32v c) { return _mm512_add_epi32(_mm512_mullo_epi32(a, b), c); }
CPU_SIMD_ALWAYS_INLINE i32v i32_add(i32v a, i32v b)     { return _mm512_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE int   i32_hsum(i32v a)           { return _mm512_reduce_add_epi32(a); }
#elif defined(__AVX2__)
using i32v = __m256i;
constexpr int I32_LANES = 8;
constexpr int I32_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE i32v i32_set(int a)              { return _mm256_set1_epi32(a); }
CPU_SIMD_ALWAYS_INLINE i32v i32_madd(i32v a, i32v b, i32v c) { return _mm256_add_epi32(_mm256_mullo_epi32(a, b), c); }
CPU_SIMD_ALWAYS_INLINE i32v i32_add(i32v a, i32v b)     { return _mm256_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE int   i32_hsum(i32v a)
{
  __m128i lo = _mm256_castsi256_si128(a);
  __m128i hi = _mm256_extracti128_si256(a, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return _mm_cvtsi128_si32(lo);
}
#elif defined(__SSE4_1__) || \
    (defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86)))
// cl.exe never defines __SSE4_1__ but exposes _mm_mullo_epi32 unconditionally
// on x86; the MSVC sse42 TU runs only when CPUID reports SSE4.2 (⊇ SSE4.1) at
// runtime.  Gate on _M_X64/_M_IX86, not bare _MSC_VER: MSVC ARM64 must fall
// through to the NEON branch below.  And exclude clang-cl (!__clang__): clang
// enforces target features (always_inline error for _mm_mullo_epi32 in an
// SSE2-baseline TU), so like GNU clang it must come in via __SSE4_1__ — its
// generic TU takes the scalar fallback, same as the Linux generic TU.  No x86
// generic TU's int32 is ever run: kernelMenu() takes x86's int32 rows from
// the sse42 TU up.
using i32v = __m128i;
constexpr int I32_LANES = 4;
constexpr int I32_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE i32v i32_set(int a)              { return _mm_set1_epi32(a); }
CPU_SIMD_ALWAYS_INLINE i32v i32_madd(i32v a, i32v b, i32v c) { return _mm_add_epi32(_mm_mullo_epi32(a, b), c); } // mullo = SSE4.1
CPU_SIMD_ALWAYS_INLINE i32v i32_add(i32v a, i32v b)     { return _mm_add_epi32(a, b); }
CPU_SIMD_ALWAYS_INLINE int   i32_hsum(i32v a)
{
  __m128i t = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
  return _mm_cvtsi128_si32(t);
}
#elif defined(__aarch64__) || defined(_M_ARM64)
using i32v = int32x4_t;
constexpr int I32_LANES = 4;
constexpr int I32_NACC  = 16;
CPU_SIMD_ALWAYS_INLINE i32v i32_set(int a)              { return vdupq_n_s32(a); }
CPU_SIMD_ALWAYS_INLINE i32v i32_madd(i32v a, i32v b, i32v c) { return vmlaq_s32(c, a, b); }
CPU_SIMD_ALWAYS_INLINE i32v i32_add(i32v a, i32v b)     { return vaddq_s32(a, b); }
CPU_SIMD_ALWAYS_INLINE int   i32_hsum(i32v a)           { return vaddvq_s32(a); }
#else
using i32v = int;
constexpr int I32_LANES = 1;
constexpr int I32_NACC  = 8;
CPU_SIMD_ALWAYS_INLINE i32v i32_set(int a)              { return a; }
// Use unsigned arithmetic so wrap is well-defined (signed overflow is UB).
CPU_SIMD_ALWAYS_INLINE i32v i32_madd(i32v a, i32v b, i32v c)
{ return (int)((unsigned)a * (unsigned)b + (unsigned)c); }
CPU_SIMD_ALWAYS_INLINE i32v i32_add(i32v a, i32v b)     { return (int)((unsigned)a + (unsigned)b); }
CPU_SIMD_ALWAYS_INLINE int   i32_hsum(i32v a)           { return a; }
#endif

// ===========================================================================
// int16 lanes on x86 (PMULLW + PADDW: the low 16 bits of each product, wrapping;
// mul + add = 2 ops).  x86 has no 8-bit multiply, so there is no i8 wrapper;
// AArch64's int16/int8 lane chains are NEON MLA, written in base_compute.h.
// Accumulator counts as for int32: PMULLW's latency is 3-5 cycles at one or
// two per clock, plus the PADDW, and AVX2/SSE2 keep b and c in registers too.
// ===========================================================================
#if defined(__AVX512BW__)
#define CPU_HAS_I16V 1
using i16v = __m512i;
constexpr int I16L_LANES = 32;
constexpr int I16L_NACC  = 24;
CPU_SIMD_ALWAYS_INLINE i16v i16_set(int a) { return _mm512_set1_epi16((short)a); }
CPU_SIMD_ALWAYS_INLINE i16v i16_madd(i16v a, i16v b, i16v c) { return _mm512_add_epi16(_mm512_mullo_epi16(a, b), c); }
CPU_SIMD_ALWAYS_INLINE i16v i16_add(i16v a, i16v b) { return _mm512_add_epi16(a, b); }
#elif defined(__AVX2__)
#define CPU_HAS_I16V 1
using i16v = __m256i;
constexpr int I16L_LANES = 16;
constexpr int I16L_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE i16v i16_set(int a) { return _mm256_set1_epi16((short)a); }
CPU_SIMD_ALWAYS_INLINE i16v i16_madd(i16v a, i16v b, i16v c) { return _mm256_add_epi16(_mm256_mullo_epi16(a, b), c); }
CPU_SIMD_ALWAYS_INLINE i16v i16_add(i16v a, i16v b) { return _mm256_add_epi16(a, b); }
#elif defined(__SSE2__) || \
    (defined(_MSC_VER) && !defined(__clang__) && \
     (defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)))
// cl.exe defines no __SSE2__; SSE2 is its x64 baseline.  clang-cl defines it.
#define CPU_HAS_I16V 1
using i16v = __m128i;
constexpr int I16L_LANES = 8;
constexpr int I16L_NACC  = 12;
CPU_SIMD_ALWAYS_INLINE i16v i16_set(int a) { return _mm_set1_epi16((short)a); }
CPU_SIMD_ALWAYS_INLINE i16v i16_madd(i16v a, i16v b, i16v c) { return _mm_add_epi16(_mm_mullo_epi16(a, b), c); }
CPU_SIMD_ALWAYS_INLINE i16v i16_add(i16v a, i16v b) { return _mm_add_epi16(a, b); }
#endif

// ===========================================================================
// divide / sqrt (for the divider-throughput chains in base_compute.h)
//
// These must NOT inherit fast-math: x86 clang under -ffast-math rewrites the
// fp32 _mm*_div_ps / _mm*_sqrt_ps HEADER inlines into rcpps/rsqrtps + a
// Newton step (verified -- the fast flags attach where the operation is
// LEXICALLY written, i.e. inside immintrin.h, so a pragma around the caller
// alone does not help).  Fix: write the operations here, inside a
// float_control(precise) region -- plain vector-extension `a / b` and
// __builtin_elementwise_sqrt lower to real divps/sqrtps for every f32v/f64v
// (x86 vectors, NEON vectors, scalars).  GCC and MSVC keep the intrinsics:
// GCC only substitutes estimates under -mrecip (never passed) and MSVC
// lowers intrinsics literally.  objdump-verify on new compiler majors.
//
// `#pragma float_control` is only implemented by clang for X86 and AArch64
// targets; on 32-bit ARM (armeabi-v7a, the scalar-fallback `else` branch
// below) it is silently ignored with a `-Wignored-pragmas` warning.  The
// scalar `a / b` / sqrtf() this file falls back to on armv7 has no known
// fast-math substitution risk (no rcpps/frecpe-class estimate instruction
// exists for plain VFP scalar ops, unlike x86 SSE/AVX or AArch64 NEON), so
// this is a documented gap, not an unguarded bug -- XPUPEAK_HAS_FLOAT_CONTROL
// gates the pragma to the targets where it both applies and is needed.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86) || \
    defined(__aarch64__) || defined(_M_ARM64)
#define XPUPEAK_HAS_FLOAT_CONTROL 1
#endif
// ===========================================================================
#if defined(__clang__) && defined(XPUPEAK_HAS_FLOAT_CONTROL)
#pragma float_control(precise, on, push)
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return __builtin_elementwise_sqrt(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return __builtin_elementwise_sqrt(a); }
#pragma float_control(pop)
#elif defined(__clang__)
// armv7 (or any other clang target without float_control): plain scalar
// lowering, no pragma -- see the comment above.
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return __builtin_elementwise_sqrt(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return __builtin_elementwise_sqrt(a); }
#elif defined(__AVX512F__)
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return _mm512_div_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return _mm512_div_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return _mm512_sqrt_ps(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return _mm512_sqrt_pd(a); }
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return _mm256_div_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return _mm256_div_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return _mm256_sqrt_ps(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return _mm256_sqrt_pd(a); }
#elif defined(__AVX__)
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return _mm256_div_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return _mm256_div_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return _mm256_sqrt_ps(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return _mm256_sqrt_pd(a); }
#elif defined(__SSE2__) || defined(_M_X64)
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return _mm_div_ps(a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return _mm_div_pd(a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return _mm_sqrt_ps(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return _mm_sqrt_pd(a); }
#elif defined(__aarch64__) || defined(_M_ARM64)
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return vdivq_f32(a, b); }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return vdivq_f64(a, b); }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return vsqrtq_f32(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return vsqrtq_f64(a); }
#else
CPU_SIMD_ALWAYS_INLINE f32v f32_div(f32v a, f32v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f64v f64_div(f64v a, f64v b)     { return a / b; }
CPU_SIMD_ALWAYS_INLINE f32v f32_sqrt(f32v a)            { return sqrtf(a); }
CPU_SIMD_ALWAYS_INLINE f64v f64_sqrt(f64v a)            { return sqrt(a); }
#endif

} // namespace cpu_simd

#endif // XPUPEAK_CPU_SIMD_H
