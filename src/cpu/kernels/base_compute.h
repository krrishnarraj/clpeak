#ifndef XPUPEAK_CPU_KERN_BASE_COMPUTE_H
#define XPUPEAK_CPU_KERN_BASE_COMPUTE_H

#ifdef ENABLE_CPU

// ===========================================================================
// Base compute chains present in EVERY TU: fp32 / fp64 / int32 FMA-chains, the
// int16 / int8 lane multiply-adds (x86 int16 and AArch64 only), and the
// streaming XOR read used by the bandwidth path.  All of these go through
// the cpu_simd.h vector abstraction (or its scalar fallback), so this header
// compiles at any ISA level -- the SIMD width is chosen by the TU's build flags.
// ===========================================================================

#include "cpu_kernels.h"
#include "cpu_simd.h"

#include <cstring>

namespace xpupeak_cpu {
namespace {

using namespace cpu_simd;

// ---- FP32 / FP64 FMA-chains -----------------------------------------------
#if defined(__aarch64__) || defined(_M_ARM64)
// NEON-specific chain shape.  AArch64 NEON has no FMAD-form instruction:
// FMLA is destructive on the ADDEND (Vd = Vd + Vn*Vm), so the generic affine
// chain acc = acc*b + c makes the compiler re-materialise the loop-invariant
// addend c with one MOV per FMLA.  Apple cores hide that (zero-cycle move
// elimination in rename) but Neoverse/Oryon don't: NEON fp32 measured ~2.4x
// below the SVE rows on Neoverse N2 (mov + fmla = 2 vector slots per FMA).
//
// Fix: a SELF-QUADRATIC recurrence, acc = acc + acc*acc, which maps to a
// single `fmla v,v,v` -- the destructive operand IS the accumulator, so the
// hot loop is pure back-to-back FMLA with no coefficient registers at all.
// It is genuinely nonlinear, so neither -ffast-math factoring (x + x*C ->
// x*(C+1)) nor scalar evolution has a closed form to collapse it with (the
// same argument as the FMLAL `mp` chain fix).  Dynamics: from acc0 in (-1,0)
// it decays HARMONICALLY (acc_n ~ -1/n) toward 0 and freezes once acc^2 drops
// below half an ulp of acc (~-1e-10 for fp32) -- values stay normal for the
// whole run: no denormal, inf, or NaN phase.  The volatile seed keeps the
// start value opaque so the recurrence can't be constant-evaluated.
static double runFp32Chain(uint64_t outer)
{
  float32x4_t acc[F32_NACC];
  volatile float vseed = -0.5f;
  const float seed = vseed;
  for (int j = 0; j < F32_NACC; j++) acc[j] = vdupq_n_f32(seed + 0.01f * (float)j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < F32_NACC; j++) acc[j] = vfmaq_f32(acc[j], acc[j], acc[j]);
    }
  float32x4_t s = acc[0];
  for (int j = 1; j < F32_NACC; j++) s = vaddq_f32(s, acc[j]);
  return (double)vaddvq_f32(s);
}

// runFp32Chain with ONE accumulator: every FMLA waits on the one before it, so
// a lone thread leaves the FMA pipes idle for all but one slot per latency.
// Only the SMT scaling test runs it -- the gap a second hardware thread fills.
static double runFp32LatChain(uint64_t outer)
{
  volatile float vseed = -0.5f;
  float32x4_t acc = vdupq_n_f32(vseed);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
      acc = vfmaq_f32(acc, acc, acc);
  return (double)vaddvq_f32(acc);
}

static double runFp64Chain(uint64_t outer)
{
  float64x2_t acc[F64_NACC];
  volatile double vseed = -0.5;
  const double seed = vseed;
  for (int j = 0; j < F64_NACC; j++) acc[j] = vdupq_n_f64(seed + 0.01 * (double)j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < F64_NACC; j++) acc[j] = vfmaq_f64(acc[j], acc[j], acc[j]);
    }
  float64x2_t s = acc[0];
  for (int j = 1; j < F64_NACC; j++) s = vaddq_f64(s, acc[j]);
  return (double)vaddvq_f64(s);
}
#else // !aarch64: generic affine chains through the cpu_simd.h abstraction
static double runFp32Chain(uint64_t outer)
{
  f32v acc[F32_NACC];
  // Seed the coefficients through volatile so the compiler can't prove their
  // values and close the affine recurrence acc=acc*b+c.  On non-FMA targets
  // (SSE2 / scalar) f32_fma is a transparent mul+add; with -ffast-math the
  // CPU_UNROLL_K-unrolled chain would otherwise fold N steps into one
  // (acc*b^N + const), deleting most of the work while opsPerIter still counts
  // it -> an impossible peak (SSE2 reported > AVX2).  Same guard as the int32
  // chain.  No-op on FMA targets (b/c become runtime operands loaded once).
  volatile float vb = 0.999999f, vc = 0.000001f;
  const f32v b = f32_set(vb);
  const f32v c = f32_set(vc);
  for (int j = 0; j < F32_NACC; j++) acc[j] = f32_set(0.1f * (float)(j + 1));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < F32_NACC; j++) acc[j] = f32_fma(acc[j], b, c);
    }
  f32v s = acc[0];
  for (int j = 1; j < F32_NACC; j++) s = f32_add(s, acc[j]);
  return (double)f32_hsum(s);
}

// runFp32Chain with ONE accumulator: every FMA waits on the one before it, so
// a lone thread leaves the FMA pipes idle for all but one slot per latency.
// Only the SMT scaling test runs it -- the gap a second hardware thread fills.
// Volatile-seeded coefficients for the same reason as above.
static double runFp32LatChain(uint64_t outer)
{
  volatile float vb = 0.999999f, vc = 0.000001f;
  const f32v b = f32_set(vb);
  const f32v c = f32_set(vc);
  f32v acc = f32_set(0.1f);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
      acc = f32_fma(acc, b, c);
  return (double)f32_hsum(acc);
}

static double runFp64Chain(uint64_t outer)
{
  f64v acc[F64_NACC];
  // Volatile-seed the coefficients to keep the affine chain from collapsing on
  // non-FMA (SSE2 / scalar) targets under -ffast-math.  See runFp32Chain.
  volatile double vb = 0.999999, vc = 0.000001;
  const f64v b = f64_set(vb);
  const f64v c = f64_set(vc);
  for (int j = 0; j < F64_NACC; j++) acc[j] = f64_set(0.1 * (double)(j + 1));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < F64_NACC; j++) acc[j] = f64_fma(acc[j], b, c);
    }
  f64v s = acc[0];
  for (int j = 1; j < F64_NACC; j++) s = f64_add(s, acc[j]);
  return (double)f64_hsum(s);
}
#endif // aarch64 NEON vs generic

// ---- INT32 multiply-accumulate chain --------------------------------------
#if defined(__aarch64__) || defined(_M_ARM64)
// NEON MLA accumulates into its first operand, so the affine acc*b + c below
// costs a MOV of c per MLA, which read 57 GOPS ST on M1 Pro, 55% of MLA's
// rate (observed).  The int16 / int8 lane chains' shape instead -- each chain
// adds its neighbour's square, read before the neighbour's own update; their
// comment below says why nothing factors it.  The seed is volatile, so the
// compiler cannot evaluate it.
static constexpr int I32_CHAINS = 24;
static double runInt32Chain(uint64_t outer)
{
  constexpr int NACC = I32_CHAINS;
  int32x4_t acc[NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  for (int j = 0; j < NACC; j++) acc[j] = vdupq_n_s32(seed + j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < NACC; j++)
        acc[j] = vmlaq_s32(acc[j], acc[(j + 1) % NACC], acc[(j + 1) % NACC]);
    }
  int32x4_t s = acc[0];
  for (int j = 1; j < NACC; j++) s = vaddq_s32(s, acc[j]);
  return (double)vaddvq_s32(s);
}
#else
static constexpr int I32_CHAINS = I32_NACC;
static double runInt32Chain(uint64_t outer)
{
  i32v acc[I32_NACC];
  // Opaque multiplier: a compile-time-constant multiplier lets the compiler
  // strength-reduce `acc*k` into shifts/adds (measuring the shifter, not the
  // integer multiplier, and varying with -mtune/inlining).  Reading it through
  // volatile forces a real vpmulld / vmlaq — a consistent, honest IMAD peak.
  volatile int vmul = 1664525;
  const i32v b = i32_set((int)vmul);
  const i32v c = i32_set(1013904223);
  for (int j = 0; j < I32_NACC; j++) acc[j] = i32_set(j + 1);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I32_NACC; j++) acc[j] = i32_madd(acc[j], b, c);
    }
  i32v s = acc[0];
  for (int j = 1; j < I32_NACC; j++) s = i32_add(s, acc[j]);
  return (double)i32_hsum(s);
}
#endif

// ---- INT16 / INT8 lane multiply-add chains ---------------------------------
// The non-widening multiply-add on 16- and 8-bit lanes (the low half of each
// product, wrapping), 2 ops per lane -- what integer-compute-short / -char
// count on the GPUs.  x86 has a 16-bit multiply (PMULLW) but no 8-bit one, so
// the int8 chain is AArch64's alone; the scalar floor has neither.
#if defined(__aarch64__) || defined(_M_ARM64)
// NEON MLA accumulates into its first operand, so the affine acc*b + c would
// need a MOV of c per MLA (the trap the fp32 chain's comment above measured on
// Neoverse).  Nor can a chain square itself: clang rewrites acc + acc*acc as
// acc*(acc+1), an ADD and a MUL -- two instructions per step, half MLA's rate
// on M1 Pro (observed).  So each chain adds the square of its neighbour,
// acc[j] += acc[j+1]^2, which nothing factors: one MLA whose accumulator dies
// in it, the neighbour read before its own update (the last chain reads chain
// 0's new value, a dependency that stays off the critical path).  The seed is
// volatile, so the compiler cannot evaluate it.  24 chains: MLA is 3-4 cycles
// at up to six per clock on current cores.
#define CPU_HAS_INT16_LANE_KERNEL 1
#define CPU_HAS_INT8_LANE_KERNEL 1
static constexpr int I16L_LANES = 8, I8L_LANES = 16, IL_NACC = 24;
static double runInt16Chain(uint64_t outer)
{
  int16x8_t acc[IL_NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  for (int j = 0; j < IL_NACC; j++) acc[j] = vdupq_n_s16((int16_t)(seed + j));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < IL_NACC; j++)
        acc[j] = vmlaq_s16(acc[j], acc[(j + 1) % IL_NACC], acc[(j + 1) % IL_NACC]);
    }
  int16x8_t s = acc[0];
  for (int j = 1; j < IL_NACC; j++) s = vaddq_s16(s, acc[j]);
  return (double)vaddlvq_s16(s);
}

static double runInt8Chain(uint64_t outer)
{
  int8x16_t acc[IL_NACC];
  volatile int vseed = 3;
  const int seed = vseed;
  for (int j = 0; j < IL_NACC; j++) acc[j] = vdupq_n_s8((int8_t)(seed + j));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < IL_NACC; j++)
        acc[j] = vmlaq_s8(acc[j], acc[(j + 1) % IL_NACC], acc[(j + 1) % IL_NACC]);
    }
  int8x16_t s = acc[0];
  for (int j = 1; j < IL_NACC; j++) s = vaddq_s8(s, acc[j]);
  return (double)vaddlvq_s8(s);
}
#elif defined(CPU_HAS_I16V)
// PMULLW + PADDW in the int32 chain's affine form: the two-operand SSE2
// encoding is destructive on the product, which dies in the add, so no copy is
// needed.  The multiplier is read through volatile for the int32 chain's
// reason: a known constant lets the compiler strength-reduce the multiply.
#define CPU_HAS_INT16_LANE_KERNEL 1
static double runInt16Chain(uint64_t outer)
{
  i16v acc[I16L_NACC];
  volatile int vmul = 25173, vadd = 13849;   // the classic 16-bit LCG pair
  const i16v b = i16_set(vmul);
  const i16v c = i16_set(vadd);
  for (int j = 0; j < I16L_NACC; j++) acc[j] = i16_set(j + 1);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < I16L_NACC; j++) acc[j] = i16_madd(acc[j], b, c);
    }
  i16v s = acc[0];
  for (int j = 1; j < I16L_NACC; j++) s = i16_add(s, acc[j]);
  int16_t lanes[sizeof(i16v) / sizeof(int16_t)];
  std::memcpy(lanes, &s, sizeof(lanes));
  int sum = 0;
  for (int16_t v : lanes) sum += v;
  return (double)sum;
}
#endif

// ---- FP divide / sqrt throughput -------------------------------------------
// The divider/sqrt unit is where CPUs differ 5-10x, and none of the FMA chains
// touch it.  Two traps make these chains different from the FMA ones:
//   1. -ffast-math rewrites `x / c` (loop-invariant divisor) into `x * (1/c)`
//      computed once (-freciprocal-math) -- so the DIVISOR must be loop-carried.
//      The Moebius iteration acc = (acc+c1)/(acc+c2) keeps both operands
//      dependent on the accumulator; it converges to the positive fixed point
//      of x^2+(c2-1)x-c1 = 0 (~1.5 for c1=1.5,c2=0.5) and stays normal.
//   2. Reciprocal-estimate substitution: x86 clang under -ffast-math ("afn")
//      rewrites the fp32 vector divide/sqrt intrinsics into rcpps/rsqrtps +
//      a Newton step (OBSERVED -- fp64 survives only because x86 has no fp64
//      estimate instruction; AArch64 clang keeps fdiv/fsqrt).  These kernels
//      exist to measure the real divider, so they are compiled with precise
//      FP via the float_control pragma / GCC optimize attribute below.
//      Still objdump-verify divps/sqrtps (no rcpps/rsqrtps) on new compilers.
// The sqrt chain acc = sqrt(acc + c) converges to the fixed point x^2 = x+c
// (x=1.5 for c=0.75): nonlinear, no closed form, values stay normal.
// opsPerIter counts one divide (or sqrt) per lane per step -- the adds are
// pipeline filler on other ports and are not counted.
// DIV_NACC must cover the chain latency (fadd + fdiv), not just the divider's
// issue interval.  AArch64 cores issue a pipelined 128-bit fdiv every cycle, so
// 8 chains stall behind an ~11-cycle add+divide: M1 Pro and Snapdragon X both
// read exactly 0.72 fdiv/cycle at 8, and x64 AVX2 translated onto the same
// Oryon core read 1.4x "above native" only because each 256-bit guest divide
// put 2 host fdivs in flight.  16 reaches 1 fdiv/cycle on M1 Pro (fp32 ST 9.2
// -> 12.6 GFLOPS, fp64 3.9 -> 6.3); 24 adds nothing.  x86 keeps 8: its
// dividers issue every 3-5 cycles, and 16 YMM registers leave no room for 16.
#if defined(__aarch64__) || defined(_M_ARM64)
static constexpr int DIV_NACC = 16;
#else
static constexpr int DIV_NACC = 8;
#endif
// Precise FP for the divide/sqrt kernels only: clang via a float_control
// push/pop region (ends after runFp64SqrtChain), GCC via a per-function
// attribute.  cl.exe takes neither path but doesn't substitute intrinsics.
// XPUPEAK_HAS_FLOAT_CONTROL (from cpu_simd.h, included above) is unset on
// targets -- 32-bit ARM (armv7) -- where clang doesn't implement the pragma;
// there f32_div/f32_sqrt already fall back to plain scalar ops with no known
// substitution risk (see cpu_simd.h), so skipping the pragma is a documented
// no-op, not an unguarded gap.  The clang branch must be checked BEFORE
// __GNUC__: clang defines __GNUC__ too (compat macro), and its "optimize"
// attribute below is GCC-only -- clang just ignores it with a warning, so a
// bare `#elif defined(__GNUC__)` would silently misfire on clang-without-
// float_control instead of falling through to the no-op case.
#if defined(__clang__) && defined(XPUPEAK_HAS_FLOAT_CONTROL)
#pragma float_control(precise, on, push)
#define XPUPEAK_PRECISE_FP
#elif defined(__clang__)
#define XPUPEAK_PRECISE_FP
#elif defined(__GNUC__)
#define XPUPEAK_PRECISE_FP __attribute__((optimize("no-fast-math")))
#else
#define XPUPEAK_PRECISE_FP
#endif
static XPUPEAK_PRECISE_FP double runFp32DivChain(uint64_t outer)
{
  f32v acc[DIV_NACC];
  volatile float vc1 = 1.5f, vc2 = 0.5f;
  const f32v c1 = f32_set(vc1), c2 = f32_set(vc2);
  for (int j = 0; j < DIV_NACC; j++) acc[j] = f32_set(0.5f * (float)(j + 1));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < DIV_NACC; j++)
        acc[j] = f32_div(f32_add(acc[j], c1), f32_add(acc[j], c2));
    }
  f32v s = acc[0];
  for (int j = 1; j < DIV_NACC; j++) s = f32_add(s, acc[j]);
  return (double)f32_hsum(s);
}

static XPUPEAK_PRECISE_FP double runFp64DivChain(uint64_t outer)
{
  f64v acc[DIV_NACC];
  volatile double vc1 = 1.5, vc2 = 0.5;
  const f64v c1 = f64_set(vc1), c2 = f64_set(vc2);
  for (int j = 0; j < DIV_NACC; j++) acc[j] = f64_set(0.5 * (double)(j + 1));
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < DIV_NACC; j++)
        acc[j] = f64_div(f64_add(acc[j], c1), f64_add(acc[j], c2));
    }
  f64v s = acc[0];
  for (int j = 1; j < DIV_NACC; j++) s = f64_add(s, acc[j]);
  return (double)f64_hsum(s);
}

static XPUPEAK_PRECISE_FP double runFp32SqrtChain(uint64_t outer)
{
  f32v acc[DIV_NACC];
  volatile float vc = 0.75f;
  const f32v c = f32_set(vc);
  for (int j = 0; j < DIV_NACC; j++) acc[j] = f32_set(0.5f + 0.25f * (float)j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < DIV_NACC; j++)
        acc[j] = f32_sqrt(f32_add(acc[j], c));
    }
  f32v s = acc[0];
  for (int j = 1; j < DIV_NACC; j++) s = f32_add(s, acc[j]);
  return (double)f32_hsum(s);
}

static XPUPEAK_PRECISE_FP double runFp64SqrtChain(uint64_t outer)
{
  f64v acc[DIV_NACC];
  volatile double vc = 0.75;
  const f64v c = f64_set(vc);
  for (int j = 0; j < DIV_NACC; j++) acc[j] = f64_set(0.5 + 0.25 * (double)j);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < DIV_NACC; j++)
        acc[j] = f64_sqrt(f64_add(acc[j], c));
    }
  f64v s = acc[0];
  for (int j = 1; j < DIV_NACC; j++) s = f64_add(s, acc[j]);
  return (double)f64_hsum(s);
}
#if defined(__clang__) && defined(XPUPEAK_HAS_FLOAT_CONTROL)
#pragma float_control(pop)
#endif

// ---- Scalar u64 integer divide ----------------------------------------------
// No SIMD integer divide exists on x86/NEON, so this is the scalar DIV unit
// (hashing, modulo, bucket math).  The divisor is derived from the previous
// quotient (low bits, forced into [257,511]) so it can't be strength-reduced
// to a magic-number multiply, and the numerator keeps the quotient magnitude
// (~2^54) stable so cores with operand-dependent divide latency are measured
// at a representative width.  Identical scalar code in every TU; only the
// generic TU's copy is ever used (via kernels().intdiv, no per-ISA menu).
static constexpr int IDIV_NACC = 4;
static double runIntDivChain(uint64_t outer)
{
  uint64_t acc[IDIV_NACC];
  volatile uint64_t vnum = 0x9E3779B97F4A7C15ull;
  const uint64_t num = vnum;
  for (int j = 0; j < IDIV_NACC; j++) acc[j] = num >> (j + 1);
  for (uint64_t o = 0; o < outer; o++)
    CPU_UNROLL_K
    for (int k = 0; k < INNER; k++)
    {
      CPU_UNROLL_FULL
      for (int j = 0; j < IDIV_NACC; j++)
        acc[j] = (num + acc[j]) / ((acc[j] & 0xFFu) | 0x101u);
    }
  uint64_t s = 0;
  for (int j = 0; j < IDIV_NACC; j++) s ^= acc[j];
  return (double)s;
}

// ---- Streaming read (integer XOR checksum) --------------------------------
static uint64_t readBufferChecksum(const float *p, size_t M, uint64_t iters)
{
#if defined(__AVX512F__)
  constexpr size_t W = 16;
  const size_t step = 8 * W;
  __m512i x0 = _mm512_setzero_si512(), x1 = x0, x2 = x0, x3 = x0;
  __m512i x4 = x0, x5 = x0, x6 = x0, x7 = x0;
  uint64_t tail = 0;
  // Block count and remainder are computed ONCE, and the hot loop walks a
  // single pointer `q`.  Writing it as `for (; i + step <= M; i += step)` with
  // the tail sharing `i` makes clang emit several induction variables plus a
  // multi-versioned tail check per pass, and that loop shape alone cost 112 vs
  // 154 GB/s on M1 Pro (34.7 vs 47.6 B/cycle, i.e. 99% of the 3x16B load-port
  // ceiling).  The instruction mix is not the issue: the fast kernel still
  // emits `ldp q`.  Keep this form in every bandwidth kernel reached through a
  // function pointer -- with a *runtime* size the compiler cannot drop the
  // tail, which is why a fixed-size microbenchmark never reproduces it.
  const size_t nblk = M / step, rem = M - nblk * step;
  for (uint64_t it = 0; it < iters; it++)
  {
    const float *q = p;
    for (size_t b = 0; b < nblk; b++, q += step)
    {
      x0 = _mm512_xor_si512(x0, _mm512_castps_si512(_mm512_loadu_ps(q + 0 * W)));
      x1 = _mm512_xor_si512(x1, _mm512_castps_si512(_mm512_loadu_ps(q + 1 * W)));
      x2 = _mm512_xor_si512(x2, _mm512_castps_si512(_mm512_loadu_ps(q + 2 * W)));
      x3 = _mm512_xor_si512(x3, _mm512_castps_si512(_mm512_loadu_ps(q + 3 * W)));
      x4 = _mm512_xor_si512(x4, _mm512_castps_si512(_mm512_loadu_ps(q + 4 * W)));
      x5 = _mm512_xor_si512(x5, _mm512_castps_si512(_mm512_loadu_ps(q + 5 * W)));
      x6 = _mm512_xor_si512(x6, _mm512_castps_si512(_mm512_loadu_ps(q + 6 * W)));
      x7 = _mm512_xor_si512(x7, _mm512_castps_si512(_mm512_loadu_ps(q + 7 * W)));
    }
    for (size_t k = 0; k < rem; k++) { uint32_t v; std::memcpy(&v, q + k, sizeof(v)); tail ^= v; }
  }
  __m512i x = _mm512_xor_si512(_mm512_xor_si512(_mm512_xor_si512(x0, x1), _mm512_xor_si512(x2, x3)),
                               _mm512_xor_si512(_mm512_xor_si512(x4, x5), _mm512_xor_si512(x6, x7)));
  alignas(64) uint64_t tmp[8]; _mm512_store_si512((__m512i *)tmp, x);
  for (uint64_t v : tmp) tail ^= v;
  return tail;
#elif defined(__AVX2__)
  constexpr size_t W = 8;
  const size_t step = 8 * W;
  __m256i x0 = _mm256_setzero_si256(), x1 = x0, x2 = x0, x3 = x0;
  __m256i x4 = x0, x5 = x0, x6 = x0, x7 = x0;
  uint64_t tail = 0;
  const size_t nblk = M / step, rem = M - nblk * step;
  for (uint64_t it = 0; it < iters; it++)
  {
    const float *q = p;
    for (size_t b = 0; b < nblk; b++, q += step)
    {
      x0 = _mm256_xor_si256(x0, _mm256_castps_si256(_mm256_loadu_ps(q + 0 * W)));
      x1 = _mm256_xor_si256(x1, _mm256_castps_si256(_mm256_loadu_ps(q + 1 * W)));
      x2 = _mm256_xor_si256(x2, _mm256_castps_si256(_mm256_loadu_ps(q + 2 * W)));
      x3 = _mm256_xor_si256(x3, _mm256_castps_si256(_mm256_loadu_ps(q + 3 * W)));
      x4 = _mm256_xor_si256(x4, _mm256_castps_si256(_mm256_loadu_ps(q + 4 * W)));
      x5 = _mm256_xor_si256(x5, _mm256_castps_si256(_mm256_loadu_ps(q + 5 * W)));
      x6 = _mm256_xor_si256(x6, _mm256_castps_si256(_mm256_loadu_ps(q + 6 * W)));
      x7 = _mm256_xor_si256(x7, _mm256_castps_si256(_mm256_loadu_ps(q + 7 * W)));
    }
    for (size_t k = 0; k < rem; k++) { uint32_t v; std::memcpy(&v, q + k, sizeof(v)); tail ^= v; }
  }
  __m256i x = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(x0, x1), _mm256_xor_si256(x2, x3)),
                               _mm256_xor_si256(_mm256_xor_si256(x4, x5), _mm256_xor_si256(x6, x7)));
  alignas(32) uint64_t tmp[4]; _mm256_store_si256((__m256i *)tmp, x);
  for (uint64_t v : tmp) tail ^= v;
  return tail;
#elif defined(__SSE2__)
  constexpr size_t W = 4;
  const size_t step = 8 * W;
  __m128i x0 = _mm_setzero_si128(), x1 = x0, x2 = x0, x3 = x0;
  __m128i x4 = x0, x5 = x0, x6 = x0, x7 = x0;
  uint64_t tail = 0;
  const size_t nblk = M / step, rem = M - nblk * step;
  for (uint64_t it = 0; it < iters; it++)
  {
    const float *q = p;
    for (size_t b = 0; b < nblk; b++, q += step)
    {
      x0 = _mm_xor_si128(x0, _mm_castps_si128(_mm_loadu_ps(q + 0 * W)));
      x1 = _mm_xor_si128(x1, _mm_castps_si128(_mm_loadu_ps(q + 1 * W)));
      x2 = _mm_xor_si128(x2, _mm_castps_si128(_mm_loadu_ps(q + 2 * W)));
      x3 = _mm_xor_si128(x3, _mm_castps_si128(_mm_loadu_ps(q + 3 * W)));
      x4 = _mm_xor_si128(x4, _mm_castps_si128(_mm_loadu_ps(q + 4 * W)));
      x5 = _mm_xor_si128(x5, _mm_castps_si128(_mm_loadu_ps(q + 5 * W)));
      x6 = _mm_xor_si128(x6, _mm_castps_si128(_mm_loadu_ps(q + 6 * W)));
      x7 = _mm_xor_si128(x7, _mm_castps_si128(_mm_loadu_ps(q + 7 * W)));
    }
    for (size_t k = 0; k < rem; k++) { uint32_t v; std::memcpy(&v, q + k, sizeof(v)); tail ^= v; }
  }
  __m128i x = _mm_xor_si128(_mm_xor_si128(_mm_xor_si128(x0, x1), _mm_xor_si128(x2, x3)),
                            _mm_xor_si128(_mm_xor_si128(x4, x5), _mm_xor_si128(x6, x7)));
  alignas(16) uint32_t tmp[4]; _mm_store_si128((__m128i *)tmp, x);
  for (uint32_t v : tmp) tail ^= v;
  return tail;
#elif defined(__aarch64__) || defined(_M_ARM64)
  // AArch64 only (matches cpu_simd.h, incl. the MSVC ARM64 _M_ARM64 alias):
  // 32-bit ARMv7 doesn't pull in arm_neon.h, so it uses the scalar read
  // fallback below.
  constexpr size_t W = 4;
  const size_t step = 8 * W;
  uint32x4_t x0 = vdupq_n_u32(0), x1 = x0, x2 = x0, x3 = x0;
  uint32x4_t x4 = x0, x5 = x0, x6 = x0, x7 = x0;
  uint64_t tail = 0;
  const size_t nblk = M / step, rem = M - nblk * step;
  for (uint64_t it = 0; it < iters; it++)
  {
    const float *q = p;
    for (size_t b = 0; b < nblk; b++, q += step)
    {
      x0 = veorq_u32(x0, vreinterpretq_u32_f32(vld1q_f32(q + 0 * W)));
      x1 = veorq_u32(x1, vreinterpretq_u32_f32(vld1q_f32(q + 1 * W)));
      x2 = veorq_u32(x2, vreinterpretq_u32_f32(vld1q_f32(q + 2 * W)));
      x3 = veorq_u32(x3, vreinterpretq_u32_f32(vld1q_f32(q + 3 * W)));
      x4 = veorq_u32(x4, vreinterpretq_u32_f32(vld1q_f32(q + 4 * W)));
      x5 = veorq_u32(x5, vreinterpretq_u32_f32(vld1q_f32(q + 5 * W)));
      x6 = veorq_u32(x6, vreinterpretq_u32_f32(vld1q_f32(q + 6 * W)));
      x7 = veorq_u32(x7, vreinterpretq_u32_f32(vld1q_f32(q + 7 * W)));
    }
    for (size_t k = 0; k < rem; k++) { uint32_t v; std::memcpy(&v, q + k, sizeof(v)); tail ^= v; }
  }
  uint32x4_t x = veorq_u32(veorq_u32(veorq_u32(x0, x1), veorq_u32(x2, x3)),
                           veorq_u32(veorq_u32(x4, x5), veorq_u32(x6, x7)));
  alignas(16) uint32_t tmp[4]; vst1q_u32(tmp, x);
  for (uint32_t v : tmp) tail ^= v;
  return tail;
#else
  uint64_t acc = 0;
  for (uint64_t it = 0; it < iters; it++)
    for (size_t i = 0; i < M; i++) { uint32_t v; std::memcpy(&v, p + i, sizeof(v)); acc ^= v; }
  return acc;
#endif
}

// ---- Streaming write (fill) + copy -----------------------------------------
// Cache-resident store-bandwidth kernels (the L1 write/copy rows).  libc
// memset/memcpy CANNOT be used here: they switch to non-temporal stores above
// a size threshold (verified on Apple: "L1" writes landed at DRAM bandwidth),
// which bypasses the cache being measured.  Plain vector stores stay cached.
// The per-pass barrier keeps clang from dead-store-eliminating all but the
// last pass (stores of identical data to the same location are legally
// collapsible); MSVC cl.exe gets _ReadWriteBarrier.

#if defined(_MSC_VER) && !defined(__clang__)
#define CPU_BASE_MEMBAR() _ReadWriteBarrier()
#else
#define CPU_BASE_MEMBAR() asm volatile("" ::: "memory")
#endif

static void writeBufferFill(float *p, size_t M, uint64_t iters)
{
  for (uint64_t it = 0; it < iters; it++)
  {
    CPU_BASE_MEMBAR();
    const float fv = 1.0f + (float)(it & 7);
#if defined(__AVX512F__)
    constexpr size_t W = 16;
    const __m512 v = _mm512_set1_ps(fv);
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *q = p;
    for (size_t b = 0; b < nblk; b++, q += 4 * W)
    {
      _mm512_storeu_ps(q + 0 * W, v);
      _mm512_storeu_ps(q + 1 * W, v);
      _mm512_storeu_ps(q + 2 * W, v);
      _mm512_storeu_ps(q + 3 * W, v);
    }
    for (size_t k = 0; k < rem; k++) q[k] = fv;
#elif defined(__AVX2__)
    constexpr size_t W = 8;
    const __m256 v = _mm256_set1_ps(fv);
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *q = p;
    for (size_t b = 0; b < nblk; b++, q += 4 * W)
    {
      _mm256_storeu_ps(q + 0 * W, v);
      _mm256_storeu_ps(q + 1 * W, v);
      _mm256_storeu_ps(q + 2 * W, v);
      _mm256_storeu_ps(q + 3 * W, v);
    }
    for (size_t k = 0; k < rem; k++) q[k] = fv;
#elif defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
    constexpr size_t W = 4;
    const __m128 v = _mm_set1_ps(fv);
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *q = p;
    for (size_t b = 0; b < nblk; b++, q += 4 * W)
    {
      _mm_storeu_ps(q + 0 * W, v);
      _mm_storeu_ps(q + 1 * W, v);
      _mm_storeu_ps(q + 2 * W, v);
      _mm_storeu_ps(q + 3 * W, v);
    }
    for (size_t k = 0; k < rem; k++) q[k] = fv;
#elif defined(__aarch64__) || defined(_M_ARM64)
    constexpr size_t W = 4;
    const float32x4_t v = vdupq_n_f32(fv);
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *q = p;
    for (size_t b = 0; b < nblk; b++, q += 4 * W)
    {
      vst1q_f32(q + 0 * W, v);
      vst1q_f32(q + 1 * W, v);
      vst1q_f32(q + 2 * W, v);
      vst1q_f32(q + 3 * W, v);
    }
    for (size_t k = 0; k < rem; k++) q[k] = fv;
#else
    for (size_t i = 0; i < M; i++) p[i] = fv;
#endif
  }
}

static void copyBufferVec(float *dst, const float *src, size_t M, uint64_t iters)
{
  for (uint64_t it = 0; it < iters; it++)
  {
    CPU_BASE_MEMBAR();
#if defined(__AVX512F__)
    constexpr size_t W = 16;
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *d = dst; const float *s2 = src;
    for (size_t b = 0; b < nblk; b++, d += 4 * W, s2 += 4 * W)
    {
      _mm512_storeu_ps(d + 0 * W, _mm512_loadu_ps(s2 + 0 * W));
      _mm512_storeu_ps(d + 1 * W, _mm512_loadu_ps(s2 + 1 * W));
      _mm512_storeu_ps(d + 2 * W, _mm512_loadu_ps(s2 + 2 * W));
      _mm512_storeu_ps(d + 3 * W, _mm512_loadu_ps(s2 + 3 * W));
    }
    for (size_t k = 0; k < rem; k++) d[k] = s2[k];
#elif defined(__AVX2__)
    constexpr size_t W = 8;
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *d = dst; const float *s2 = src;
    for (size_t b = 0; b < nblk; b++, d += 4 * W, s2 += 4 * W)
    {
      _mm256_storeu_ps(d + 0 * W, _mm256_loadu_ps(s2 + 0 * W));
      _mm256_storeu_ps(d + 1 * W, _mm256_loadu_ps(s2 + 1 * W));
      _mm256_storeu_ps(d + 2 * W, _mm256_loadu_ps(s2 + 2 * W));
      _mm256_storeu_ps(d + 3 * W, _mm256_loadu_ps(s2 + 3 * W));
    }
    for (size_t k = 0; k < rem; k++) d[k] = s2[k];
#elif defined(__SSE2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
    constexpr size_t W = 4;
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *d = dst; const float *s2 = src;
    for (size_t b = 0; b < nblk; b++, d += 4 * W, s2 += 4 * W)
    {
      _mm_storeu_ps(d + 0 * W, _mm_loadu_ps(s2 + 0 * W));
      _mm_storeu_ps(d + 1 * W, _mm_loadu_ps(s2 + 1 * W));
      _mm_storeu_ps(d + 2 * W, _mm_loadu_ps(s2 + 2 * W));
      _mm_storeu_ps(d + 3 * W, _mm_loadu_ps(s2 + 3 * W));
    }
    for (size_t k = 0; k < rem; k++) d[k] = s2[k];
#elif defined(__aarch64__) || defined(_M_ARM64)
    constexpr size_t W = 4;
    const size_t nblk = M / (4 * W), rem = M - nblk * (4 * W);
    float *d = dst; const float *s2 = src;
    for (size_t b = 0; b < nblk; b++, d += 4 * W, s2 += 4 * W)
    {
      vst1q_f32(d + 0 * W, vld1q_f32(s2 + 0 * W));
      vst1q_f32(d + 1 * W, vld1q_f32(s2 + 1 * W));
      vst1q_f32(d + 2 * W, vld1q_f32(s2 + 2 * W));
      vst1q_f32(d + 3 * W, vld1q_f32(s2 + 3 * W));
    }
    for (size_t k = 0; k < rem; k++) d[k] = s2[k];
#else
    for (size_t i = 0; i < M; i++) dst[i] = src[i];
#endif
  }
}

} // anonymous namespace
} // namespace xpupeak_cpu

#endif // ENABLE_CPU
#endif // XPUPEAK_CPU_KERN_BASE_COMPUTE_H
