// mad_chain.glsl -- the chain shapes every compute-peak shader races.
//
// Each .comp that includes this is compiled twice: plain, giving the squaring
// recurrence, and with -DMAD_CHAIN_AFFINE, giving the affine one over
// MAD_CHAINS independent accumulators.
//
//     x   = x*x + c                     (c a per-lane loop invariant)
//     x_k = a*x_k + b                   (a, b per-lane loop invariants)
//
// runComputeKernel times both -- the affine one at two subgroup widths for the
// float families -- and reports the fastest.  Why two shapes and two widths:
// *The second float shape* in include/common/kernel-rules.md.  Both spell
// exactly 16 chain instructions per MAD_16, so the per-work-item op budget is
// the same and the readings compare; only how many MAD_16s one loop trip holds
// differs (CHAIN_TRIP, below).
//
// The includer may set, before including this file:
//
// - MAD_CHAINS, to hold the chain state at ~4 32-bit registers per lane
//   whatever the vector width.  For 32-bit accumulators, mp's and bf16's among
//   them, that is 4 chains at width 1, 2 at width 2, 1 at width 4.  Two fp16
//   accumulators share one register, so compute_hp_v* have 8, 4 and 2.
// - MAD_CHAIN_INTEGER, which integer shaders must: it selects a rotating
//   second shape, because an integer affine chain folds legally (below).
// - MAD_OP, the mad, by default the fma() builtin, which costs nothing against
//   a contracted expression on any Vulkan driver measured.  Integer shaders
//   redefine it, since fma() is float-only.  compute_hp_v* make it the
//   contracted a*b + c, the form measured at fp16's full rate on an Arc A380.

#ifndef MAD_CHAIN_GLSL
#define MAD_CHAIN_GLSL

#ifndef MAD_CHAINS
#define MAD_CHAINS 4
#endif

#ifndef MAD_OP
#define MAD_OP(d, m1, m2, ad)  d = fma(m1, m2, ad);
#endif

// Spacing between the seeds of two chains: the widest vector any shader here
// uses.  A vector seed spans (A, A+1, ... A+W-1), so chains started 1 apart
// share a scalar chain, and a compiler that scalarises vectors runs it once:
// NVIDIA ran 3 of double2's 4 chains, which read 4/3 high (*The MAD chain* in
// include/common/kernel-rules.md).
#define MAD_CHAIN_STRIDE 4

#if defined(MAD_CHAIN_AFFINE) && defined(MAD_CHAIN_INTEGER)

  // The integer families' second shape rotates the multiplier through the
  // other accumulators.  An integer affine chain folds legally, and Apple's
  // OpenCL compiler does fold it: *The second integer shape* in
  // include/common/kernel-rules.md.  It needs two accumulators to stay
  // quadratic, so it never drops to one chain the way the affine shape does at
  // width 4.
  #if MAD_CHAINS == 4
    #define CHAIN_DECL(T, seed, inv)                                          \
        T c = (inv);                                                          \
        T x0 = (seed);                         T x1 = (seed) + T(MAD_CHAIN_STRIDE); \
        T x2 = (seed) + T(2*MAD_CHAIN_STRIDE); T x3 = (seed) + T(3*MAD_CHAIN_STRIDE);
    #define MAD_GROUP    MAD_OP(x0, x0, x1, c) MAD_OP(x1, x1, x2, c) \
                         MAD_OP(x2, x2, x3, c) MAD_OP(x3, x3, x0, c)
    #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0); x1 = f(x1); x2 = f(x2); x3 = f(x3);
    #define CHAIN_RESULT ((x0 + x1) + (x2 + x3))
  #else
    #define CHAIN_DECL(T, seed, inv)                                          \
        T c = (inv);  T x0 = (seed);  T x1 = (seed) + T(MAD_CHAIN_STRIDE);
    #define MAD_GROUP    MAD_OP(x0, x0, x1, c) MAD_OP(x1, x1, x0, c)
    #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                         MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0); x1 = f(x1);
    #define CHAIN_RESULT (x0 + x1)
  #endif

#elif defined(MAD_CHAIN_AFFINE)

  #if MAD_CHAINS == 8
    #define CHAIN_DECL(T, seed, inv)                                          \
        T a = (inv);  T b = a + T(2);                                         \
        T x0 = (seed);                         T x1 = (seed) + T(MAD_CHAIN_STRIDE); \
        T x2 = (seed) + T(2*MAD_CHAIN_STRIDE); T x3 = (seed) + T(3*MAD_CHAIN_STRIDE); \
        T x4 = (seed) + T(4*MAD_CHAIN_STRIDE); T x5 = (seed) + T(5*MAD_CHAIN_STRIDE); \
        T x6 = (seed) + T(6*MAD_CHAIN_STRIDE); T x7 = (seed) + T(7*MAD_CHAIN_STRIDE);
    #define MAD_GROUP    MAD_OP(x0, a, x0, b) MAD_OP(x1, a, x1, b) \
                         MAD_OP(x2, a, x2, b) MAD_OP(x3, a, x3, b) \
                         MAD_OP(x4, a, x4, b) MAD_OP(x5, a, x5, b) \
                         MAD_OP(x6, a, x6, b) MAD_OP(x7, a, x7, b)
    #define MAD_16       MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0); x1 = f(x1); x2 = f(x2); x3 = f(x3); \
                         x4 = f(x4); x5 = f(x5); x6 = f(x6); x7 = f(x7);
    #define CHAIN_RESULT (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)))
  #elif MAD_CHAINS == 4
    #define CHAIN_DECL(T, seed, inv)                                          \
        T a = (inv);  T b = a + T(2);                                         \
        T x0 = (seed);                         T x1 = (seed) + T(MAD_CHAIN_STRIDE); \
        T x2 = (seed) + T(2*MAD_CHAIN_STRIDE); T x3 = (seed) + T(3*MAD_CHAIN_STRIDE);
    #define MAD_GROUP    MAD_OP(x0, a, x0, b) MAD_OP(x1, a, x1, b) \
                         MAD_OP(x2, a, x2, b) MAD_OP(x3, a, x3, b)
    #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0); x1 = f(x1); x2 = f(x2); x3 = f(x3);
    #define CHAIN_RESULT ((x0 + x1) + (x2 + x3))
  #elif MAD_CHAINS == 2
    #define CHAIN_DECL(T, seed, inv)                                          \
        T a = (inv);  T b = a + T(2);                                         \
        T x0 = (seed); T x1 = (seed) + T(MAD_CHAIN_STRIDE);
    #define MAD_GROUP    MAD_OP(x0, a, x0, b) MAD_OP(x1, a, x1, b)
    #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                         MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0); x1 = f(x1);
    #define CHAIN_RESULT (x0 + x1)
  #else
    #define CHAIN_DECL(T, seed, inv)                                          \
        T a = (inv);  T b = a + T(2);                                         \
        T x0 = (seed);
    #define MAD_GROUP    MAD_OP(x0, a, x0, b)
    #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                         MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                         MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                         MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
    #define CHAIN_MAP(f) x0 = f(x0);
    #define CHAIN_RESULT (x0)
  #endif

#else  // squaring form -- one chain at every width

  #define CHAIN_DECL(T, seed, inv)  T c = (inv);  T x0 = (seed);
  #define MAD_GROUP    MAD_OP(x0, x0, x0, c)
  #define MAD_16       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP \
                       MAD_GROUP MAD_GROUP MAD_GROUP MAD_GROUP
  #define CHAIN_MAP(f) x0 = f(x0);
  #define CHAIN_RESULT (x0)

#endif

// 128 chain instructions in one trip, for the shaders whose accumulator
// round-trips through a narrow type once per trip (mp, bf16): the conversion
// amortises instead of sitting in the critical path.
#define MAD_128  MAD_16 MAD_16 MAD_16 MAD_16 MAD_16 MAD_16 MAD_16 MAD_16

// One loop trip of the fp32/fp16 shaders, and how many of them make n MAD_16s.
// The squaring build runs 128 chain instructions a trip, because the trip
// counter is an op nobody counts and Apple's compilers keep the loop as
// written.  The affine build keeps 16: deeper, it gained nothing on any GPU
// measured and cost llvmpipe's emulated fp16 26-43%.  The rule is *The MAD
// chain* in include/common/kernel-rules.md.
#ifdef MAD_CHAIN_AFFINE
  #define CHAIN_TRIP        MAD_16
  #define CHAIN_TRIPS(n16)  (n16)
#else
  #define CHAIN_TRIP        MAD_128
  #define CHAIN_TRIPS(n16)  ((n16) / 8)
#endif

#endif // MAD_CHAIN_GLSL
