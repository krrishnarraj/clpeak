// dp4a_chain.glsl -- the dot-product chains every int8_dp shader runs.
//
// Each .comp that includes this is compiled three times, plain, with
// -DDP4A_CHAIN_ALT and with -DDP4A_NO_SAT, and runComputeKernel races them --
// the alt build at two subgroup widths too -- and reports the fastest.  The
// includer calls
//
//   DP_DECL_X(A)          once, with the push constant
//   DP_CHAIN_DECL(k, s)   for each independent chain k, seeded at s; chain
//                         seeds sit DP_CHAIN_STRIDE apart
//   DP_CHAIN_16(k)        for sixteen dots of chain k
//   DP_CHAIN_SUM(k)       for the value chain k leaves behind
//
// Each dotPacked4x8AccSatEXT is 4 signed INT8 multiply-adds into a 32-bit
// accumulator = 8 INT8 ops, on the uint32-packed operands that are the
// hardware-native form on NVIDIA, AMD and Intel; i8vec4 operands run ~6x
// slower on NVIDIA.  The int (not uint) operands are what make glslang pick
// the signed overload and emit OpSDotAccSat + PackedVectorFormat4x8Bit.
//
// The plain build is two accumulators feeding each other.  Three rules leave
// that shape, and breaking any of them reads a wrong number: *Dot products and
// matrix units* in include/common/kernel-rules.md.
//
// The alt build is four accumulators in a cycle, each dot multiplying the next
// two -- a = dot(b, c, a), b = dot(c, d, b), c = dot(d, a, c), d = dot(a, b,
// d) -- and keeps all three rules.  It is there for Alchemist's register
// banks.  Intel's compiler puts the first two operands it places for a
// three-source op in opposite banks (setupBankConflictsforMad in IGC's
// register allocator).  In the pair those are the two accumulators, so x
// shares a bank with the other multiplicand at every other dot.  In the cycle
// they are the two multiplicands, and consecutive members alternate banks
// cleanly.  It also has two dots in flight per chain where the pair has one.
// An Arc A380 read 13.0 TOPS with the pair pinned to SIMD32 and 17.1 with the
// cycle pinned to 16.
//
// The no-sat build is the pair with the dot and the accumulate as two
// operations, which a compiler folds into one instruction that does not
// saturate: `__dp4a`, and what WebGPU's dot4I8Packed becomes.  It is there for
// a driver that lowers the saturating form to several.  An RTX 4060 on Windows
// (621.24) read 8.4 TOPS here, where CUDA read 35.4 and WebGPU 30.2, and its
// driver calls both forms accelerated; that it helps there is not measured yet.
// It cannot read high: the pair has no
// closed form with or without the clamp, and an add left unfolded is one more
// operation that nobody counts.

#ifndef DP4A_CHAIN_GLSL
#define DP4A_CHAIN_GLSL

#ifdef DP4A_NO_SAT
  #define DP(p, q, acc)  (dotPacked4x8EXT(p, q) + (acc))
#else
  #define DP(p, q, acc)  dotPacked4x8AccSatEXT(p, q, acc)
#endif

#ifdef DP4A_CHAIN_ALT

  #define DP_CHAIN_STRIDE 16
  #define DP_DECL_X(A)  int dpBias = (A);
  #define DP_CHAIN_DECL(k, s)                                                 \
      int a##k = (s) + dpBias;       int b##k = (s) + dpBias + 4;             \
      int c##k = (s) + dpBias + 8;   int d##k = (s) + dpBias + 12;
  #define DP_CHAIN_4(k)                                                       \
      a##k = DP(b##k, c##k, a##k);  b##k = DP(c##k, d##k, b##k);              \
      c##k = DP(d##k, a##k, c##k);  d##k = DP(a##k, b##k, d##k);
  #define DP_CHAIN_SUM(k)  ((a##k + b##k) + (c##k + d##k))

#else

  #define DP_CHAIN_STRIDE 8
  // x holds four int8 lanes packed LSB->MSB: (A, A+1, A+2, A+3).
  #define DP_DECL_X(A)                                                        \
      int x = ((A) & 0xff)                                                    \
            | ((((A) + 1) & 0xff) << 8)                                       \
            | ((((A) + 2) & 0xff) << 16)                                      \
            | ((((A) + 3) & 0xff) << 24);
  #define DP_CHAIN_DECL(k, s)  int a##k = (s);  int b##k = (s) + 4;
  #define DP_CHAIN_4(k)                                                       \
      a##k = DP(x, b##k, a##k);  b##k = DP(x, a##k, b##k);                    \
      a##k = DP(x, b##k, a##k);  b##k = DP(x, a##k, b##k);
  #define DP_CHAIN_SUM(k)  (a##k + b##k)

#endif

#define DP_CHAIN_16(k)  DP_CHAIN_4(k) DP_CHAIN_4(k) DP_CHAIN_4(k) DP_CHAIN_4(k)

#endif // DP4A_CHAIN_GLSL
