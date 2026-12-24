MSTRINGIFY(

// The alternate MAD chains, shared by every compute_*_alt_v* kernel.
//
// runComputeTest races them against the squaring chain (compute_*_v*) and
// reports the fastest, since no one shape peaks on every vendor:
// include/common/kernel-rules.md.  Every macro spells 16 chain instructions
// per _16, so a work-item's op count matches the kernel it is raced against.
//
// AF* (affine, x_k = a*x_k + b) is the float families' shape: 4 chains at
// vector width 1, 2 at width 2 and 1 from width 4 up.  Each family builds it
// twice where the host defines XPUPEAK_ALT_SG16: compute_*_alt_v* at the
// sub-group size the compiler picks, and compute_*_alt_sg16_v* pinned to 16
// with intel_reqd_sub_group_size.  Both are raced wherever 16 is offered: an
// Arc A380 loses a fifth of its fp32 rate at the SIMD32 its compiler picks,
// and half its fp16 rate at 16.
//
// RT* (rotating, x_k = x_k * x_(k+1) + c) is the integer families' shape,
// because an integer affine chain may legally be folded.  Apple's OpenCL
// compiler does fold it, and int16, char16 and short16 read 15.5x high.  It
// needs two accumulators to stay quadratic, so it never drops to one.  M24_*
// is the same shape spelled with mad24.
//
// MP* is the mixed-precision family's: AF* over fp32 accumulators, rounded to
// fp16 once per AF*_128 (MP*_NARROW, below).
//
// Chain seeds are CH_STRIDE apart, not 1.  At width 2 a step of 1 starts two
// scalar chains on one value, and a compiler may then keep only one of them:
// Vulkan's double2 read 4/3 high so (*The MAD chain*).  RT* and M24_* need no
// stride, since they rewrite x_k from another accumulator.
//
// The chain is a plain contracted expression, not fma() or mad(), for the
// reason compute_sp_kernels.cl gives.

\n#undef CH_MAD
\n#undef CH_STRIDE
\n#undef AF4_DECL
\n#undef AF4_G
\n#undef AF4_16
\n#undef AF4_128
\n#undef AF4_RES
\n#undef AF2_DECL
\n#undef AF2_G
\n#undef AF2_16
\n#undef AF2_128
\n#undef AF2_RES
\n#undef AF1_DECL
\n#undef AF1_G
\n#undef AF1_16
\n#undef AF1_128
\n#undef AF1_RES
\n#undef RT4_DECL
\n#undef RT4_G
\n#undef RT4_16
\n#undef RT4_RES
\n#undef RT2_DECL
\n#undef RT2_G
\n#undef RT2_16
\n#undef RT2_RES
\n#undef MP_NARROW
\n#undef MP4_NARROW
\n#undef MP2_NARROW
\n#undef MP1_NARROW
\n#undef M24_4_DECL
\n#undef M24_4_16
\n#undef M24_2_DECL
\n#undef M24_2_16
\n
\n#define CH_MAD(d, m1, m2, ad)  d = (m1) * (m2) + (ad);
\n#define CH_STRIDE 4
\n
\n#define AF4_DECL(T, seed, inv) T a = (inv); T b = a + (T)(2); T x0 = (seed); T x1 = (seed) + (T)(CH_STRIDE); T x2 = (seed) + (T)(2*CH_STRIDE); T x3 = (seed) + (T)(3*CH_STRIDE);
\n#define AF4_G                  CH_MAD(x0, a, x0, b) CH_MAD(x1, a, x1, b) CH_MAD(x2, a, x2, b) CH_MAD(x3, a, x3, b)
\n#define AF4_16                 AF4_G AF4_G AF4_G AF4_G
\n#define AF4_128                AF4_16 AF4_16 AF4_16 AF4_16 AF4_16 AF4_16 AF4_16 AF4_16
\n#define AF4_RES                ((x0 + x1) + (x2 + x3))
\n
\n#define AF2_DECL(T, seed, inv) T a = (inv); T b = a + (T)(2); T x0 = (seed); T x1 = (seed) + (T)(CH_STRIDE);
\n#define AF2_G                  CH_MAD(x0, a, x0, b) CH_MAD(x1, a, x1, b)
\n#define AF2_16                 AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G
\n#define AF2_128                AF2_16 AF2_16 AF2_16 AF2_16 AF2_16 AF2_16 AF2_16 AF2_16
\n#define AF2_RES                (x0 + x1)
\n
\n#define AF1_DECL(T, seed, inv) T a = (inv); T b = a + (T)(2); T x0 = (seed);
\n#define AF1_G                  CH_MAD(x0, a, x0, b)
\n#define AF1_16                 AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G
\n#define AF1_128                AF1_16 AF1_16 AF1_16 AF1_16 AF1_16 AF1_16 AF1_16 AF1_16
\n#define AF1_RES                (x0)
\n
\n#define RT4_DECL(T, seed, inv) T c = (inv); T x0 = (seed); T x1 = (seed) + (T)(1); T x2 = (seed) + (T)(2); T x3 = (seed) + (T)(3);
\n#define RT4_G                  CH_MAD(x0, x0, x1, c) CH_MAD(x1, x1, x2, c) CH_MAD(x2, x2, x3, c) CH_MAD(x3, x3, x0, c)
\n#define RT4_16                 RT4_G RT4_G RT4_G RT4_G
\n#define RT4_RES                ((x0 + x1) + (x2 + x3))
\n
\n#define RT2_DECL(T, seed, inv) T c = (inv); T x0 = (seed); T x1 = (seed) + (T)(1);
\n#define RT2_G                  CH_MAD(x0, x0, x1, c) CH_MAD(x1, x1, x0, c)
\n#define RT2_16                 RT2_G RT2_G RT2_G RT2_G RT2_G RT2_G RT2_G RT2_G
\n#define RT2_RES                (x0 + x1)
\n
\n// Mixed precision.  The accumulator is FT throughout, and each x_k is rounded
\n// to HT and back once per AF*_128, never once per MAC: the conversion is an
\n// uncounted instruction in the dependent chain, and an Arc A380 read 2.78
\n// TFLOPS that way against 4.89 for fp32.  Nor may the loop carry the HT value
\n// itself, which reads 0.12x on Intel's CPU runtime from width 4 up.  See
\n// *Mixed precision and bf16* in include/common/kernel-rules.md.
\n//
\n// No operand inside the loop is half, so a may differ between work-items, and
\n// is seeded from the lane id.  Folding is held off as it is for AF*: it takes
\n// FP reassociation, which nothing in the toolchain set does by default, and
\n// runComputeTest refuses a reading above MAX_ALT_CHAIN_RATIO.
\n
\n#define MP_NARROW(HT, FT, x)   x = convert_##FT(convert_##HT(x));
\n
\n#define MP4_NARROW(HT, FT)     MP_NARROW(HT,FT,x0) MP_NARROW(HT,FT,x1) MP_NARROW(HT,FT,x2) MP_NARROW(HT,FT,x3)
\n
\n#define MP2_NARROW(HT, FT)     MP_NARROW(HT,FT,x0) MP_NARROW(HT,FT,x1)
\n
\n#define MP1_NARROW(HT, FT)     MP_NARROW(HT,FT,x0)
\n
\n#define M24_MAD(d, m1, m2, ad)  d = mad24(m1, m2, ad);
\n
\n#define M24_4_DECL(T, seed, inv) T c = (inv); T x0 = (seed); T x1 = (seed) + (T)(1); T x2 = (seed) + (T)(2); T x3 = (seed) + (T)(3);
\n#define M24_4_G                  M24_MAD(x0, x0, x1, c) M24_MAD(x1, x1, x2, c) M24_MAD(x2, x2, x3, c) M24_MAD(x3, x3, x0, c)
\n#define M24_4_16                 M24_4_G M24_4_G M24_4_G M24_4_G
\n#define M24_4_RES                ((x0 + x1) + (x2 + x3))
\n
\n#define M24_2_DECL(T, seed, inv) T c = (inv); T x0 = (seed); T x1 = (seed) + (T)(1);
\n#define M24_2_G                  M24_MAD(x0, x0, x1, c) M24_MAD(x1, x1, x0, c)
\n#define M24_2_16                 M24_2_G M24_2_G M24_2_G M24_2_G M24_2_G M24_2_G M24_2_G M24_2_G
\n#define M24_2_RES                (x0 + x1)
\n

)
