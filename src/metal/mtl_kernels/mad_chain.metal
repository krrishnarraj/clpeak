// mad_chain.metal -- the affine MAD chain every compute_*_alt kernel expands.
//
// Prepended to every embedded .metal source by EmbedMetalKernels.cmake, since
// newLibraryWithSource compiles the string as-is and cannot resolve #include
// of a sibling file.
//
// runComputeKernel times the compute_* kernels' squaring chain and this one,
// x_k = a*x_k + b over N independent accumulators (a, b per-thread loop
// invariants), and reports the faster.  Both spell 16 chain instructions per
// _16, so the per-thread op budget is identical and the two readings are
// comparable.  N is 4 at vector width 1, 2 at width 2 and 1 from width 4 up.
//
// Why two shapes: *The second float shape* in include/common/kernel-rules.md.
// Apple GPUs are not the reason -- they run the squaring chain at full rate --
// but racing keeps every backend on the same footing.
//
// Chain seeds are CH_STRIDE apart, not 1.  At width 2 a step of 1 starts two
// scalar chains on one value, and a compiler may then run them once, which
// reads high: *The MAD chain* there.

#define CH_MAD(d, m1, m2, ad)  d = fma(m1, m2, ad);
#define CH_STRIDE 4

#define AF4_DECL(T, seed, inv) T a = (inv); T b = a + T(2); T x0 = (seed); T x1 = (seed) + T(CH_STRIDE); T x2 = (seed) + T(2*CH_STRIDE); T x3 = (seed) + T(3*CH_STRIDE);
#define AF4_G                  CH_MAD(x0, a, x0, b) CH_MAD(x1, a, x1, b) CH_MAD(x2, a, x2, b) CH_MAD(x3, a, x3, b)
#define AF4_16                 AF4_G AF4_G AF4_G AF4_G
#define AF4_RES                ((x0 + x1) + (x2 + x3))

#define AF2_DECL(T, seed, inv) T a = (inv); T b = a + T(2); T x0 = (seed); T x1 = (seed) + T(CH_STRIDE);
#define AF2_G                  CH_MAD(x0, a, x0, b) CH_MAD(x1, a, x1, b)
#define AF2_16                 AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G AF2_G
#define AF2_RES                (x0 + x1)

#define AF1_DECL(T, seed, inv) T a = (inv); T b = a + T(2); T x0 = (seed);
#define AF1_G                  CH_MAD(x0, a, x0, b)
#define AF1_16                 AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G AF1_G
#define AF1_RES                (x0)
