#ifndef XPUPEAK_KERNEL_CONSTANTS_H
#define XPUPEAK_KERNEL_CONSTANTS_H

// What every backend's kernels share: the per-work-item op and byte budgets
// their sources hard-code, the rules of the image walks and the MAD chain,
// the guard on an alternative chain, the work-group cap and global dispatch
// size, and the data the bandwidth tests' buffers hold (populate()).

#include <algorithm>
#include <cstdint>

// ---------------------------------------------------------------------------
// Benchmark tuning constants
//
// These MUST match the hard-coded values in kernel / shader source files.
// If you change a value here, update every matching kernel too (and vice versa).
// ---------------------------------------------------------------------------

// global_bandwidth_kernels.cl
static const unsigned int FETCH_PER_WI = 16;

// local_bandwidth_kernels.cl
static const unsigned int LMEM_REPS = 64;

// image_bandwidth_kernels.cl
static const unsigned int IMAGE_FETCH_PER_WI = 16;

// The image read must never go through a sampler the shader compiler cannot
// see.  Vulkan's VkSampler is a descriptor bound at dispatch time, so a shader
// that samples through it compiles to OpImageSampleExplicitLod and the compiler
// cannot fold away filter and address-mode resolution it will not know until
// the descriptor is bound -- the texture unit redoes that on every request.
// NVIDIA is indifferent, which keeps the cost out of sight there; sampled
// through Vulkan, a Mali G615 reads 6.25 GBPS against the 14.4 OpenCL gets
// through the same memory path, and llvmpipe splits 20.1 vs 32.7 the same way.
// texelFetch is the fix, and is what OpenCL's read_imagef(int2) and SYCL's
// unsampled read() already compile to.  The samplers the other backends use
// are compile-time constants -- Metal's constexpr sampler, OpenCL's inline
// sampler_t, CUDA's CU_TR_FILTER_MODE_POINT texture descriptor -- so those
// compilers do know the filter mode and none of them pays this.
//
// The filtered path is worth measuring, but it is a different quantity and has
// its own row -- Metal's texture-sample, where the texture is deliberately
// cache-resident so the filter units, not DRAM, are the limiter.
//
// Image bandwidth races walk shapes, the same way the compute tests race two
// MAD-chain shapes and for the same reason: no single shape is best on every
// vendor.  Here the variable is the image's memory layout, which is the
// driver's choice and not visible through any of these APIs.
//
// Two of the shapes are 1D runs.  A row-major walk gives a warp 32 texels along
// x -- ideal for a linear surface, but 8 scattered chunks of a block-linear one
// -- and the transposed walk is the mirror image.  On an RTX 5060 that is worth
// 270 vs 419 GBPS through CUDA (whose CUarray is always block-linear) while
// Vulkan reads ~415 either way, so a row-major-only test would report the same
// texture path 1.5x apart across APIs.
//
// A 1D run of either orientation still loses half of a *swizzled* layout.  Mali
// stores an optimal-tiled image in 16x16 u-order blocks, where a 64-byte line
// holds a 2x2 quad of RGBA32F texels, so a walk along x takes two texels from
// each line and drops the other two -- and the transpose fails identically on
// the other axis.  With only those two, a Mali G615 reads 7.29 and 6.53 GBPS
// against a 14.2 GBPS global roof.  So the Vulkan backend also races blocked
// shapes, where a run of TILE_W*TILE_H consecutive lanes covers a 2D block and
// one line is consumed by one warp.  That is worth 2x on Mali (14.9) and 14% on
// an M1 Pro (154 -> 176, its global roof): Apple swizzles too.  Which block
// size wins is the swizzle granularity and the two disagree -- Mali climbs to
// 16x16, Apple peaks at 2x2 -- so both ends run.
//
// OpenCL, oneAPI and WebGPU race the same four shapes, all of them
// divide-free: the extent and the block are powers of two, so every
// coordinate is a shift and a mask, where a divide by a run-time value is a
// long emulated sequence on a GPU without an integer divider -- Intel's among
// them.  With the 1D shapes alone, and three divides a fetch, an Arc A380
// reads about half its Vulkan rate through OpenCL and oneAPI.  CUDA, ROCm and
// Metal carry the two 1D shapes alone: on an M1 Pro that leaves Metal at 160
// where Vulkan's blocked walk reaches 176.  Mali's OpenCL images are evidently
// linear, since they sit at the roof on the row-major walk.
//
// Unlike the MAD chains, no walk can flatter the result and no ratio guard is
// needed: every shape reads every pixel exactly once, so the byte count is
// identical and only the access order differs.
//
// Global bandwidth does NOT race, and that is deliberate.  OpenCL carries two
// shapes -- `_local_offset`, where each work-group owns a contiguous
// FETCH_PER_WI*local_size block, and `_global_offset`, a grid-stride sweep --
// and reports the faster; the other six GPU backends implement the local-offset
// one alone.  Measured across an RTX 5060, pocl and Intel OpenCL on a
// Threadripper, and an M1 Pro, grid-stride never wins by more than 0.6% (all of
// it on the 5060, at or below run-to-run noise) while local-offset is up to
// 9.5% ahead on the CPU runtimes.  So the shape every GPU backend has is the one
// that wins where it matters, and porting the twin to the other six would
// double their global-bandwidth budget to chase 0.6%.  The OpenCL race stays
// as the canary: --verbose prints both rates, and if a device ever shows
// grid-stride ahead by a real margin, that is the signal to port it.

// ---------------------------------------------------------------------------
// The MAD chain, shared by every compute kernel in every GPU backend
//
//   MAD_4(x, c):  x = x*x + c;  four times over.
//
// Every GPU backend spells this in its own language, but the shape is fixed and
// the rules below are what keep the numbers meaningful.  Change one and you
// change what every compute row measures.
//
//  - One live value per lane.  c is a per-thread loop invariant, so vector
//    width W keeps W+1 values live, not 2W.  A ping-pong form
//    (x = c*x + c; c = x*c + x) keeps 2W live: on Apple GPUs that halves fp32
//    throughput at W=5..8 and fp16 at W>=9, with an identical instruction
//    count -- the same MADs simply issue at half rate.  Fewer live values
//    also keeps the wide variants off the spill cliff on CPU-backed OpenCL
//    and Vulkan devices, where vector registers are architectural and scarce.
//
//  - One MAD per statement.  MAD_16 is 16 MADs = 32 ops, the unit the
//    per-work-item totals below count in.
//
//  - The squaring shape runs 128 chain instructions per loop trip (MAD_128).
//    The trip counter's add, compare and branch are ops the per-work-item
//    budget does not count, and Apple's compilers keep the loop as written:
//    on an M1 Pro the identical chain reads 4.45 TFLOPS at 16 per trip and
//    5.13 at 128, against a 5.31 peak, and a runtime trip count reads the
//    same.  At 16 per trip that 16% would put fp32 below mixed precision,
//    which is 128 deep.  Compilers that unroll lose nothing: Intel's OpenCL
//    compiler turns both depths into the same 256-instruction trip.  16-wide
//    vectors keep MAD_16 -- already 256 lane-FMAs a trip -- because as one
//    straight-line trip Intel's CPU OpenCL runtime stops vectorising
//    float16 across work-items, 1962 -> 829 GFLOPS on a Threadripper 3955WX.
//    The affine shape keeps 16 per trip in Vulkan, OpenCL and Metal: deeper,
//    it gains nothing on any GPU measured and costs llvmpipe's emulated fp16
//    26-43%.  oneAPI keeps both shapes at those depths and races a third, the
//    uniform-b affine chain at 128 a trip: its loops are pinned rolled
//    (#pragma unroll 1) on every device, Intel's GPUs included, where the
//    affine shape is the one that wins, but in place of its affine shape that
//    one costs Intel's CPU runtime up to 63% at widths 2-4 (compute_float.cpp
//    there has the numbers).  fp64 stays at 16: Vulkan's and
//    oneAPI's 512-op fp64 budget cannot fill a 128-deep trip at width 4, and
//    Apple GPUs, where the counter costs, have no fp64.
//
//  - Quadratic, never affine.  x = c*x + c is an affine recurrence: two steps
//    compose into c*c*x + c*c + c, so a compiler is free to hoist the
//    coefficient and halve the loop.  Squaring raises the polynomial degree,
//    so folding steps always costs more operations than it saves.  No
//    compiler in the toolchain set does the affine fold, but quadratic is
//    safe by construction rather than by luck.  The float families'
//    second shape (below), raced by every GPU backend but CUDA and ROCm, is
//    the exception, and MAX_ALT_CHAIN_RATIO guards it.
//
// Two recurrences, raced.  No single recurrence reaches peak on every vendor:
// the two dominant register files have opposite constraints.
//
//   x = x*x + c      reads {x, x, c}.  Intel Alchemist (Xe-HPG) halves any
//                    three-source mad whose operands are not all distinct
//                    registers, so this lands at 0.496 instructions per lane
//                    per clock on an Arc A380 -- at every vector width, every
//                    chain count and every work-group size.  Full rate on
//                    NVIDIA, Apple, Adreno and pre-Xe Intel.
//
//   x = a*x + b      a per-lane: three distinct registers.  NVIDIA is the
//                    mirror image and halves it at one chain, which four
//                    independent chains restore.
//
// On Alchemist three distinct registers are not enough either.  At SIMD32 a
// 32-lane fp32 value spans four GRFs, two in each register bank in the same
// order, and a mad that reads all three sources from one bank pays for the
// conflict -- which the allocator's natural layout makes the common case.  At
// SIMD16 each value sits in one bank and the conflict mostly goes away, but
// Vulkan's and OpenCL's fp16 then runs at its fp32 rate.  So Vulkan, OpenCL
// and oneAPI time the float families' affine chain at two sub-group widths:
// Vulkan at the width its pipelines are pinned to and at half of it, OpenCL
// and oneAPI at the compiler's choice and pinned to 16
// (intel_reqd_sub_group_size, reqd_sub_group_size, where it is offered).  On
// an Arc A380 (driver 8993), whose fp32 peak is ~5.0 TFLOPS, fp32 reads
// 4.78-4.83 in Vulkan, 3.92-3.95 in OpenCL and 4.08-4.12 in oneAPI at the
// compiler's width against 4.87-4.88, 4.93-4.98 and 4.85-4.88 at 16; mixed
// precision 3.44-3.55, 3.98-4.88 and 3.89 against 4.60-4.80, 4.68-4.89 and
// 4.60.  fp16 reads 9.48-9.56 at SIMD32 in Vulkan and OpenCL against 4.92-4.95
// at 16 -- but 9.50 at 16 in oneAPI, whose compiler keeps the packed rate
// there.  The two widths race as an xpupeak::FormRace (form_race.h) that drops
// only a clear loser: a tie at one vector width does not predict the next,
// because the allocator lays each width out afresh.
//
// A uniform addend is no substitute.  b = the kernel's scalar + 2 caps the
// conflict at one half of a mad, and IGC's own listing (ocloc -device
// acm-g11) shows it conflict-free at SIMD32 -- yet the same A380 reads it at
// 4.12 in Vulkan fp32 and 6.60 in Vulkan fp16, against 4.81 and 9.50 with b
// per-lane.  So b is per-lane (a + 2), and a listing is no substitute for
// timing.  oneAPI still races a uniform-b chain as its third kernel (see the
// loop-trip rule above).
//
// Vulkan, OpenCL and oneAPI race these and report the fastest.  Metal, which
// never runs on Alchemist, races the two shapes alone.  That covers every
// backend that can pin a sub-group width on Alchemist; WebGPU cannot, and
// races the two shapes and its float families' two spellings of the mad --
// fma() and a*b + c, one of which Dawn over D3D12 runs at half rate
// (src/webgpu/wgsl_shaders.h).
//
// CUDA and ROCm deliberately do not race.  Each targets a single vendor, and
// racing costs roughly 2x the compute-test budget: on NVIDIA the squaring
// chain is measured optimal at one chain (1.00 against 0.52 for a single
// affine chain, on both a 5060 and a 4060), so the second shape would be pure
// cost.  AMD is simply unmeasured -- measure both shapes on an AMD GPU before
// deciding, rather than paying for insurance nobody has priced.
//
// Integer families use a third shape rather than the affine one, because an
// integer affine recurrence is legally foldable (integer multiply and add are
// associative and distributive) and Apple's OpenCL compiler does fold it --
// int16/char16/short16 come back 15.5x inflated.  Their second shape rotates
// the multiplier through the other accumulators
//
//   x_k = x_k * x_(k+1) + c
//
// keeping three distinct source registers and instruction-level parallelism
// while staying quadratic, so no closed form exists to fold to.  Floating
// point keeps the affine shape: the same fold there needs FP reassociation,
// which nothing in the toolchain set does by default.
//
//  - The kernel must store x, never c.  c is loop-invariant; storing it lets
//    the entire chain be dead-coded away and produces an absurd number.
//
//  - No two scalar chains may start on the same value.  Independent chains
//    under the same recurrence stay bitwise identical forever, and a compiler
//    that scalarises vectors then CSEs one of them away -- the reading comes
//    out inflated by chains/(chains-1), too small for MAX_ALT_CHAIN_RATIO to
//    catch.  A width-W vector seed already spans (A, A+1, ... A+W-1) across
//    its own components, so chain k must start at least W past chain k-1, not
//    1 past.  Started 1 apart, the affine width-2 shapes read 4/3 high on
//    NVIDIA fp64 (Vulkan double2 423 GFLOPS on a 5060 whose FP64 units cap
//    near 335).  It does not apply to the rotating integer shape, which
//    rewrites x_k from another accumulator, so equal seeds diverge on the
//    first instruction.
//
// Narrow integer types (char/short) drive x to a fixed point within a few
// squarings.  That is fine -- integer multiply is fixed-latency on every
// target here -- but it is why the terminal store matters.
// ---------------------------------------------------------------------------

// Reject an alt-chain reading more than this many times the squaring reading:
// past this it is a compiler that folded the chain, not silicon that liked the
// shape.  Measured legitimate gains top out near 4x (Intel's CPU OpenCL runtime
// goes 402 -> 1633 GFLOPS purely on the independent chains); the one observed
// fold was 15.5x.
static const float MAX_ALT_CHAIN_RATIO = 6.0f;

// compute_sp/hp/mp_kernels.cl  (16 iters * MAD_128 * 2 ops per MAD = 4096)
static const unsigned int COMPUTE_FP_WORK_PER_WI = 4096;

// fp64 runs at 1/16-1/64 of fp32 on most consumer GPUs, so the same per-WI
// budget as fp32 produces a kernel that's long enough to trip the GPU
// watchdog on some drivers (at the fp32 budget RDNA4 + RADV hard-recovers on
// dvec2/dvec4 fma loops).  Vulkan, oneAPI and ROCm use this.
static const unsigned int COMPUTE_DP_WORK_PER_WI = 512;

// compute_integer/int24/char/short_kernels.cl  (64 iters * MAD_16 * 2 = 2048)
static const unsigned int COMPUTE_INT_WORK_PER_WI = 2048;

// The int8 dot-product kernels (compute_int8_dp_kernels.cl,
// compute_int8_dp.cu / .hip, compute_int8_dp_v*.comp and WebGPU's
// makeComputeInt8DpWgsl()).
// oneAPI has no such test -- see the Gotchas in src/oneapi/AGENTS.md.
// Each dot is 4 INT8 multiply-adds = 8 ops.  All of them spell the chain the
// same way -- one STEP is two dots into a pair of accumulators that feed each
// other -- and every variant issues 512 STEPs, so 1024 dots * 8 ops = 8192 per
// WI (1 chain = 64 iters * 8 steps, 8 chains = 64 * 1 * 8; OpenCL's v16 is
// 32 * 1 * 16).  Vulkan and WebGPU also race a second shape, four
// accumulators in a cycle, over the same 1024 dots.  Read the comment at the
// top of any of those files (Vulkan's is shaders/dp4a_chain.glsl) for why the
// chain has to be shaped that way; a different shape silently reports a wrong
// number.
static const unsigned int COMPUTE_INT8_DP_WORK_PER_WI = 8192;

// The unit tensor-core runs are budgeted in: 256 MulAdds of a 16x16x16 tile
// per 32-wide subgroup.  Per subgroup: M*N*K*2*MulAdds = 2,097,152 ops; per
// work-item: 2,097,152 / 32 = 65,536 ops.  Vulkan's coopmat_*.comp run four
// times it per work-group (kCoopGroupScale in src/vulkan/coopmat.cpp), as
// CUDA's fp16, bf16 and int8 WMMA kernels do.
static const unsigned int COOPMAT_WORK_PER_WI = 65536;

// MulAdds in one trip of the coopmat inner loop.  Must match CM_MMA_PER_TRIP
// in src/vulkan/shaders/coopmat_chain.glsl: the host pushes the trip count,
// the shader runs this many MulAdds per trip, and the product is the MulAdd
// budget above.  Every tile seen so far -- 8x8x8, 8x8x16, 8x8x32, 16x16x16,
// 16x16x32, at subgroup 32 and 64 -- divides exactly by it, so the budget is
// hit on the nose rather than rounded.
static const unsigned int COOPMAT_MMA_PER_TRIP = 16;

// Max work-group size cap.  Hardware may report higher (1024 on most NVIDIA
// GPUs), but the cap is 256 because the v16 kernels hold a float16/double16
// accumulator.  Two such values a thread (~50-64 registers) at localSize=1024
// exceed the SM register file on e.g. an RTX 5060 (65536 regs/SM), and
// clEnqueueNDRangeKernel fails with CL_OUT_OF_RESOURCES.  The
// single-accumulator chain roughly halves that, but 256 leaves broad headroom
// across all devices, and no larger size has been measured on the hardware
// that fails.
static const unsigned int MAX_WG_SIZE = 256;

// Scale per-launch global thread count to the device's compute-unit count so
// modern high-CU GPUs (H100 132 SMs, MI300X 304 CUs, M3 Ultra 80 cores, etc.)
// don't get under-saturated by a fixed dispatch.  Mirrors the OpenCL backend's
// numCUs * computeWgsPerCU(=2048) * MAX_WG_SIZE(=256) formula.
//
// Floor = 32M to (1) keep small/low-CU devices at the fixed dispatch they are
// measured with and (2) keep a safe target when CU count is unknown (e.g.
// Vulkan on Intel / MoltenVK where no vendor property extension is advertised
// -- pass 0 and the floor takes over).  Realized dispatches are still clamped
// from above by per-test buffer / heap budgets.
static inline uint64_t targetGlobalThreads(uint32_t numCUs)
{
  const uint64_t kFloor = 32ULL << 20;            // 32M
  const uint64_t scaled = (uint64_t)numCUs * 2048ULL * (uint64_t)MAX_WG_SIZE;
  return std::max(kFloor, scaled);
}

// ---------------------------------------------------------------------------
// Benchmark data initialisation
// ---------------------------------------------------------------------------

// Fill an array with xorshift32 pseudo-random bit patterns.  Used to defeat
// transparent hardware memory compression that inflates apparent bandwidth
// when buffer content is predictable (sequential, zero-filled, or constant).
void populate(float *ptr, uint64_t N);

#endif  // XPUPEAK_KERNEL_CONSTANTS_H
