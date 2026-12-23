#ifndef XPUPEAK_KERNEL_CONSTANTS_H
#define XPUPEAK_KERNEL_CONSTANTS_H

// The numbers every backend's kernels share, and the data their buffers hold.
// How a kernel has to be shaped, and why, is include/common/kernel-rules.md.

#include <algorithm>
#include <cstdint>

// ---------------------------------------------------------------------------
// Budgets per work-item.  Kernel sources hard-code the same numbers: change
// one here and change every matching kernel, and the other way round.
// ---------------------------------------------------------------------------

// Elements a work-item reads in one global bandwidth kernel.
static const unsigned int FETCH_PER_WI = 16;

// Passes over local memory in one local bandwidth kernel.
static const unsigned int LMEM_REPS = 64;

// Texels a work-item reads in one image bandwidth kernel.
static const unsigned int IMAGE_FETCH_PER_WI = 16;

// Ops of the fp32, fp16, bf16 and mixed-precision chains: 16 trips of
// MAD_128, 2 ops a MAD.
static const unsigned int COMPUTE_FP_WORK_PER_WI = 4096;

// Ops of the fp64 chain in Vulkan, oneAPI and ROCm.  fp64 runs at 1/16 to
// 1/64 of fp32 on most consumer GPUs, and a kernel with fp32's budget trips
// the watchdog of some drivers (RDNA4 under RADV).
static const unsigned int COMPUTE_DP_WORK_PER_WI = 512;

// Ops of the int32, int24, int16 and int8 chains: 64 trips of MAD_16.
static const unsigned int COMPUTE_INT_WORK_PER_WI = 2048;

// Ops of the int8 dot-product kernels: 512 steps of two dots, 8 ops a dot,
// however many chains share them.
static const unsigned int COMPUTE_INT8_DP_WORK_PER_WI = 8192;

// Ops of a tensor-core run: 256 MulAdds of a 16x16x16 tile by a 32-wide
// subgroup (16*16*16 * 2 * 256 / 32).  Vulkan's coopmat_*.comp and CUDA's
// fp16, bf16 and int8 WMMA kernels run four times it (kCoopGroupScale in
// src/vulkan/coopmat.cpp).
static const unsigned int COOPMAT_WORK_PER_WI = 65536;

// MulAdds in one CM_MMA_TRIP of src/vulkan/shaders/coopmat_chain.glsl, in both
// its shapes.  The host pushes a trip count of the MulAdd budget over this,
// which divides exactly for every tile seen so far.
static const unsigned int COOPMAT_MMA_PER_TRIP = 16;

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// A second chain shape that reads more than this many times the squaring one
// was folded by the compiler, and is refused.  Real gains top out near 4x
// (Intel's CPU OpenCL runtime, from independent chains); the one fold seen
// was 15.5x.
static const float MAX_ALT_CHAIN_RATIO = 6.0f;

// The largest work-group used, whatever the device offers.  The 16-wide
// kernels hold a float16 or double16 accumulator, and at 1024 work-items that
// outgrows an RTX 5060's register file (CL_OUT_OF_RESOURCES).
static const unsigned int MAX_WG_SIZE = 256;

// Global work-items per launch, scaled to the compute units so a large GPU is
// not left half busy.  The floor of 32M serves small devices and an unknown
// count: pass 0.  Each test's buffer and heap budgets still cap it.
static inline uint64_t targetGlobalThreads(uint32_t numCUs)
{
  const uint64_t kFloor = 32ULL << 20;            // 32M
  const uint64_t scaled = (uint64_t)numCUs * 2048ULL * (uint64_t)MAX_WG_SIZE;
  return std::max(kFloor, scaled);
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

// Fills an array with pseudo-random finite floats, which a GPU's transparent
// memory compression cannot shrink.
void populate(float *ptr, uint64_t N);

#endif  // XPUPEAK_KERNEL_CONSTANTS_H
