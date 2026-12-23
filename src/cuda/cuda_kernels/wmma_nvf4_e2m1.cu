// NVFP4 (E2M1 + UE4M3 scale) tensor-core throughput via inline mma.sync PTX.
// Tile: m16n8k64 with fp32 accumulator.  This is the NVIDIA-native FP4 path
// (`.kind::mxf4nvf4`) introduced on Blackwell (sm_120a).
//
// NVFP4 differs from MXFP4 (`wmma_mxf4_e2m1.cu`) in the block-scale encoding:
//   * scale type is UE4M3 (a 4-exp/3-mant fp8 scale) instead of UE8M0
//   * block size is 16 elements (vs 32 for MXFP4), so over K=64 there are
//     four scale values per row -> `.scale_vec::4X` (MXFP4 uses ::2X)
// The E2M1 data path itself is identical: true 4-bit packed elements.  The
// scale arithmetic values are arbitrary for a throughput probe because all
// inputs are synthetic constants; only instruction issue rate matters.
//
// NOTE: with `.scale_vec::4X` the scale-selector pairs {byte-id, thread-id}
// MUST both be {0, 0} -- ptxas rejects the non-zero byte-id selectors that
// the `.scale_vec::2X` MXFP4 path accepts (e.g. {2,1}/{2,3}).
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k64 packed FP4 = 512 bytes / 32 threads = 16 bytes/thread = 4 x .b32
//   B: k64 x  n8 packed FP4 = 256 bytes / 32 threads =  8 bytes/thread = 2 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 threads = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*64*2) = 33,554,432;
// per thread = 1,048,576 (= 16 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_nvf4_e2m1(float *out, float A)
{
    unsigned int packed = 0x44444444u ^ (__float_as_uint(A) & 0x11111111u);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;
    // UE4M3 scale ~ 1.0 (0x3c packed four-per-word); value is irrelevant for
    // a throughput probe.
    unsigned int scaleA = 0x3c3c3c3cu;
    unsigned int scaleB = 0x3c3c3c3cu;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
                         "{%36,%37}", ", %38, {0, 0}, %39, {0, 0}")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),
              "r"(scaleA), "r"(scaleB));

    MMA_FOLD_AND_STORE(out);
}
