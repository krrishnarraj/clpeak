// MXFP4 (E2M1 + UE8M0 scale) tensor-core throughput via inline mma.sync PTX.
// Tile: m16n8k64 with fp32 accumulator.  This is the Blackwell FP4 path
// that best corresponds to NVIDIA's 5th-generation Tensor Core AI TOPS.
//
// Unlike `.kind::f8f6f4`, `.kind::mxf4` stores E2M1 values packed as true
// 4-bit elements, with separate UE8M0 block-scale metadata.  The scale
// selectors are constant for a throughput probe; the arithmetic value is
// arbitrary because all inputs are synthetic constants.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k64 packed FP4 = 512 bytes / 32 threads = 16 bytes/thread = 4 x .b32
//   B: k64 x  n8 packed FP4 = 256 bytes / 32 threads =  8 bytes/thread = 2 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 threads = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*64*2) = 33,554,432;
// per thread = 1,048,576 (= 16 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_mxf4_e2m1(float *out, float A)
{
    unsigned int packed = 0x44444444u ^ (__float_as_uint(A) & 0x11111111u);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;
    unsigned int scaleA = 0x3f3f3f3fu;
    unsigned int scaleB = 0x3f3f3f3fu;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.f32.e2m1.e2m1.f32.ue8m0",
                         "{%36,%37}", ", %38, {2, 1}, %39, {2, 3}")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),
              "r"(scaleA), "r"(scaleB));

    MMA_FOLD_AND_STORE(out);
}
