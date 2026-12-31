// FP4 (E2M1) tensor-core throughput via inline mma.sync PTX.
// Tile: m16n8k32 with fp32 accumulator.  This is the generic
// `.kind::f8f6f4` path introduced for Blackwell (sm_120a).
//
// PTX represents `.e2m1` elements in an 8-bit container for this path:
// the 4-bit value lives in the central bits of each byte.  This makes the
// test useful as a compiler / instruction availability probe, but the
// block-scaled MXFP4 path is the better match for NVIDIA's advertised
// FP4 AI TOPS because it packs E2M1 without that padding.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k32 = 512 bytes / 32 threads = 16 bytes/thread = 4 x .b32
//   B: k32 x  n8 = 256 bytes / 32 threads =  8 bytes/thread = 2 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 threads = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*32*2) = 16,777,216;
// per thread = 524,288 (= 8 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_fp4_e2m1(float *out, float A)
{
    unsigned int packed = 0x10101010u ^ (__float_as_uint(A) & 0x04040404u);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m1.e2m1.f32",
                         "{%36,%37}", "")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE(out);
}
