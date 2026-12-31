// FP8 (E4M3) tensor-core throughput with an fp16 (NOT fp32) accumulator, via
// inline mma.sync PTX at m16n8k32.  Available on sm_89+ (Ada) and sm_90+
// (Hopper/Blackwell); PTX form `.f16.e4m3.e4m3.f16` -- D and C are fp16 while
// A and B stay e4m3.
//
// Why a separate kernel: GeForce parts hold an fp32 accumulator at half rate,
// for fp8 as for fp16 (wmma_fp16_f16.cu).  An RTX 5060 reads 166.81 TFLOPS
// here and 85.13 in wmma_fp8_e4m3.cu, at the same shape and op count.  The cap
// does NOT extend to the block-scaled FP4 path, which reaches its full rate
// with an fp32 accumulator (wmma_nvf4_e2m1.cu).
//
// Only E4M3 is measured: E5M2 shares the data path, so a second row would add
// no information.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k32 = 512 bytes / 32 threads = 16 bytes/thread = 4 x .b32
//   B: k32 x  n8 = 256 bytes / 32 threads =  8 bytes/thread = 2 x .b32
//   C/D: m16 x n8 = 128 halfs / 32 threads = 4 halfs = 2 x .b32 (f16x2 packed)
//        per accumulator -- half the accumulator registers of the fp32 form.
//
// Per warp ops = 256 outer * 8 chains * (16*8*32*2) = 16,777,216;
// per thread = 524,288 (= 8 * COOPMAT_WORK_PER_WI).

#include "mma_chains_f16.cuh"

extern "C" __global__ void wmma_fp8_f16(float *out, float A)
{
    unsigned int packed = 0x3c3c3c3cu ^ (__float_as_uint(A) & 0x0f0f0f0fu);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS_F16;

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS_F16("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16",
                             "{%20,%21}", "")
            : MMA_8_OUTPUTS_F16
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE_F16(out);
}
