// FP16 tensor-core throughput with fp16 (NOT fp32) accumulator, via inline
// mma.sync PTX at m16n8k16.  Ampere+.
//
// Why a separate kernel: on GeForce (consumer Ada/Blackwell) fp16xfp16 with
// an fp32 accumulator runs at HALF rate -- that is what the "+fp32" wmma_fp16
// test measures (~42 TFLOPS on RTX 5060).  The full-rate path uses an fp16
// accumulator (f16.f16.f16.f16), which is what cuBLASLt's ~78 fp16 number
// uses.  This kernel measures that full-rate fp16-accumulate peak (~84).
//
// Accumulator differs from the +fp32 kernels: C/D is m16n8 in fp16 = 128
// halfs / 32 threads = 4 halfs = 2 x .b32 (f16x2 packed) per chain, so each
// chain has 2 accumulator registers, not 4.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k16 = 512 bytes / 32 threads = 4 x .b32 (2 halfs each)
//   B: k16 x  n8 = 256 bytes / 32 threads = 2 x .b32
//   C/D: m16 x n8 = 128 halfs / 32 threads = 2 x .b32 (f16x2) per accumulator
//
// EIGHT independent chains in a single non-volatile asm block.
//
// Per warp ops = 256 outer * 8 chains * (16*8*16*2) = 8,388,608;
// per thread = 262,144 (= 4 * COOPMAT_WORK_PER_WI).

#include "mma_chains_f16.cuh"

extern "C" __global__ void wmma_fp16_f16(float *out, float A)
{
    unsigned short h = __half_as_ushort(__float2half(A));
    unsigned int packed = (unsigned int)h | ((unsigned int)h << 16);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS_F16;

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS_F16("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
                             "{%20,%21}", "")
            : MMA_8_OUTPUTS_F16
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE_F16(out);
}
