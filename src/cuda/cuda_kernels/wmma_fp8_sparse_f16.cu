// FP8 (E4M3) tensor-core throughput with 2:4 structured sparsity AND an fp16
// (NOT fp32) accumulator, via inline `mma.sp::ordered_metadata` PTX at
// m16n8k64.
//
// On GeForce the two are independent 2x multipliers, and they compose.  In
// TFLOPS on an RTX 5060:
//
//                    +fp32     +fp16
//     dense  k32      85.14    166.78   (wmma_fp8_e4m3 / wmma_fp8_f16)
//     sparse k64     169.71    326.15   (wmma_fp8_sparse / here)
//
// ARCH FLOOR (why this kernel is not in the sm_89 FP8 group): ptxas accepts
// the instruction but refuses the target --
//
//   error: Instruction 'mma with F16 accumulator and F8 floating point type'
//          not supported on .target 'sm_89'
//
// -- although Ada does the dense fp16-accumulate form (wmma_fp8_f16.cu).  The
// floor is set to where the instruction is known to assemble (sm_120a/121a),
// NOT to a documented cutoff: sm_90/sm_100 are untried, and the group should
// be widened if they build.
//
// The doubled K, the op count, the qualifier and the metadata are those of
// wmma_int8_sparse.cu, which has why.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k64 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k64 x  n8                       =  512 bytes    / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k64 2:4 selectors  =  128 bytes    / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 halfs / 32 threads = 4 halfs = 2 x .b32 (f16x2 packed)
//        per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*64*2) = 33,554,432;
// per thread = 1,048,576 (= 16 * COOPMAT_WORK_PER_WI).

#include "mma_chains_f16.cuh"

extern "C" __global__ void wmma_fp8_sparse_f16(float *out, float A)
{
    unsigned int packed = 0x3c3c3c3cu ^ (__float_as_uint(A) & 0x0f0f0f0fu);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed, b2 = packed, b3 = packed;
    unsigned int meta = 0xeeeeeeeeu;

    MMA_8_ACCUMULATORS_F16;

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS_F16("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f16.e4m3.e4m3.f16",
                             "{%20,%21,%22,%23}", ", %24, 0x0")
            : MMA_8_OUTPUTS_F16
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),"r"(b2),"r"(b3),
              "r"(meta));

    MMA_FOLD_AND_STORE_F16(out);
}
