// FP8 (E4M3) tensor-core throughput WITH 2:4 structured sparsity, via inline
// `mma.sp::ordered_metadata` PTX at m16n8k64.  Sparse counterpart of
// wmma_fp8_e4m3.cu.  Requires sm_89+ (Ada/Hopper/Blackwell) and CUDA 12.5+ to
// assemble.
//
// The doubled K, the op count, the qualifier and the metadata are those of
// wmma_int8_sparse.cu, which has why.
//
// On GeForce the fp32 accumulator still caps this row: sparsity doubles
// whatever rate the accumulator allows, and that is half.
// wmma_fp8_sparse_f16.cu lifts the cap, and has the rates of all four.  It is
// a kernel of its own because ptxas refuses it for sm_89.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k64 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k64 x  n8                       =  512 bytes    / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k64 2:4 selectors  =  128 bytes    / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*64*2) = 33,554,432;
// per thread = 1,048,576 (= 16 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_fp8_sparse(float *out, float A)
{
    unsigned int packed = 0x3c3c3c3cu ^ (__float_as_uint(A) & 0x0f0f0f0fu);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed, b2 = packed, b3 = packed;
    unsigned int meta = 0xeeeeeeeeu;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32",
                         "{%36,%37,%38,%39}", ", %40, 0x0")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),"r"(b2),"r"(b3),
              "r"(meta));

    MMA_FOLD_AND_STORE(out);
}
