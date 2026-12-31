// MXFP4 (E2M1 + UE8M0 scale) tensor-core throughput WITH 2:4 structured
// sparsity, via inline `mma.sp::ordered_metadata` PTX at m16n8k128.  Sparse
// counterpart of `wmma_mxf4_e2m1.cu`.  Requires Blackwell sm_120a+.
//
// The doubled K (128 for the dense 64), the op count (16*8*128*2 = 32768 per
// mma.sp), the qualifier and the metadata are those of wmma_int8_sparse.cu,
// which has why.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k128 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k128 x  n8 packed FP4            = 1024 bytes   / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k128 2:4 selectors  =  128 bytes   / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 = 4 fp32/thread per accumulator
//
// scale_vec::2X tracks the COMPRESSED K=64 (mxf4 block32 -> 64/32 = 2), not
// the logical k128.  ptxas rejects `.scale_vec::4X`, the NVFP4/block16 size,
// with `.kind::mxf4`.  Operand order: wmma_nvf4_sparse.cu.

#include "mma_chains.cuh"

extern "C" __global__ void wmma_mxf4_sparse(float *out, float A)
{
    unsigned int packed = 0x44444444u ^ (__float_as_uint(A) & 0x11111111u);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed, b2 = packed, b3 = packed;
    // 2:4 metadata: 0xeeeeeeee selects elements 2,3 of each 4-element K group.
    unsigned int meta = 0xeeeeeeeeu;
    // UE8M0 block scale; value is irrelevant for a throughput probe.
    unsigned int scaleA = 0x3f3f3f3fu;
    unsigned int scaleB = 0x3f3f3f3fu;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0",
                         "{%36,%37,%38,%39}", ", %40, 0x0, %41, {0, 0}, %42, {0, 0}")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),"r"(b2),"r"(b3),
              "r"(meta), "r"(scaleA), "r"(scaleB));

    MMA_FOLD_AND_STORE(out);
}
