// NVFP4 (E2M1 + UE4M3 scale) tensor-core throughput WITH 2:4 structured
// sparsity, via inline `mma.sp::ordered_metadata` PTX at m16n8k128.  Sparse
// counterpart of `wmma_nvf4_e2m1.cu`.  Requires Blackwell sm_120a+.
//
// The doubled K (128 for the dense 64), the op count (16*8*128*2 = 32768 per
// mma.sp), the qualifier and the metadata are those of wmma_int8_sparse.cu,
// which has why.
//
// An RTX 5060 reads 632.7 TFLOPS, ~1.93x its dense NVFP4 row.  Its advertised
// 615 "AI TOPS" are this sparse rate.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k128 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k128 x  n8 packed FP4            = 1024 bytes   / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k128 2:4 selectors  =  128 bytes   / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 = 4 fp32/thread per accumulator
//
// Operand order (confirmed compiling + running on sm_120a, CUDA 13.2):
//   D, A{4}, B{4}, C, metadata, sparsity-selector(0x0),
//   scaleA-reg, {byte,thread}, scaleB-reg, {byte,thread}.
// scale_vec::4X tracks the COMPRESSED K=64 (nvf4 block16 -> 64/16 = 4), not
// the logical k128; with 4X the scale selectors must both be {0,0}.

#include "mma_chains.cuh"

extern "C" __global__ void wmma_nvf4_sparse(float *out, float A)
{
    unsigned int packed = 0x44444444u ^ (__float_as_uint(A) & 0x11111111u);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed, b2 = packed, b3 = packed;
    // 2:4 metadata: 0xeeeeeeee = 0b11_10 repeated -> selects elements 2,3 of
    // each 4-element K group.  Any valid pattern works for a throughput probe.
    unsigned int meta = 0xeeeeeeeeu;
    // UE4M3 block scale ~ 1.0 (0x3c packed four-per-word); value is irrelevant
    // for a throughput probe.
    unsigned int scaleA = 0x3c3c3c3cu;
    unsigned int scaleB = 0x3c3c3c3cu;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
                         "{%36,%37,%38,%39}", ", %40, 0x0, %41, {0, 0}, %42, {0, 0}")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),"r"(b2),"r"(b3),
              "r"(meta), "r"(scaleA), "r"(scaleB));

    MMA_FOLD_AND_STORE(out);
}
