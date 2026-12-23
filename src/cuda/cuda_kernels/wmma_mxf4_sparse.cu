// MXFP4 (E2M1 + UE8M0 scale) tensor-core throughput WITH 2:4 structured
// sparsity, via inline `mma.sp::ordered_metadata` PTX.  Sparse counterpart of
// `wmma_mxf4_e2m1.cu`.  Requires Blackwell sm_120a+.
//
// Shape: the sparse FP4 path is m16n8k128 -- K is DOUBLED relative to the dense
// m16n8k64 MXFP4 instruction (PTX ISA: "sparse mma.m16n8k128 with .e2m1 type").
// Matrix A is stored 2:4-compressed (half the elements) plus a metadata operand
// selecting which 2 of every 4 K-elements are non-zero; B is dense over the full
// k128.  `.kind::mxf4` keeps the MXFP4 block-scale encoding (UE8M0 scale,
// 32-element blocks).
//
// === Ops accounting ===
// Count the nominal instruction shape M*N*K*2 = 16*8*128*2 = 32768 ops per
// mma.sp.  The doubled K (k128 vs the dense k64) already encodes the 2x; one
// m16n8k128 sparse mma issues at the dense m16n8k64 rate on hardware that
// accelerates 2:4 -> reports ~2x the dense MXFP4 TOPS, matching NVIDIA's "with
// sparsity" AI-TOPS definition.
//
// Consumer Blackwell (RTX 5060, sm_120) DOES accelerate FP4 2:4 sparsity -- the
// sibling NVFP4 sparse kernel measures ~632 TFLOPS (~1.93x dense, above the
// advertised 615).  INT8 (wmma_int8_sparse.cu) and FP8 (wmma_fp8_sparse.cu)
// get their full 2x on this part too.  Every sparse kernel here reaches 2x by
// using the doubled-K shape against its dense counterpart -- see the shape note
// in wmma_int8_sparse.cu for what a same-K pairing measures instead.
//
// === Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major) ===
//   A: m16 x k128 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k128 x  n8 packed FP4            = 1024 bytes   / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k128 2:4 selectors  =  128 bytes   / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 = 4 fp32/thread per accumulator
//
// scale_vec::2X tracks the COMPRESSED K=64 (mxf4 block32 -> 64/32 = 2), not the
// logical k128.  ptxas rejects `.scale_vec::4X` with `.kind::mxf4` (4X is the
// NVFP4/block16 size); 2X is the mxf4/block32 size.  Operand order matches the
// NVFP4 sparse kernel: D, A{4}, B{4}, C, meta, 0x0, scaleA, {0,0}, scaleB, {0,0}.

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
