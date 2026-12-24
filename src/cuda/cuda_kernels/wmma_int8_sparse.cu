// INT8 tensor-core with 2:4 structured sparsity via inline mma.sp PTX.
// Tile m16n8k64, s8 x s8 + s32.  Requires sm_80+ (Ampere/Ada/Hopper/Blackwell).
//
// Shape: K is DOUBLED relative to the dense m16n8k32 INT8 instruction
// (wmma_int8_k32.cu).  Matrix A is stored 2:4-compressed -- so a k64 sparse A
// carries the same bytes as a k32 dense A -- plus a metadata operand selecting
// which 2 of every 4 K-elements are non-zero; B is dense over the full k64.
// This is the shape that converts 2:4 into throughput, and it mirrors what the
// FP8 (m16n8k64 vs dense k32) and FP4 (m16n8k128 vs dense k64) sparse kernels
// do.
//
// Why NOT the m16n8k32 sparse shape, which PTX also offers: its dense
// counterpart is m16n8k16, not the m16n8k32 row we report next to it.  A sparse
// k32 measures 164.85 TOPS on RTX 5060 against 164.84 for dense wmma_int8_k32 --
// a flat "no sparsity gain" that is an artefact of pairing a sparse k32 with a
// dense k32.  (Against its true counterpart, the k16-shaped wmma_int8 at 84.39,
// that same 164.85 is already ~1.95x.)
//
// MEASURED, RTX 5060 (sm_120, GeForce/consumer Blackwell): 327.30 TOPS, i.e.
// 1.99x the dense m16n8k32 (164.81) and 3.88x the k16 wmma_int8 (84.37).  So
// consumer Blackwell does NOT gate the INT sparse data-path -- INT8 2:4 gets
// the same full 2x that FP8 (wmma_fp8_sparse.cu) and FP4
// (wmma_nvf4_sparse.cu) do.
//
// Uses the `mma.sp::ordered_metadata` qualifier (PTX ISA 8.5+).  Plain
// `mma.sp` still assembles on sm_90+ but maps to a much slower path on
// Hopper/Blackwell -- measured 35 TOPS on RTX 5060 (sm_120) with plain
// mma.sp vs ~165 TOPS with ordered_metadata, both at the k32 shape.  On
// sm_80..sm_89 either qualifier gives the same throughput; pinning to
// ordered_metadata keeps one kernel for the whole sm_80+ range.
//
// Per-thread fragment layout (32 threads/warp, A=row-major sparse,
// B=col-major dense):
//   A: m16 x k64 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k64 x  n8                       =  512 bytes    / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k64 2:4 selectors  =  128 bytes    / 32 =  4 B/thread = 1 x .b32
//             -- the whole .b32 is consumed at this shape, so the
//             sparsity_selector immediate must be 0x0.
//   C/D: m16 x n8 = 128 int32 / 32 threads = 4 int32/thread per accumulator
//
// Metadata pattern: 0xeeeeeeee = 0b11_10 repeated, i.e. each pair of 2-bit
// fields selects element indices 2 and 3 within each 4-element K group.
// Any valid pattern works for a throughput probe; the math result is
// arbitrary because the inputs are constants.
//
// === Ops accounting ===
// Count the nominal instruction shape M*N*K*2 = 16*8*64*2 = 16384 ops per
// mma.sp.  No sparsity multiplier on top -- the doubled K already encodes the
// 2x.  One m16n8k64 sparse mma issues at the same rate as a dense m16n8k32 mma
// on hardware that accelerates 2:4, so this reports ~2x the dense INT8 TOPS,
// landing near the vendor "with sparsity" peak.
//
// Per warp ops = 256 outer * 8 chains * (16*8*64*2) = 33,554,432;
// per thread = 1,048,576 (= 16 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_int8_sparse(int *out, int A)
{
    unsigned int packed = (A & 0xff)
                        | (((A + 1) & 0xff) << 8)
                        | (((A + 2) & 0xff) << 16)
                        | (((A + 3) & 0xff) << 24);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed, b2 = packed, b3 = packed;
    unsigned int meta = 0xeeeeeeeeu;

    MMA_8_ACCUMULATORS(int);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32",
                         "{%36,%37,%38,%39}", ", %40, 0x0")
            : MMA_8_OUTPUTS("+r")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1),"r"(b2),"r"(b3),
              "r"(meta));

    MMA_FOLD_AND_STORE(out);
}
