// INT8 tensor-core with 2:4 structured sparsity via inline mma.sp PTX.  Tile
// m16n8k64, s8 x s8 + s32.  Requires sm_80+ (Ampere/Ada/Hopper/Blackwell).
//
// What this and the other sparse kernels share:
//
//  - K is DOUBLED relative to the dense row: k64 beside wmma_int8_k32.cu's
//    k32.  Matrix A is stored 2:4-compressed, so it carries the bytes of the
//    dense A, plus a metadata operand selecting which 2 of every 4 K-elements
//    are non-zero; B is dense over the full K.  Not the sparse m16n8k32 that
//    PTX also offers: its dense counterpart is k16, and beside the k32 row it
//    reads no gain at all.
//
//  - The ops are the nominal M*N*K*2, with no sparsity multiplier on top: the
//    doubled K already encodes the 2x.
//
//  - The instruction is `mma.sp::ordered_metadata` (PTX ISA 8.5+).  Plain
//    `mma.sp` still assembles on sm_90+ but maps to a much slower path there:
//    35 TOPS on an RTX 5060 against ~165, both at k32.  On sm_80..sm_89 the
//    two read alike, so one kernel covers every arch.
//
//  - Metadata 0xeeeeeeee = 0b11_10 repeated selects elements 2 and 3 of each
//    4-element K group.  Any valid pattern works for a throughput probe,
//    because the inputs are constants.  At k64 the whole .b32 is consumed, so
//    the sparsity_selector immediate must be 0x0.
//
// Consumer Blackwell runs 2:4 at full rate: an RTX 5060 reads 327.30 TOPS
// here, 1.99x its dense k32.
//
// Per-thread fragment layout (32 threads/warp, A=row-major sparse, B=col-major
// dense):
//   A: m16 x k64 @ 2:4 (half non-zero) = 1024 bytes/2 / 32 = 16 B/thread = 4 x .b32
//   B: k64 x  n8                       =  512 bytes    / 32 = 16 B/thread = 4 x .b32
//   metadata: m16 x k64 2:4 selectors  =  128 bytes    / 32 =  4 B/thread = 1 x .b32
//   C/D: m16 x n8 = 128 int32 / 32 threads = 4 int32/thread per accumulator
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
