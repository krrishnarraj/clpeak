// FP8 (E4M3) tensor-core throughput via inline mma.sync PTX.
// Tile: m16n8k32 with fp32 accumulator.  Available on sm_89+ (Ada) and
// sm_90+ (Hopper); built into PTX ISA 8.0 (CUDA 12+).
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k32 = 512 bytes / 32 threads = 16 bytes/thread = 4 x .b32
//   B: k32 x  n8 = 256 bytes / 32 threads =  8 bytes/thread = 2 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 threads = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*32*2) = 16,777,216;
// per thread = 524,288 (= 8 * COOPMAT_WORK_PER_WI).
//
// On GeForce the fp32 accumulator holds this form at half rate, whatever the
// chain count or asm-block packing.  wmma_fp8_f16.cu lifts that and sparsity
// doubles either: the table in wmma_fp8_sparse_f16.cu.  Past those, dense FP8
// would need wider tiles -- `wgmma.mma_async` (Hopper+ warpgroup-scope MMA) or
// `tcgen05.mma` (Blackwell-only, separate tensor memory).  Both are major
// undertakings, and the simpler mma.sync path is what we ship.
//
// A DENSE m16n8k64 shape is INT8 / sub-byte only -- ptxas rejects it for FP8,
// which has k64 only in the SPARSE form (`wmma_fp8_sparse.cu`).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_fp8_e4m3(float *out, float A)
{
    unsigned int packed = 0x3c3c3c3cu ^ (__float_as_uint(A) & 0x0f0f0f0fu);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
                         "{%36,%37}", "")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE(out);
}
