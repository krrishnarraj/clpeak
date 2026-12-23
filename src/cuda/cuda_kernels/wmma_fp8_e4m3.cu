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
// Consumer-Blackwell ceiling note: this kernel measures 85.13 TFLOPS on
// RTX 5060 regardless of chain count or asm-block packing, so that is the
// ceiling for the FP32-ACCUMULATE `mma.sync` FP8 form on sm_120.  It is
// NOT the ceiling for FP8 as such: the fp16-accumulate form of this very
// instruction measures 166.81 on the same part (`wmma_fp8_f16.cu`) and the
// 2:4 sparse form 169.74 (`wmma_fp8_sparse.cu`) -- the same
// half-rate-on-fp32-accumulate split that `wmma_fp16_f16.cu` documents for
// fp16.  Stacking sparsity on the fp16 accumulator reaches 326.15
// (`wmma_fp8_sparse_f16.cu`).  ~167 is therefore the ceiling for DENSE fp8
// mma.sync specifically; going past that without sparsity would need wider
// tiles -- `wgmma.mma_async` (Hopper+ warpgroup-scope MMA) or `tcgen05.mma`
// (Blackwell-only, separate tensor memory).  Both are major undertakings and
// the simpler mma.sync path is what we ship.
//
// A DENSE m16n8k64 shape is INT8 / sub-byte only -- ptxas rejects it for
// FP8; the k64 FP8 shape exists only in the SPARSE form
// (`wmma_fp8_sparse.cu`), where K doubles because A is 2:4-compressed.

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
