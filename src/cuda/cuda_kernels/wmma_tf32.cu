// TF32 tensor-core throughput via inline mma.sync PTX at the native m16n8k8
// tile with fp32 accumulator.  Ampere+.
//
// The native mma.sync tile and not the nvcuda::wmma fragment (m16n16k8), which
// under-saturates consumer Blackwell: ~10.7 TFLOPS on RTX 5060, against ~21.3
// here and ~20.6 from cuBLASLt.  TF32 always accumulates in fp32, so there is no
// lower-precision "full-rate" accumulator to chase -- this IS the peak path.
//
// TF32 operands are passed as .b32 holding the fp32 bit pattern; the mma
// instruction consumes only the top 19 bits (tf32), so the raw float works.
//
// Per-thread fragment layout (32 threads/warp, A=row-major, B=col-major):
//   A: m16 x k8 = 128 tf32 / 32 threads = 4 x .b32
//   B: k8 x  n8 =  64 tf32 / 32 threads = 2 x .b32
//   C/D: m16 x n8 = 128 fp32 / 32 threads = 4 fp32/thread per accumulator
//
// Per warp ops = 256 outer * 8 chains * (16*8*8*2) = 4,194,304;
// per thread = 131,072 (= 2 * COOPMAT_WORK_PER_WI).

#include "mma_chains.cuh"

extern "C" __global__ void wmma_tf32(float *out, float A)
{
    unsigned int packed = __float_as_uint(A);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
                         "{%36,%37}", "")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE(out);
}
