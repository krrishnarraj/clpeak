// FP8 (E5M2) tensor-core throughput via inline mma.sync PTX.  The shape,
// fragment layout and op count of wmma_fp8_e4m3.cu; only the instruction's
// data type differs.  See there for the consumer-Blackwell FP8 ceiling note.

#include "mma_chains.cuh"

extern "C" __global__ void wmma_fp8_e5m2(float *out, float A)
{
    unsigned int packed = 0x3c3c3c3cu ^ (__float_as_uint(A) & 0x0f0f0f0fu);
    unsigned int a0 = packed, a1 = packed, a2 = packed, a3 = packed;
    unsigned int b0 = packed, b1 = packed;

    MMA_8_ACCUMULATORS(float);

    #pragma unroll 1
    for (int i = 0; i < 256; i++)
        asm(MMA_8_CHAINS("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32",
                         "{%36,%37}", "")
            : MMA_8_OUTPUTS("+f")
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3), "r"(b0),"r"(b1));

    MMA_FOLD_AND_STORE(out);
}
