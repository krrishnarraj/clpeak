// fp16 MAD-chain throughput, in two variants:
//   compute_hp   -- __half, in two chains that share one c, since one chain
//                   leaves the scalar fp16 pipe waiting on its latency
//   compute_hp2  -- __half2, one instruction for two fp16 MADs
//
// Chain shape: *The MAD chain* in include/common/kernel-rules.md.
//
// 4096 operations a thread either way (COMPUTE_FP_WORK_PER_WI): 64 trips x 16
// MADs x 2 chains x 2, and 64 x 16 x 2 values x 2.  The including source brings
// the header that declares __half.

#include "gpu.h"

#define MAD_4(x, c)  x = __hfma(x, x, c); x = __hfma(x, x, c); x = __hfma(x, x, c); x = __hfma(x, x, c);
#define MAD_16(x, c) MAD_4(x, c) MAD_4(x, c) MAD_4(x, c) MAD_4(x, c)

extern "C" __global__ void compute_hp(float *out, float A)
{
    __half x0 = __float2half(A);
    __half x1 = __float2half(A + 1.0f);
    __half c  = __float2half((float)threadIdx.x);

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        MAD_16(x0, c)
        MAD_16(x1, c)
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] =
        __half2float(__hadd(x0, x1));
}

#define MAD2_4(x, c)  x = __hfma2(x, x, c); x = __hfma2(x, x, c); x = __hfma2(x, x, c); x = __hfma2(x, x, c);
#define MAD2_16(x, c) MAD2_4(x, c) MAD2_4(x, c) MAD2_4(x, c) MAD2_4(x, c)

extern "C" __global__ void compute_hp2(float *out, float A)
{
    __half2 x = __float2half2_rn(A);
    __half2 c = __float2half2_rn((float)threadIdx.x);

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        MAD2_16(x, c)
    }

    __half2 r = x;
    out[blockIdx.x * blockDim.x + threadIdx.x] =
        __half2float(__low2half(r)) + __half2float(__high2half(r));
}
