// Int8 dot-product throughput.  The including source defines DOT4_I8(x, y, a),
// its GPU's instruction: the dot product of two vectors of four int8, added to
// an int32, which is 8 operations.
//
// A step is two dots into a pair of accumulators that feed each other, with
// nothing between them.  Another shape silently reports a wrong number: *Dot
// products and matrix units* in include/common/kernel-rules.md says why.
//
// The variants run 1, 2, 4 and 8 independent pairs, for as many dots as the
// hardware can have in flight.  Each is 512 steps a thread, 8192 operations
// (COMPUTE_INT8_DP_WORK_PER_WI): 64 trips of 8, 4 x 2 pairs, 2 x 4 and 1 x 8.
// Every accumulator starts 4 from the next one: two that start on one value stay
// equal, and the compiler may keep only one of them.

#include "gpu.h"

#define STEP2(x, p, q)    p = DOT4_I8(x, q, p); q = DOT4_I8(x, p, q);
#define STEP2_2(x, p, q)  STEP2(x, p, q) STEP2(x, p, q)
#define STEP2_4(x, p, q)  STEP2_2(x, p, q) STEP2_2(x, p, q)
#define STEP2_8(x, p, q)  STEP2_4(x, p, q) STEP2_4(x, p, q)

extern "C" __global__ void compute_int8_dp(int *out, int A)
{
    int x = (A & 0xff)
          | (((A + 1) & 0xff) << 8)
          | (((A + 2) & 0xff) << 16)
          | (((A + 3) & 0xff) << 24);
    int tid = (int)threadIdx.x;
    int a0 = tid, b0 = tid + 4;

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        STEP2_8(x, a0, b0)
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] = a0 + b0;
}

extern "C" __global__ void compute_int8_dp2(int *out, int A)
{
    int x  = (A & 0xff) | (((A+1)&0xff)<<8) | (((A+2)&0xff)<<16) | (((A+3)&0xff)<<24);
    int tid = (int)threadIdx.x;
    int a0 = tid,     b0 = tid + 4;
    int a1 = tid + 8, b1 = tid + 12;

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        STEP2(x, a0, b0) STEP2(x, a1, b1)
        STEP2(x, a0, b0) STEP2(x, a1, b1)
        STEP2(x, a0, b0) STEP2(x, a1, b1)
        STEP2(x, a0, b0) STEP2(x, a1, b1)
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] = (a0 + b0) + (a1 + b1);
}

extern "C" __global__ void compute_int8_dp4(int *out, int A)
{
    int x  = (A & 0xff) | (((A+1)&0xff)<<8) | (((A+2)&0xff)<<16) | (((A+3)&0xff)<<24);
    int tid = (int)threadIdx.x;
    int a0 = tid + 0,  b0 = tid + 4;
    int a1 = tid + 8,  b1 = tid + 12;
    int a2 = tid + 16, b2 = tid + 20;
    int a3 = tid + 24, b3 = tid + 28;

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        STEP2(x, a0, b0) STEP2(x, a1, b1) STEP2(x, a2, b2) STEP2(x, a3, b3)
        STEP2(x, a0, b0) STEP2(x, a1, b1) STEP2(x, a2, b2) STEP2(x, a3, b3)
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] =
        ((a0 + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3));
}

extern "C" __global__ void compute_int8_dp8(int *out, int A)
{
    int x  = (A & 0xff) | (((A+1)&0xff)<<8) | (((A+2)&0xff)<<16) | (((A+3)&0xff)<<24);
    int tid = (int)threadIdx.x;
    int a0 = tid + 0,  b0 = tid + 4;
    int a1 = tid + 8,  b1 = tid + 12;
    int a2 = tid + 16, b2 = tid + 20;
    int a3 = tid + 24, b3 = tid + 28;
    int a4 = tid + 32, b4 = tid + 36;
    int a5 = tid + 40, b5 = tid + 44;
    int a6 = tid + 48, b6 = tid + 52;
    int a7 = tid + 56, b7 = tid + 60;

    COMPUTE_LOOP
    for (int i = 0; i < 64; i++)
    {
        STEP2(x, a0, b0) STEP2(x, a1, b1) STEP2(x, a2, b2) STEP2(x, a3, b3)
        STEP2(x, a4, b4) STEP2(x, a5, b5) STEP2(x, a6, b6) STEP2(x, a7, b7)
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] =
        (((a0 + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3)))
      + (((a4 + b4) + (a5 + b5)) + ((a6 + b6) + (a7 + b7)));
}
