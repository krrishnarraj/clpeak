// The MAD chain of a mixed-precision row, fp16 or bf16 multiplied and fp32
// accumulated.  The including source names the KERNEL, and NARROW(v), which
// rounds an fp32 value to the narrow type and back.
//
// The chain is fp32 between roundings, since a shader core issues the mixed MAD
// at its fp32 rate, and rounding inside it would put conversions on every step's
// critical path.  x is rounded once a trip; c is rounded where it is made and
// never changes, so it stays a value of the narrow type.  Chain shape: *The MAD
// chain* in include/common/kernel-rules.md.
//
// 16 trips x 128 MADs x 2 = 4096 operations a thread (COMPUTE_FP_WORK_PER_WI).

#include "gpu.h"

#define MAD_4(x, c)   x = fmaf(x, x, c); x = fmaf(x, x, c); x = fmaf(x, x, c); x = fmaf(x, x, c);
#define MAD_16(x, c)  MAD_4(x, c) MAD_4(x, c) MAD_4(x, c) MAD_4(x, c)
#define MAD_64(x, c)  MAD_16(x, c) MAD_16(x, c) MAD_16(x, c) MAD_16(x, c)
#define MAD_128(x, c) MAD_64(x, c) MAD_64(x, c)

extern "C" __global__ void KERNEL(float *out, float A)
{
    float x = NARROW(A);
    float c = NARROW((float)threadIdx.x);

    COMPUTE_LOOP
    for (int i = 0; i < 16; i++)
    {
        MAD_128(x, c)
        x = NARROW(x);
    }

    out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}
