// __dp4a, NVIDIA's shader-core int8 instruction (sm_61 and later).  It issues
// at the rate of an int32 MAD, on consumer parts half the core count.  An RTX
// 5060 reads 41918 GOPS, 99% of 30 SMs x 64 x 8 at the 2.749 GHz its fp32 row
// implies, and its four variants lie within 0.6%, as an issue-bound row does.
// The tensor cores' int8 is faster: 165 TOPS there (wmma_int8_k32.cu).

#define DOT4_I8(x, y, a) __dp4a((x), (y), (a))
#include "../../cuda_rocm/kernels/compute_int8_dp.h"
