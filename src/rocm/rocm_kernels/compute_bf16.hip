#include <hip/hip_runtime.h>
// From ROCm 6.4 on it is `__hip_bfloat16` in hip_bf16.h, and before that
// `hip_bfloat16` in hip_bfloat16.h.
#if __has_include(<hip/hip_bf16.h>)
#include <hip/hip_bf16.h>
using xpupeak_bf16 = __hip_bfloat16;
#else
#include <hip/hip_bfloat16.h>
using xpupeak_bf16 = hip_bfloat16;
#endif

#define KERNEL    compute_bf16
#define NARROW(v) (float)xpupeak_bf16(v)
#include "../../cuda_rocm/kernels/compute_mixed.h"
