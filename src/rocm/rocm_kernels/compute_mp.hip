#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define KERNEL    compute_mp
#define NARROW(v) __half2float(__float2half(v))
#include "../../cuda_rocm/kernels/compute_mixed.h"
