#include <cuda_bf16.h>

#define KERNEL    compute_bf16
#define NARROW(v) __bfloat162float(__float2bfloat16(v))
#include "../../cuda_rocm/kernels/compute_mixed.h"
