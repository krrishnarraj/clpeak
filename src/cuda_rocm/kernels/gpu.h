#pragma once
// What the kernels in this directory need and CUDA and HIP spell differently.
// HIP's kernel language is CUDA's, so the rest of a kernel is one text for both.

#ifdef __HIP__
#include <hip/hip_runtime.h>
using texture_object_t = hipTextureObject_t;
#else
using texture_object_t = cudaTextureObject_t;
#endif

// How the loop around a compute kernel's chain is compiled: nvcc unrolls it
// whole, and hipcc keeps it a loop.
#ifdef __HIP__
#define COMPUTE_LOOP _Pragma("unroll 1")
#else
#define COMPUTE_LOOP _Pragma("unroll")
#endif
