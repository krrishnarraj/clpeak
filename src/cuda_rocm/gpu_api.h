#ifndef XPUPEAK_GPU_API_H
#define XPUPEAK_GPU_API_H

// What the sources in this directory are written against: CUDA's driver API or
// HIP, under one set of names.  Each source is compiled twice, into peak_cuda,
// which defines ENABLE_CUDA, and into peak_rocm, which does not.
//
//   GpuPeak, GpuDevice, GpuKernel   the backend's own classes
//   gpu_kernels::                   its embedded kernels
//   gpu::                           its API's calls, and the words that differ
//
// `gpu` is an alias of a namespace per backend.  Both are linked into one
// program, where two inline functions of one name and signature are one, so
// nothing a source here defines may be visible outside it but the backend's own
// members.

#ifdef ENABLE_CUDA
#include "../cuda/cuda_api.h"
#else
#include "../rocm/rocm_api.h"
#endif

#endif // XPUPEAK_GPU_API_H
