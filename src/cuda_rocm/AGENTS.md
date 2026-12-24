# src/cuda_rocm — what CUDA and ROCm share

No library of its own.  The `.cpp` files are compiled twice, into `peak_cuda`
and into `peak_rocm`, and the kernel headers are included by the `.cu` and
`.hip` files of both.

## Key Files

| File | Purpose |
|------|---------|
| `gpu_api.h` | Picks CUDA where `ENABLE_CUDA` is defined, else HIP, and names its calls `gpu::` |
| `stream_timing.cpp` | `runKernel()` over `timeOnStream()`, which gives -1 where the driver refused a call, for the caller to write as an Error row |
| `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`, `kernel_latency.cpp` | One test each |
| `kernels/gpu.h` | What the two kernel languages spell differently |
| `kernels/*.h` | One kernel body each.  The `.cu` or `.hip` file defines the macros the header asks for, then includes it |
| `cmake/KernelIncludes.cmake` | The headers a kernel source includes, so that an edit to one rebuilds the kernels of both backends |

## Rules

- **A shared `.cpp` calls `gpu::`, never `cu*` or `hip*`.**  The calls and the
  words that differ are in `src/cuda/cuda_api.h` and `src/rocm/rocm_api.h`, and
  a name added to one is added to the other.
- **The two are separate namespaces, `cuda_api` and `rocm_api`.**  Both
  backends link into one program, where two inline functions of one name and
  signature would become one.
- **Only what is one body on both is here.**  A kernel shaped for its hardware
  (`compute_sp`, `compute_dp`, `compute_int32`) stays in its backend, and so
  does each `compute_kernel.cpp`: CUDA's also runs the tensor-core rows.
- **A change here is checked on both**, by the bytes of the fatbins and code
  objects where the kernels should not change.
