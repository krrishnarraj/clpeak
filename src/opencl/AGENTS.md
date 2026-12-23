# src/opencl — OpenCL backend

`clPeak`, built as `peak_opencl`.  Its kernels are OpenCL C, embedded as
strings and built by each device's driver at run time.

## Key Files

| File | Purpose |
|------|---------|
| `cl_peak.h` | Every declaration: `clPeak`, `clWidthNote()`, `clChainNote()`, `clGetTestKernels()` |
| `cl_peak.cpp` | `runAll()`, `enumerate()`, `openclDescribe()`, and the timing (`run_kernel()`) |
| `cl_kernels.cpp` | Which `.cl` files make each test's program.  `runAll()` builds one program per selected test, side by side |
| `cl_common.{h,cpp}` | `device_info_t`: each capability a test asks |
| `cl_utils.{h,cpp}` | Small helpers |
| `compute_test.cpp` | `runComputeTest()`, the one runner behind every compute peak |
| `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`, `kernel_latency.cpp` | One test each |
| `kernels/` | The `.cl` sources.  `mad_chain.cl`, the compute families' second shapes, comes first in every program |
| `CMakeLists.txt` | The library, and the OpenCL search, which the Android build answers itself |
| `cmake/` | `configure.cmake`, the option; `BuildSdk.cmake`, the ICD loader built where none is installed |

## Identity and description

By `openclDescribe()`, whose identity is `openclIdentify()`'s.

- **Identity**: UUID and LUID by `cl_khr_device_uuid`, the PCI address by
  whichever extension the driver has, and on macOS the registry ID, which is 0
  on Apple silicon.  A CPU device is the host CPU.
- **Platform**: only this backend has one.  It tells two runtimes on one
  processor apart, and is never copied into `software`.
- **Facts**: vendor, compute units in the vendor's word, NVIDIA's `sm_` arch,
  a clock unless it is a placeholder, integrated or its memory.
- **Software**: the device's OpenCL version and its driver.
- **Properties**: the largest allocation, which bounds the bandwidth buffers.

## Rules

- **Devices are numbered across platforms**, in one sequence.
- **A compute test's text and dims are arguments of `runComputeTest()`**,
  given in `runAll()`.  The runner writes each width's own.
- **`int8-dot-product-compute` sweeps chains, not widths** (`clChainNote()`),
  while `integer-compute`'s `x8` is a vector of eight int32.
- **A width's kernels are found by name**: `compute_<family>_v<W>`,
  `compute_<family>_alt_v<W>`, and `compute_<family>_alt_sg16_v<W>`, the second
  shape pinned to a sub-group of 16 where the device offers it.  The runner
  times each that exists and reports the fastest.  All must do the same number
  of chain instructions.  The shapes: `mad_chain.cl` and
  `include/common/kernel-rules.md`.
- **A pinned buffer the driver will not map is measured as pageable**, and the
  reading's `memory` dim says so.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A `.cl` file → `cl_kernels.cpp`.
- The SDK search → check it on macOS (a framework) and Linux (an ICD loader).
