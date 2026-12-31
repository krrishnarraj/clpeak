# src/cuda — CUDA backend

`CudaPeak`, built as `peak_cuda`.  Its kernels are compiled ahead of time by
nvcc to fatbins and embedded, so the shipped binary needs only the NVIDIA
driver: no NVRTC and no toolkit.  What it shares with ROCm is in
`src/cuda_rocm/`: the bandwidth and latency tests, the timing, and the kernels
that are one body on both.  Read that directory's `AGENTS.md` too.

## Key Files

| File | Purpose |
|------|---------|
| `cuda_peak.h` | Every declaration: `CudaPeak`, `CudaDevice`, `CudaKernel`, the compute descriptors, `cudaWidthNote()`, `cudaErrStr()`, the `cuda_kernels` externs |
| `cuda_api.h` | The CUDA calls and words that `src/cuda_rocm/` is written against |
| `cuda_peak.cpp` | Driver init, `runAll()`, `enumerate()`, `cudaDescribe()` |
| `cuda_device.cpp` | `CudaDevice`: the context, and `getKernel()`, whose status and reason a runner skips with when a kernel did not load |
| `compute_kernel.cpp` | `runComputeKernel()`, the one runner behind every compute peak |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests |
| `wmma.cpp` | `matrix-compute`: a table of rows (`WmmaRow`), one per kernel, and one loop |
| `cuda_blas.cpp` | `gemm`, by cuBLASLt |
| `cuda_kernels/` | The `.cu` sources.  A tensor-core kernel over an m16n8 tile takes its eight chains and their fold from `mma_chains.cuh` (an fp32 or int32 accumulator) or `mma_chains_f16.cuh` (fp16) |
| `CMakeLists.txt` | Which kernel is built for which `sm_` archs, and why |
| `cmake/` | `configure.cmake`, the option and the toolkit search; `EmbedCudaKernels.cmake`, `.cu` to fatbin to bytes; `nvccw.bat.in`, nvcc under the ClangCL build on Windows |

## Identity and description

By `cudaDescribe()`, which needs `cuInit` and no context.

- **Identity**: the UUID, which NVIDIA's Vulkan and OpenCL drivers report too;
  the PCI address; on Windows the LUID.
- **Facts**: the PCI device id, the `sm_` arch, SMs, clock, integrated or its
  memory, the power limit.
- **Software**: the CUDA version the driver speaks, and NVIDIA's driver
  version.  That, the device id and the power limit come from NVML
  (`include/common/nvml.h`), and are absent where it does not load.
- **Properties**: none.  The toolkit is `CudaPeak::buildSdk()`, a fact of the
  build.

## Rules

- **A test's text and dims ride its descriptor** (`cuda_compute_desc_t`, and
  `cuda_compute_variant_t` for one reading), which `runComputeKernel()`
  forwards on every path, skips included.  A tensor-core row's are on its
  `WmmaRow`, a GEMM row's beside its call.
- **The int8 dot product's `x2`, `x4` and `x8` are independent chains**, not
  widths, and fp16's `x2` is one packed `half2`.  They carry notes of their
  own, not `cudaWidthNote()`.
- **`matrix-compute` and `gemm` are one test each.**  The integer rows carry
  `ops` as their own unit.
- **A tensor-core row's id is its data type, accumulator and sparsity.**  The
  instruction (`mma.sync m16n8k32`) ends its description, and the tile is a
  dim.  A second tile of one data type sets `namesTile`.
- **fp4 has three names**: `fp4_e2m1` has no block scale; `mxfp4` and `nvfp4`
  are block-scaled.
- **cuBLASLt's rows are checked before they are timed**, by the table of
  `include/common/AGENTS.md` § What a row's data type claims.  A refused
  algorithm hands over to the next fastest.  Operands are copied on
  `dev.stream` and waited for, because that stream does not wait for a plain
  `cuMemcpyHtoD`.
- **cuBLASLt has no E5M2 x E5M2.**  Its `fp8_e5m2` row is E5M2 x E4M3, and its
  dims say so in `weights`.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A `.cu` kernel → the arch group in `CMakeLists.txt` whose compute
  capabilities all have its instruction (ptxas fails the build otherwise), and
  its extern in `cuda_peak.h`.
- A tensor-core row → a `WmmaRow` in `wmma.cpp`.  Its kernel includes
  `mma_chains.cuh` or `mma_chains_f16.cuh` if it runs eight chains over an
  m16n8 tile.
