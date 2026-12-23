# src/metal — Metal backend

`MetalPeak`, built as `peak_metal`: Objective-C++ (`.mm`, with ARC), and
Metal Shading Language kernels embedded as source and compiled at run time.

## Key Files

| File | Purpose |
|------|---------|
| `mtl_peak.h` | The public declarations, pure C++ so any source may include them: `MetalPeak`, `MetalDevice`, the compute descriptors, the `mtl_kernels` externs |
| `mtl_internal.h` | What the `.mm` files share: the Metal types, the pimpls, the helpers, `mtlWidthNote()` |
| `mtl_peak.mm` | `runAll()`, `enumerate()`, `metalDescribe()` |
| `mtl_device.mm` | `MetalDevice`, the device list, and each capability a test asks |
| `mtl_utils.mm` | Library and pipeline caching |
| `compute_kernel.mm` | `runComputeKernel()`, the one runner behind every compute peak, and the GPU timing: `mtlTimeBatch()` for one batch of an `MtlDispatch`, `mtlCalibrate()` for its size, `mtlRunDispatches()` for both |
| `compute_float.mm` | The vector compute tests |
| `simdgroup.mm` | `matrix-compute@simdgroup_matrix` |
| `mtl_blas.mm` | `gemm@MPS`, and `attention@MPSGraph` |
| `global_bandwidth.mm`, `local_bandwidth.mm`, `kernel_latency.mm` | One test each |
| `image_bandwidth.mm` | `image-memory-bandwidth`, and `texture-sample`, the filter units' rate from a cached texture (`mtl_kernels/texture_sample.metal` has why it is built so).  Both walk their formats in `runFormatRows()` |
| `mtl_kernels/` | The `.metal` sources.  `mad_chain.metal` is put before every one of them, since a source compiled at run time cannot include a file |
| `cmake/` | `configure.cmake`, the option and the framework search; `EmbedMetalKernels.cmake`, sources to strings |

## Identity and description

By `metalDescribe()`.

- **Identity**: the `registryID`, which Core ML's GPU device reports too.
  Apple's OpenCL and MoltenVK give nothing that matches, so they join this GPU
  as the only one of its vendor.
- **Facts**: Apple's PCI vendor id, the `Apple<N>` family as the arch, the
  core count, integrated.
- **Software**: the newest `MTLGPUFamilyMetal<N>` as `api_version`.  No
  driver: the OS is the driver.
- **Properties**: the working set, which caps the GEMM sizes.

## Rules

- **A test's text, dims, shape and axis ride its descriptor**
  (`mtl_compute_desc_t`, `mtl_compute_variant_t`), which `runComputeKernel()`
  forwards on every path, skips included.  The bandwidth tests keep theirs in
  a `V` table.
- **One family is one descriptor with a variant per data type.**  A variant the
  device lacks sets `skipMsg` and costs that row alone (`simdgroup.mm`).
- **Every float family races a second kernel**, `<name>_alt`, from
  `mad_chain.metal`: `include/common/kernel-rules.md`.  A variant without an
  `altKernelName` races nothing.
- **Any test that uses MPSGraph asks `mtl_device_info_t::mpsGraphSupported`
  first.**  On the iOS Simulator MPSGraph ends the process.
- **Metal has no int8 GEMM.**  MPSGraph multiplies floats only, and MPSCNN's
  8-bit weights are unpacked before the multiply.
- **MPS's rows are checked before they are timed**, by the table of
  `include/common/AGENTS.md` § What a row's data type claims.  A probe that
  could not run refuses nothing here, since MPS has no integer row.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A `.metal` kernel → `XPUPEAK_MTL_KERNELS` in `CMakeLists.txt`, and its
  externs in `mtl_peak.h`.
