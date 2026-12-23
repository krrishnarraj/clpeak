# src/rocm — ROCm/HIP backend

`RocmPeak`, built as `peak_rocm`.  Its kernels are compiled ahead of time by
hipcc (`--genco`) and embedded, so the shipped binary needs only the HIP
runtime: no HIPRTC and no headers.  What it shares with CUDA is in
`src/cuda_rocm/`: the bandwidth and latency tests, the timing, and the kernels
that are one body on both.  Read that directory's `AGENTS.md` too.

## Key Files

| File | Purpose |
|------|---------|
| `rocm_peak.h` | Every declaration: `RocmPeak`, `RocmDevice`, `RocmKernel`, the compute descriptors, `rocmWidthNote()`, `rocmFp8Format()`, `rocmTile()`, `rocmArchBase()`, `hipErrStr()`, the `rocm_kernels` externs |
| `rocm_api.h` | The HIP calls and words that `src/cuda_rocm/` is written against |
| `rocm_peak.cpp` | HIP init, `runAll()`, `enumerate()`, `rocmDescribe()`, and `runMatrixRow()`, the one runner behind every row of the three `matrix-compute` tests |
| `rocm_device.cpp` | `RocmDevice`, and `getKernel()`, which reads the bundle's header to tell a GPU the build has no code for (Error) from one a kernel's arch group leaves out (Unsupported) |
| `compute_kernel.cpp` | `runComputeKernel()`, the one runner behind every compute peak |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests |
| `wmma.cpp` | `matrix-compute@WMMA`: RDNA3 and RDNA4's matrix instructions, a table of `WmmaEntry` |
| `mfma.cpp` | `matrix-compute@MFMA`: CDNA's, dense and 2:4 sparse, a table of `MfmaEntry` |
| `rocwmma.cpp` | `matrix-compute@rocWMMA`: the same through AMD's library |
| `rocblas.cpp` | `gemm@rocBLAS`: fp32, fp64, fp16, bf16, int8 |
| `hipblaslt_gemm.cpp` | `gemm@hipBLASLt`: fp8 and `mxfp4` |
| `rocm_kernels/` | The `.hip` sources: `wmma_*`, `mfma_*`, `smfmac_*` (sparse) and the rest |
| `CMakeLists.txt` | The gfx family lists, and which kernel is built for which |
| `cmake/` | `configure.cmake`, the option, the install roots and the packages; `EmbedRocmKernels.cmake`, which also probes the archs hipcc can build |

## Identity and description

By `rocmDescribe()`, from `hipDeviceProp_t`.

- **Identity**: the PCI address, which links an AMD GPU to its Vulkan and
  OpenCL views, and HIP's own UUID.
- **Facts**: on Linux the PCI device id, from sysfs since HIP gives none; the
  `gfx` arch, CUs, clock, integrated or its memory.
- **Software**: HIP's major.minor as `api_version`, and
  `hipDriverGetVersion()` as `driver`.
- **Properties**: the wave size.  The SDK is `RocmPeak::buildSdk()`, a fact of
  the build.

## Rules

- **A test's text and dims ride its descriptor** (`rocm_compute_desc_t`,
  `rocm_compute_variant_t`), which `runComputeKernel()` forwards on every path,
  skips included.  A matrix-core row's are on its table entry.
- **The int8 dot product's `x2`, `x4` and `x8` are independent chains**, not
  widths, and fp16's `x2` is one packed instruction.  They carry notes of their
  own, not `rocmWidthNote()`.
- **WMMA and MFMA are one test each, and a GPU opens only its own.**  They are
  different instructions on different hardware, so the family is checked before
  `beginTest()`, which stands above the loop.  The integer rows carry `ops` as
  their own unit.
- **A sparse row counts dense-equivalent work**: its K is the dense one, its
  dims say `sparsity: 2:4`, and its description says so.
- **An fp8 row names the arch's encoding** (`rocmFp8Format()`): FNUZ on
  gfx94x, OCP on gfx950 and RDNA4.  hipBLASLt is asked for FNUZ everywhere.
  Its `fp8_e5m2` row is E5M2 x E4M3, and its dims say so in `weights`.
- **The libraries' rows are checked once they are timed**, by the table of
  `include/common/AGENTS.md` § What a row's data type claims.  rocBLAS has one
  kernel for a call, so a refused row is skipped at once.  Operands are copied
  on `dev.stream` and waited for: that stream does not wait for another copy.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A `.hip` kernel → the `ARCHS` group in `CMakeLists.txt` whose parts all have
  its builtin, its extern in `rocm_peak.h`, and the reason `getKernel()` gives
  on a GPU the group leaves out.
- A new GPU → its family list in `CMakeLists.txt` (`XPUPEAK_ROCM_GCN5` to
  `XPUPEAK_ROCM_RDNA4`), which is the build's coverage.  gfx11 kernels select
  by family macro.  gfx12 ones name each part, since gfx1250's matrix
  instructions differ.
