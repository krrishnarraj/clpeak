# src/rocm — ROCm Backend Implementation

`RocmPeak` class implementation: HIP runtime init, per-benchmark runners, and
HIP kernels (in `rocm_kernels/`) compiled **ahead-of-time** by hipcc (`--genco`)
to bundled code objects at build time and loaded via the HIP runtime at run
time. The shipped binary needs only the HIP runtime (amdhip64) — no HIPRTC, no
ROCm headers. Built as `peak_rocm` static library.

## Quick Lookups

- Looking for the main class / orchestrator? → `rocm_peak.cpp`
- Looking for RocmDevice class (device init, code-object module load, caching)? → `rocm_device.cpp`
- Looking for HIP runtime init / device enumeration? → `rocm_peak.cpp` (`initRuntime`)
- Looking for the unified compute kernel runner? → `compute_kernel.cpp` (`runComputeKernel`)
- Looking for kernel timing/calibration? → `rocm_peak.cpp` (`runKernel`)
- Looking for FP compute benchmarks? → `compute_float.cpp`
- Looking for int compute benchmarks? → `compute_int.cpp`
- Looking for raw WMMA matrix-core peak benchmarks (RDNA3/4, native `__builtin_amdgcn_wmma_*`)? → `wmma.cpp` + `rocm_kernels/wmma_*.hip`
- Looking for rocWMMA matrix benchmarks (library path)? → `rocwmma.cpp`
- Looking for raw MFMA matrix-core peak benchmarks (CDNA, incl. scaled-MFMA mxfp4 and 2:4 structured-sparse SMFMAC)? → `mfma.cpp` + `rocm_kernels/mfma_*.hip`, `rocm_kernels/smfmac_*.hip`
- Looking for rocBLAS GEMM benchmarks? → `rocblas.cpp`
- Looking for hipBLASLt FP8 GEMM benchmarks? → `hipblaslt_gemm.cpp`
- Looking for bandwidth benchmarks? → `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`
- Looking for kernel latency? → `kernel_latency.cpp`
- Looking for .hip kernel sources? → `rocm_kernels/*.hip`
- Looking for AOT compile + embedding logic? → `cmake/EmbedRocmKernels.cmake` (+ `cmake/EmbedBin.cmake`)

## Key Files

| File | Purpose |
|------|---------|
| `rocm_peak.h` | The backend's declarations: `RocmPeak`, `RocmDevice`, `RocmKernel`, `rocm_device_info_t`, the compute descriptors, `rocmWidthNote()` / `rocmFp8Format()` / `rocmTile()`, the `rocm_kernels` `Blob` externs. The public entry header, `include/rocm/rocm_backend.h`, declares only `rocmBackend()` |
| `rocm_peak.cpp` | `RocmPeak` class: ctor, `initRuntime()`, `runKernel()`, `runAll()`, `enumerate()`; `rocmDescribe()`, each device's description, and `buildSdk()` (*Identity and description*); `rocmBackend()`, the registry's entry |
| `rocm_device.cpp` | `RocmDevice` class: `init()`, `cleanup()`, `getKernel()` (code-object `hipModuleLoadData` + module caching; reads the bundle header to tell a GPU the build has no code for (Error) from one a kernel's arch group leaves out (Unsupported)) |
| `compute_kernel.cpp` | `RocmPeak::runComputeKernel()` — shared compute-peak driver: buffer allocation, variant dispatch, used by all `runCompute*` wrappers |
| `compute_float.cpp` | `runComputeSP`, `runComputeHP`, `runComputeDP`, `runComputeMP`, `runComputeBF16` |
| `compute_int.cpp` | `runComputeInt32`, `runComputeInt8DP` |
| `wmma.cpp` | `runWmma` — native RDNA3/4 (gfx11/gfx12) WMMA matrix-core peak (fp16/bf16/fp8 e4m3+e5m2/int8) via `__builtin_amdgcn_wmma_*`; wave32, arch-gated, degrades to Unsupported on missing builtin (fp8 is gfx12-only) |
| `rocwmma.cpp` | `runRocwmma` — raw rocWMMA matrix-engine benchmark (library path) |
| `mfma.cpp` | `runMfma` — raw MFMA matrix-core peak (CDNA, fp16/bf16/int8/fp8/mxfp4) via `__builtin_amdgcn_mfma_*`, and its 2:4 structured-sparse rows (fp16/bf16/int8/fp8) via `__builtin_amdgcn_smfmac_*` |
| `rocblas.cpp` | `runRocblas` — rocBLAS GEMM peak; FP category fp32/fp64/fp16/bf16 (flops), INT category int8 (ops); `RowProbe`, each row's answer check (*The libraries' answers*) |
| `hipblaslt_gemm.cpp` | `runHipblasLt` — hipBLASLt GEMM peak: fp8 e4m3/e5m2 fnuz + mxfp4 (block-scaled, gated by `XPUPEAK_HIPBLASLT_HAS_FP4`); its own `RowProbe` |
| `global_bandwidth.cpp` | `runGlobalBandwidth` |
| `local_bandwidth.cpp` | `runLocalBandwidth` |
| `image_bandwidth.cpp` | `runImageBandwidth` via HIP texture object |
| `transfer_bandwidth.cpp` | `runTransferBandwidth` |
| `kernel_latency.cpp` | `runKernelLatency` |
| `rocm_kernels/` | HIP kernel sources (`.hip`), AOT-compiled to code objects and embedded as byte arrays |
| `cmake/configure.cmake` | `XPUPEAK_ENABLE_ROCM`, the install roots (`HIP_PATH`, `ROCM_PATH`, `/opt/rocm`), the hip / rocBLAS / hipBLASLt packages, `hipcc` and the rocWMMA headers, and the configure-summary line; included by the root |
| `cmake/EmbedRocmKernels.cmake` | `embed_rocm_kernels()` — hipcc `--genco` per gfx group + byte embed; probes (and caches) which archs hipcc and rocWMMA can build |
| `cmake/EmbedBin.cmake` | build-time `-P` script: binary → C++ `Blob` byte array |

## Identity and description

`rocmDescribe()` (`rocm_peak.cpp`) builds each device's `DeviceDescription`
once, from its `hipDeviceProp_t`, for `enumerate()` and the run's
`beginDevice()` alike, so the listing and the result cannot disagree
(`include/common/AGENTS.md` § What a backend describes at `beginDevice()`).

- **Identity** (read by `include/common/hardware_link.h`): its PCI address,
  which is what links an AMD GPU to its Vulkan and OpenCL views, and its HIP
  UUID (a scheme of HIP's own; the runtime's `GPU-XX` placeholder for a card
  with no unique id is refused, since every such card would share it).
- **Facts**: vendor (AMD), on Linux the PCI device id (sysfs's, by the PCI
  address: HIP gives none), `gfx` arch, CU count, clock, whether it is an APU
  and, if not, its memory.
- **Software**: `api_version` is the HIP runtime's major.minor
  (`hipRuntimeGetVersion`, "7.2"); `driver` is `hipDriverGetVersion` in full,
  which on AMD is the same HIP version with its patch ("7.2.53211") -- to be
  revisited on a ROCm GPU.
- **Properties**: the wave size.  The SDK the build used is
  `RocmPeak::buildSdk()`: the ROCm release from `rocm-core/rocm_version.h`
  ("ROCm 7.2.3"), else the HIP headers' version ("HIP 6.4", Windows' HIP
  SDK) -- `build.backends[].sdk`.

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  ROCm specifics:

- `rocm_compute_desc_t::description` (test) and
  `rocm_compute_variant_t::description` (one reading); `runComputeKernel()`
  forwards both on every path, skips included.
- The matrix-core runners (`wmma.cpp`, `mfma.cpp`) walk
  `WmmaEntry` / `MfmaEntry` tables, so the description is a
  field on the entry.  Add one whenever you add an entry — it is the
  *reading's* note now, carried on every emit and skip by `unitOpts()`.
- **Each of those two tables is ONE test**, not one per entry: `matrix-compute@WMMA`,
  `matrix-compute@MFMA`.  A row's id is spelled from the entry's dims
  (`labelOf()`: the data type, and a sparse MFMA row's sparsity,
  `fp16 2:4`); the variant
  and description are constants at a single `beginTest` above the loop.
  Opening it inside the loop instead would close and reopen the test per
  reading, which the CLI renders as a column that widens down the page.  The two stay separate from one
  another because they are different instructions on different hardware (RDNA
  vs CDNA), not different formats on one unit, and an arch opens only the
  one its engine is: `isRdnaWmmaFamily()` / `isCdnaFamily()` are checked
  before `beginTest`, so a Radeon shows no MFMA test and an Instinct no WMMA
  one.  `en.isInt` drives the `ops`
  unit override that lets the integer entry share the test.
- `rocmWidthNote()` (`rocm_peak.h`) covers the fp32, fp64 and int32
  widths `x1`/`x2`/`x4` and fp16's `x1`.  fp16's `x2` is one packed
  instruction, not a vector, and carries its own note.
- **The int8 dot product's `x1`/`x2`/`x4`/`x8` are NOT widths** — one, two,
  four and eight *independent chains*.  They carry their own notes.
- `gemm@rocBLAS` and `matrix-compute@rocWMMA` are each one test, with the integer reading carrying its own unit.
- `rocblas.cpp` and `hipblaslt_gemm.cpp` write a row's text in `rowOpts()`,
  on every emit and skip: it names the operands, and what it says of the
  accumulator comes from the row's check alone, so a skipped row names none.

## The libraries' answers

rocBLAS and hipBLASLt pick the kernel, so a GEMM row's data type is checked
against its product (`include/common/arith_proof.h`).  Once a row is timed,
`checkAnswer()` runs its matmul once on the probe's operands, at the row's own
size and in its own buffers, reads the product back, and puts the timed fill
back for the next row.

| row | question | if the answer says otherwise |
|---|---|---|
| `fp32`, `fp64` | were the operands held at that width | skipped as Unsupported |
| `int8` | is it the exact integer sum | the same, and also where the check could not be made |
| `fp16`, `bf16`, fp8, `mxfp4` | what were the products added up in | `acc` and the text name what it shows |

- A check that could not be made (no host memory, an error) leaves a float row
  as it was asked for, and the run's log says why it is unknown.
- Copy to the device on `dev.stream` and wait: it is non-blocking, so it does
  not wait for a copy made outside it.
- hipBLASLt offers several algorithms for a call: each is launched once
  untimed, which loads its kernel, then raced, and the fastest is the row's.
  rocBLAS has one kernel for a call.
- The order in which `mxfp4`'s block scales lie is hipblaslt.h's, untried on a
  card: were it another, the row's total would read unknown.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  ROCm specifics:

- `rocm_compute_desc_t::dims`, `::revision` and `::metricDims`, and
  `rocm_compute_variant_t::dims`, as CUDA's: vector tests carry their data
  type on the test, `width` or (int8-dot) `chains` per reading, and
  `bfloat16-compute` is `{dtype: bf16, acc: fp32}`.
- `WmmaEntry` and `MfmaEntry` carry each row's `dtype`;
  `unitOpts()` adds its `tile` from M x N x K (`rocmTile()`) on every path,
  and on a sparse MFMA row (`MfmaEntry::sparse`) `{sparsity: 2:4}`, with K
  the dense-equivalent depth.  An "fp8" row is E4M3 in the
  arch's encoding (`rocmFp8Format()`): `fp8_e4m3fnuz` on gfx94x, `fp8_e4m3`
  on gfx950 and RDNA4.
- `matrix-compute@rocWMMA` is `impl` rocwmma: a way to the same matrix-compute rows.
- `gemm@rocBLAS` (`impl` rocblas) and `gemm@hipBLASLt` (`impl` hipblaslt)
  keep each row's dims at the top of their runners, and every `acc` published
  is the one the answer shows.  hipBLASLt asks for FNUZ fp8 on
  every arch, so its rows say `fp8_e4m3fnuz`, and `fp8_e5m2` is
  `{dtype: fp8_e5m2fnuz, weights: fp8_e4m3fnuz}`.
- Bandwidth and latency as CUDA's.
- `revision` is 2 where a test's method changed, in a release after the test
  first shipped (its history before a 3.0 rename included), in a way that
  moved its numbers; the reason is beside the line that sets it.  1
  otherwise.  The Vulkan and OpenCL backends count the same way.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate category file + update `CMakeLists.txt` + this file.
- If you add a new `.hip` kernel → add it to the appropriate `embed_rocm_kernels()` gfx group in `CMakeLists.txt`, and declare its `Blob` extern in `rocm_peak.h`.
- If a kernel uses a builtin valid only on certain gfx families → put it in (or create) the matching `ARCHS` group so hipcc never targets an unsupported arch (the genco compile would fail the build), and pass `getKernel()` the reason a GPU the group leaves out reads Unsupported.
- A new GPU → add it to its family list (`XPUPEAK_ROCM_GCN5` … `XPUPEAK_ROCM_RDNA4`) in `CMakeLists.txt`; that list is the build's coverage, which the runtime reads back out of the bundles.  gfx11 kernels select by clang's `__GFX11__` family macro, so a new gfx11 part needs nothing else; gfx12 kernels name their parts (gfx1250 is `__GFX12__` too, with a different matrix ISA).
- If you change `RocmPeak` interface → update `rocm_peak.h`.
