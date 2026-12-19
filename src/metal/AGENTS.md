# src/metal — Metal Backend Implementation

`MetalPeak` class implementation: device init, per-benchmark runners, and
Metal Shading Language kernels (in `mtl_kernels/`).  Built as `peak_metal`
static library.  Source files are Objective-C++ (`.mm`).

## Quick Lookups

- Looking for the main class (`MetalPeak` ctor, `runAll`, inventory)? → `mtl_peak.mm`
- Looking for device init (`MetalDevice` + device enumeration)? → `mtl_device.mm`
- Looking for shared compute-peak driver (`runComputeKernel` + `mtlRunDispatches`)? → `compute_kernel.mm`
- Looking for Metal library/pipeline caching (`mtlGetLibrary`, `mtlGetPipeline`)? → `mtl_utils.mm`
- Looking for the internal header (ObjC types + pimpls + helpers)? → `mtl_internal.h`
- Looking for FP compute benchmarks? → `compute_float.mm`
- Looking for simdgroup matrix benchmarks? → `simdgroup.mm`
- Looking for MPSGraph GEMM / attention (SDPA) benchmarks? → `mtl_blas.mm`
- Looking for bandwidth benchmarks? → `global_bandwidth.mm`, `local_bandwidth.mm`, `image_bandwidth.mm`
- Looking for kernel latency? → `kernel_latency.mm`
- Looking for .metal kernel sources? → `mtl_kernels/*.metal`
- Looking for kernel embedding logic? → `cmake/EmbedMetalKernels.cmake`

## Key Files

| File | Purpose |
|------|---------|
| `mtl_peak.h` | The backend's declarations, pure C++: `MetalPeak`, `MetalDevice`, `mtl_device_info_t`, the compute descriptors, the `mtl_kernels` externs. The public entry header, `include/metal/metal_backend.h`, declares only `metalBackend()` |
| `mtl_peak.mm` | `MetalPeak` class: ctor, `runAll()`, `enumerate()`; `metalDescribe()`, each device's description (*Identity and description*); `metalBackend()`, the registry's entry |
| `mtl_device.mm` | `MetalDevice` class: ctor, `init()`, `cleanup()` + `copyXpuPeakMetalDevices()` helper |
| `mtl_utils.mm` | `mtlGetLibrary()`, `mtlGetPipeline()` — Metal library/pipeline caching |
| `compute_kernel.mm` | `MetalPeak::runComputeKernel()` + `mtlRunDispatches()` — shared compute-peak driver and GPU timing |
| `mtl_internal.h` | Internal header: ObjC imports, pimpl definitions, helper declarations — included by all `.mm` files |
| `compute_float.mm` | `runComputeSP`, `runComputeHP`, `runComputeMP` |
| `simdgroup.mm` | `runSimdgroupMatrix` |
| `mtl_blas.mm` | `runMpsGemm` — MPS/MPSGraph matrix multiply; `RowProbe`, each row's answer check (*MPS's answers*); `runMpsAttention` — MPSGraph scaled-dot-product-attention peak (`--attention`, fp16, fixed llama-class shape, needs macOS 15 / iOS 18). Its FLOPs count the two matmuls only, so it reads below raw GEMM peak by design. **Any MPSGraph-based test must gate on `mtl_device_info_t::mpsGraphSupported`** — on the iOS Simulator MPSGraph aborts the process and the throw cannot be caught (rationale in `mtl_device.mm`). **int8 GEMM is impossible on Metal** — MPSGraph matmul is float-only and MPSCNN's UInt8 weights are storage quantization, dequantized before compute |
| `global_bandwidth.mm` | `runGlobalBandwidth` |
| `local_bandwidth.mm` | `runLocalBandwidth` |
| `image_bandwidth.mm` | `runImageBandwidth`; `runTextureSampleRate` (`--texture-sample`, unit `texels` with `Category::Bandwidth` passed explicitly) — bilinear filtered-fetch rate from a cache-resident texture, rgba8 + rgba16f. A TMU test, not a bandwidth one; the addressing constraints that keep it at TMU rate are in `mtl_kernels/texture_sample.metal`. M1 Pro reference: rgba8 ~115, rgba16f ~92 GTexels/s |
| `kernel_latency.mm` | `runKernelLatency` |
| `mtl_kernels/` | Metal Shading Language kernels (`.metal`) embedded as C++ string literals |
| `cmake/configure.cmake` | `XPUPEAK_ENABLE_METAL`, the framework search the configure-summary line reads, and that line; included by the root (`CMakeLists.txt` finds the frameworks again for the iOS build) |
| `cmake/EmbedMetalKernels.cmake` | `embed_metal_kernels()` — .metal → C++ raw-string arrays |

## Identity and description

`metalDescribe()` (`mtl_peak.mm`) builds each device's `DeviceDescription`
once, from what the device's init read, for `enumerate()` and the run's
`beginDevice()` alike, so the listing and the result cannot disagree
(`include/common/AGENTS.md` § What a backend describes at `beginDevice()`).

- **Identity** (read by `include/common/hardware_link.h`): its
  `registryID`, which Core ML's GPU device reports for the same
  `MTLDevice`.  Apple's OpenCL answers registry ID 0 on Apple silicon and
  MoltenVK's UUID matches nothing, so those two join this GPU by the sole
  rule.
- **Facts**: Apple's PCI vendor id (as MoltenVK reports the same GPU), the
  `Apple<N>` family as its arch, its core count, and unified memory as
  integrated.
- **Software**: `api_version` is the newest `MTLGPUFamilyMetal<N>` the
  device supports ("4", "3"), each guarded for the SDK and the OS that know
  it.  No driver: the OS is Metal's, and `system.os` holds its release.
- **Properties**: the working set (`recommendedMaxWorkingSetSize`), which
  caps the GEMM sizes.

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  Metal specifics:

- `mtl_compute_desc_t::description` (test) and
  `mtl_compute_variant_t::description` (one reading); `runComputeKernel()`
  forwards both on every path, skips included.  `shape` / `axis` ride the same
  descriptor and are forwarded the same way.
- A data-type family is ONE descriptor with a variant per type, gated
  individually by `mtl_compute_variant_t::skipMsg` — `simdgroup.mm` is the
  worked example: fp16 and bf16 are one test, and an M1 (no bf16) skips that
  one reading instead of losing the test.
- `mtlWidthNote()` (`mtl_internal.h`) is the shared wording for the
  `x1`/`x2`/`x4`/… width readings.
- The `V` tables in `global_bandwidth.mm` / `local_bandwidth.mm` /
  `image_bandwidth.mm` carry their notes as a struct field.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  Metal specifics:

- `mtl_compute_desc_t::dims` and `::revision` (the test) and
  `mtl_compute_variant_t::dims` (one reading) ride the descriptor beside the
  descriptions; `runComputeKernel()` forwards them on every path, skips
  included.
- Vector tests carry their data type on the test and `width` per reading.
- `matrix-compute@simdgroup_matrix` carries its 8x8x8 `tile` on the test and each row's
  `dtype`.
- `gemm@MPS` is `impl` mps, its bf16 row mpsgraph, and `acc` is there only where
  the answer shows a 16-bit total (*MPS's answers*); `attention@MPSGraph` is
  `{dtype: fp16, impl: mpsgraph}` on the test.
- `global-memory-bandwidth` is `{op: read}` on the test and `width` per
  reading; `image-memory-bandwidth` and `texture-sample` take
  `pixel_format` from their `V` tables; `kernel-launch-latency` is `op`
  dispatch or roundtrip.
- `skipAll()` records no dims, so it stays only where its readings differ in
  a variant dim alone (a width sweep); readings that differ in an identity
  dim skip one by one.
- `revision` is 2 where a test's method changed, in a release after the test
  first shipped (its history before a 3.0 rename included), in a way that
  moved its numbers; the reason is beside the line that sets it.  1
  otherwise.  The Vulkan and OpenCL backends count the same way.

## MPS's answers

MPS picks the kernel, so a GEMM row's data type is checked against its product
(`include/common/arith_proof.h`). `checkAnswer()` runs the row's own matmul on
a probe's operands, at the row's own size and in its own buffers, and puts the
timed fill back before the row is timed.

| row | question | if the answer says otherwise |
|---|---|---|
| `fp32` | were the operands held at that width | skipped as Unsupported |
| `fp16`, `bf16` | what were the products added up in, and, where that is a wider type, in what groups they were rounded to 16 bits first | `acc` and the text name what it shows |

- A probe that could not run (no memory, a GPU error) refuses nothing: the row
  is published with a text that claims its operands alone, and the run's log
  says why.
- The attention row is not checked: a softmax sits between its two matmuls, so
  no probe applies. Its text claims fp16 operands and nothing more.

## Architecture Note

Category files include `mtl_internal.h` which provides ObjC Metal types and
pimpl access. `mtl_peak.h` stays pure C++ with only forward declarations —
it can be included from non-ObjC TUs.

## Chain shapes

Each float family defines its kernels twice: `compute_*` with the squaring
chain and `compute_*_alt` with the affine one from `mtl_kernels/mad_chain.metal`,
which `EmbedMetalKernels.cmake` prepends to every embedded source (
`newLibraryWithSource` cannot resolve `#include` of a sibling file).
`runComputeKernel` times both and reports the faster; a variant with a null
`altKernelName` races nothing.  Apple GPUs prefer the squaring chain at every
width, so this changes no Apple number -- it is here so every backend behaves
the same.  Why two shapes: the MAD chain block in
`include/common/kernel_constants.h`.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate category file + update `CMakeLists.txt` + this file.
- If you add a new `.metal` kernel → add to `XPUPEAK_MTL_KERNELS` in `CMakeLists.txt`
  and declare its externs in the `mtl_kernels` namespace (`mtl_peak.h`).
- If you change `MetalPeak` interface → update `mtl_peak.h`.
- If you add a new helper → declare in `mtl_internal.h`, define in the appropriate `.mm` file (`mtl_device.mm`, `mtl_utils.mm`, `compute_kernel.mm`, or a new file).
- If you add Objective-C code → remember ARC is enabled (`-fobjc-arc`).
