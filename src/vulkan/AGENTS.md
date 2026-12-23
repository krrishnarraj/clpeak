# src/vulkan — Vulkan Backend Implementation

`vkPeak` class implementation: instance/device init, per-benchmark runners,
and GLSL compute shaders (in `shaders/`).  Built as `peak_vulkan` static library.

## Quick Lookups

- Looking for the main class / orchestrator? → `vk_peak.cpp`
- Looking for VulkanDevice class (logical device, buffers, pipelines)? → `vulkan_device.cpp`
- Looking for instance init? → `vk_peak.cpp` (`initInstance`)
- Looking for the unified compute kernel runner? → `compute_kernel.cpp` (`runComputeKernel`)
- Looking for kernel timing/calibration? → `vk_peak.cpp` (`runKernel`)
- Looking for GLSL shader sources? → `shaders/*.comp`
- Looking for shader compilation logic? → `cmake/CompileShaders.cmake`
- Looking for FP compute benchmarks? → `compute_float.cpp`
- Looking for int compute benchmarks? → `compute_int.cpp`
- Looking for cooperative matrix benchmarks? → `coopmat.cpp`
- Looking for bandwidth benchmarks? → `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`
- Looking for kernel latency? → `kernel_latency.cpp`

## Key Files

| File | Purpose |
|------|---------|
| `vk_peak.h` | The backend's declarations: `vkPeak`, `VulkanDevice`, `vk_device_info_t`, the coopmat tile and sub-group width helpers, the compute descriptors, `ScopeExit`, `vkWidthNote()`; it includes the generated `vk_shaders_generated.h`. The public entry header, `include/vulkan/vulkan_backend.h`, declares only `vulkanBackend()` |
| `vk_peak.cpp` | `vkPeak` class: ctor, `initInstance()`, `cleanup()`, `runKernel()`, `runAll()`, `enumerate()`; `vulkanDescribe()`, each device's description (*Identity and description*); `vulkanBackend()`, the registry's entry |
| `vulkan_device.cpp` | `VulkanDevice` class: `init()` (4-step: basic info → CU count → optional features → logical device), `cleanup()`, `createBuffer()`, `createComputePipeline()`, `submitAndWait()` |
| `compute_kernel.cpp` | `vkPeak::runComputeKernel()` — shared compute-peak driver: buffer/descriptor/pipeline scaffolding used by all `runCompute*` wrappers |
| `compute_float.cpp` | `runComputeSP`, `runComputeHP`, `runComputeDP`, `runComputeMP`, `runComputeBF16` |
| `compute_int.cpp` | `runComputeInt32`, `runComputeInt8DP` |
| `coopmat.cpp` | `runCoopMatrix` — cooperative matrix (tensor-core) umbrella |
| `global_bandwidth.cpp` | `runGlobalBandwidth` |
| `local_bandwidth.cpp` | `runLocalBandwidth` |
| `image_bandwidth.cpp` | `runImageBandwidth` |
| `transfer_bandwidth.cpp` | `runTransferBandwidth` |
| `kernel_latency.cpp` | `runKernelLatency` |
| `shaders/` | GLSL compute shaders (`.comp`) compiled to SPIR-V at build time |
| `shaders/mad_chain.glsl` | The MAD-chain shapes every compute-peak shader races (`CHAIN_DECL` / `MAD_16` / `MAD_128` / `CHAIN_TRIP` / `CHAIN_MAP` / `CHAIN_RESULT`) |
| `shaders/coopmat_chain.glsl` | The MulAdd run every coopmat shader runs (`CM_TA`/`CM_TB`/`CM_TC`, `CM_DECLARE`, `CM_MMA_TRIP`, `CM_STORE_ALL`) on one accumulator or four — and why it is shaped that way |
| `shaders/dp4a_chain.glsl` | The dot-product chains every `compute_int8_dp_v*` shader runs (`DP_DECL_X`, `DP_CHAIN_DECL`, `DP_CHAIN_16`, `DP_CHAIN_SUM`): an accumulator pair or a four-accumulator cycle — and the rules both keep |
| `cmake/configure.cmake` | `XPUPEAK_ENABLE_VULKAN`, the Vulkan SDK / loader search and the configure-summary line; included by the root (the mobile superprojects set `Vulkan_*` themselves) |
| `cmake/CompileShaders.cmake` | `compile_shaders()` — glslc → SPIR-V → embedded C++ arrays, and the header that declares them (`vk_shaders_generated.h`, in the build tree: the `vk_shaders` externs, `VK_HAS_<NAME>` and `VK_ALT_SHADER(<name>)`) |

## Identity and description

Each device is described once, by `vulkanDescribe()` in `vk_peak.cpp`, from
the `VkPhysicalDevice` alone: `runAll()` hands the description to
`beginDevice()` and `enumerate()` to the listing, so `--list-devices`, the
app's catalog and the saved run show and link a device alike
(`include/common/AGENTS.md` § What a backend describes at `beginDevice()`).

- **Identity**, read by `include/common/hardware_link.h`: `deviceUUID` and,
  on Windows, `deviceLUID` (`VkPhysicalDeviceIDProperties`), and its PCI
  address where `VK_EXT_pci_bus_info` gives it.  A CPU device (llvmpipe,
  lavapipe) is the host CPU.  NVIDIA's UUID is CUDA's; KosmicKrisp's and
  MoltenVK's match nothing, so on Apple silicon the device joins Metal's GPU
  by the sole rule.
- **Facts**: vendor and device ids, integrated or discrete, the compute units
  the vendor's own extension counts (SM, CU, core) and a discrete part's
  device-local heap.
- **Software**: `api_version` is the device's `apiVersion`.  From
  `VkPhysicalDeviceDriverProperties` (1.2, or `VK_KHR_driver_properties`
  before it): `implementation` is the `driverName` (`KosmicKrisp`,
  `llvmpipe`, `NVIDIA`), and `native_api` the API under a driver that is
  itself a translation, by its `driverID` (`vulkanNativeApi()`: KosmicKrisp
  and MoltenVK on `metal`, Dozen on `d3d12`, Venus and gfxstream on the
  host's `vulkan`).  `driver` is the `driverVersion` decoded the vendor's way
  (`driverVersionString()`: NVIDIA and Intel's Windows driver pack their own).
- **Properties**: none.  The heaps and compute units are the processor's.

The run's `vk_device_info_t` still asks for the `driverID` itself
(`queryDriverInfo()`), which the crash gates key on; what a device shows is
only ever its description.

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  Vulkan specifics:

- `vk_compute_desc_t::description` (test) and
  `vk_compute_variant_t::description` (one reading); `runComputeKernel()`
  forwards both on every path, skips included.
- `vkWidthNote()` (`vk_peak.h`) is the shared wording for the
  `x1`/`x2`/`x4` width readings.
- **int8_dp's `x1`/`x2`/`x4` are NOT a width sweep** — one, two and four
  *independent dot-product chains*.  They carry their own notes; do not unify
  them onto `vkWidthNote()`, and their axis is "chains in flight", not "vector
  width".
- **Every coopmat data type is one reading of ONE test**
  (`matrix-compute@cooperative matrix`), not a test each.  `runCoopMatrix`
  opens one scope and every `#ifdef` block writes into it via
  `vk_compute_desc_t::scope`, leaving the other header fields null.  The
  reading is named by its data type alone;
  the driver-advertised tile goes in its NOTE, appended by `bindCoopTile`,
  because a shape in the name would differ between a device that measured the
  reading and one that skipped it — the same reading under two ids.  A data
  type runs at the first advertised tile the driver will build: `rankTiles`
  (`vk_peak.cpp`) keeps every tile, best first, and a refusal to build
  (`vk_compute_desc_t::refused`, set by `runComputeKernel`) moves
  `runCoopMatrix` on to the next; the note counts any it refused.  A tile the
  driver advertised without a subgroup width (no
  `VK_EXT_cooperative_matrix_maintenance1`) is also timed at each narrower
  width the device can pin (`coopmatSubgroupWidths()` in `vk_peak.h`): the
  runner hands each reading back through `vk_compute_desc_t::reading` instead
  of emitting it, and `runCoopMatrix` emits the fastest, naming the width in
  the note.  A width that could not run comes back as 0 with its error in
  `::failure`; a race in which none ran carries the first width's.  The prose
  goes on `metricDescription` — the test's own description covers the family.
  int8 carries `metricUnit = "ops"`, which is what
  lets it share the test instead of needing a `coopmat_int8` twin.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  Vulkan specifics:

- `vk_compute_desc_t::dims` (the test it opens), `::metricDims` (the
  single-variant path's reading) and `vk_compute_variant_t::dims` (one
  reading, beside its note); `runComputeKernel()` forwards them on every
  path, skips included, and sets the compute families' `revision`.
- Vector tests carry their data type on the test and `width` per reading;
  `bfloat16-compute` is `{dtype: bf16, acc: fp32}` (fp32 chains between bf16
  roundings), and the int8_dp rows are `chains`; `runComputeKernel()` spells
  each reading's id from them (`x4`).
- `matrix-compute@cooperative matrix`: each block's `metricDims` say `dtype`, and `acc: fp16` on the
  `fp16 acc_fp16` row, whose id `coopRowId()` spells from them; `bindCoopTile` adds the `tile` that ran ("16x16x16"), and a row
  that raced subgroup widths names the winner as `form` ("subgroup_16").
- Bandwidth: global `{op: read}` and `width`, local `width`, image
  `pixel_format: rgba32f`, transfer `direction` and `memory: pinned` (the
  HOST_VISIBLE buffer is the driver's own mapped memory).  Latency: `op`.
- `revision` is 2 where a test's method changed in a release after it first
  shipped, in a way that moved its numbers (the compute families, coopmat,
  global, local and image bandwidth); the reason is beside the line that sets
  it.  1 otherwise.  The native GPU backends count the same way.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate category file (or create a new one) + update `CMakeLists.txt` + this file.
- A test's setup checks every call that can fail and ends the test through
  its skip helper, which records every reading the test would have produced
  as an error with the failure as its reason.  Each object it makes gets a
  `ScopeExit` (`vk_peak.h`) on the next line, holding the call that frees it,
  so a failure part-way frees exactly what was made and the test keeps no
  cleanup list of its own.
- If you add a new `.comp` shader → add it to `XPUPEAK_VK_SHADERS` in
  `CMakeLists.txt`, and put the code that uses `vk_shaders::<name>` under
  `#ifdef VK_HAS_<NAME>`: a shader glslc rejects is left out with a warning, and
  is then declared nowhere.
- Shaders compile to **SPIR-V 1.5** (`--target-env=vulkan1.2`), not 1.6.  At 1.6
  a specialized work-group size becomes `OpExecutionModeId LocalSizeId`, gated on
  maintenance4; at 1.5 the same GLSL becomes the classic `LocalSize` mode plus a
  `gl_WorkGroupSize` spec constant, which every driver has handled since Vulkan
  1.0.  Nothing here needs 1.6.  `initInstance` asks for Vulkan 1.2 to match:
  a SPIR-V 1.5 module is valid only on a device used at 1.2 or later, and a
  device is used at the lower of that and its own version.  Raise both together.
  Below 1.6, a stage with cooperative-matrix instructions must be built with
  full subgroups: coopmat's descs set `requireFullSubgroups`, and
  `createComputePipeline` applies it where it is legal.
- Coopmat shaders take **M/N/K and the work-group width as specialization
  constants (ids 0–3) and the trip count as a push constant**.  The trip count
  is pushed on purpose: a compile-time bound lets the driver unroll the whole
  run, and a fully unrolled run is both what a shader compiler chokes on and what
  it can fold into a closed form.  `COOPMAT_MMA_PER_TRIP` in
  `include/common/kernel_constants.h` must stay equal to the MulAdds in one
  `CM_MMA_TRIP` of `shaders/coopmat_chain.glsl`, in both its shapes.  Every
  coopmat shader's push block is `{A, trips, spread}`, matching `CoopPush` in
  `coopmat.cpp`; `spread` stays 0 and exists so no compiler can treat a tile as
  one value (why: the header).
- A shader that `#include`s one of the shared chain headers is compiled
  **twice**, the second time with that header's other shape --
  `-DMAD_CHAIN_AFFINE` for `mad_chain.glsl`, `-DCM_CHAIN_ALT` for
  `coopmat_chain.glsl`, `-DDP4A_CHAIN_ALT` for `dp4a_chain.glsl` -- and
  embedded as `<name>` and `<name>_alt`.  `CompileShaders.cmake` detects this
  from the source, so adopting the shared chain is the only step there; then
  pass `VK_ALT_SHADER(<name>)`, the second build's (pointer, size) or
  `nullptr, 0` where it has none, as the variant's last field (a
  single-variant desc -- coopmat -- carries it in `altSpirv`; `bindCoopTile`
  drops it for a tile whose four accumulators would not fit, and sizes the
  buffer for the four tiles the alt stores).  The float families' and int8_dp's descs also set
  `raceHalfSubgroup`, and `runComputeKernel` then times the `_alt` module at
  half the pinned subgroup width too, where the device offers it.  It emits
  the fastest reading; `--verbose` prints them all.  Why the shapes and the
  widths: the MAD chain block in `include/common/kernel_constants.h`, and the
  two other headers' own comments.
- `runComputeKernel` pins every pipeline it builds to a subgroup width: the
  desc's `requiredSubgroupSize`, or the width the device reports when that is
  0.  Left to choose, Intel's Windows driver compiles compute shaders at
  SIMD16, where Alchemist runs fp16 at its fp32 rate; the measurements are in
  that comment.  The bandwidth and latency tests build their own pipelines and
  stay unpinned -- nothing measured says the width matters there.
- If you change `vkPeak` interface → update `vk_peak.h`.
- If you change `VulkanDevice` → update `vulkan_device.cpp` + `vk_peak.h`.
- If you change `CompileShaders.cmake` → build once with a shader glslc rejects,
  and once with one whose second build alone fails.
