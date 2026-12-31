# src/vulkan — Vulkan backend

`vkPeak`, built as `peak_vulkan`.  Its kernels are GLSL compute shaders,
compiled to SPIR-V at build time and embedded.

## Key Files

| File | Purpose |
|------|---------|
| `vk_peak.h` | Every declaration: `vkPeak`, `VulkanDevice`, `vk_device_info_t`, the compute descriptors, the tile and sub-group width helpers, `ScopeExit`, `vkWidthNote()` |
| `vk_peak.cpp` | `initInstance()`, `runAll()`, `enumerate()`, `vulkanDescribe()`, and the timing (`runKernel()`) |
| `vulkan_device.cpp` | `VulkanDevice`: the features a device offers, buffers, pipelines, submission |
| `compute_kernel.cpp` | `runComputeKernel()`, the one runner behind every compute peak, coopmat's included |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests |
| `coopmat.cpp` | `matrix-compute@cooperative matrix`: one block per data type, and which tile it runs at |
| `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`, `kernel_latency.cpp` | One test each |
| `shaders/` | The `.comp` sources, and the chains they share: `mad_chain.glsl` for the vector peaks, `dp4a_chain.glsl` for int8 dot products, `coopmat_chain.glsl` for cooperative matrix.  Each header says why it is shaped so |
| `CMakeLists.txt` | The shader list, `XPUPEAK_VK_SHADERS` |
| `cmake/` | `configure.cmake`, the option and the loader search; `CompileShaders.cmake`, GLSL to embedded SPIR-V and the header that declares it |

## Identity and description

By `vulkanDescribe()`, from the `VkPhysicalDevice` alone.

- **Identity**: `deviceUUID` (NVIDIA's is CUDA's), on Windows the LUID, and
  the PCI address where the driver gives it.  On Apple silicon nothing
  matches, so the device joins Metal's GPU as the only one of its vendor.  A
  CPU device is the host CPU.
- **Facts**: ids, integrated or discrete, the compute units the vendor's
  extension counts, a discrete GPU's heap.
- **Software**: the device's `apiVersion`; the driver's name as
  `implementation`; the API under a driver that translates as `native_api`
  (`vulkanNativeApi()`); `driverVersion` decoded the vendor's way.
- **Properties**: none.

A crash gate keys on the `driverID` of `vk_device_info_t`, never on what the
description shows.

## Rules

- **A test's text and dims ride its descriptor** (`vk_compute_desc_t`,
  `vk_compute_variant_t`), which `runComputeKernel()` forwards on every path,
  skips included.
- **The int8 dot product's `x2` and `x4` are independent chains**, not widths,
  and carry notes of their own.
- **Cooperative matrix is one test, a reading per data type.**  The scope is
  opened once and passed down.  int8 carries `ops` as its own unit.
- **The tile is in the reading's note and dims, never in its id**, which has to
  be the same on a device that skipped it.  A data type runs at the first
  advertised tile the driver will build (`rankTiles()`), and where the tile
  names no sub-group width, at the fastest of the widths the device can pin
  (`coopmatSubgroupWidths()`), which its `form` names.
- **A setup checks every call that can fail**, and ends its test through its
  skip helper, which records every reading as an error with the reason.  Each
  object gets a `ScopeExit` on the next line, holding the call that frees it.
- **Compute pipelines are pinned to a sub-group width**: the descriptor's, or
  the one the device reports.  The bandwidth and latency tests are not.
- **SPIR-V 1.5 and Vulkan 1.2 go together** (`CompileShaders.cmake`,
  `initInstance()`): raise both or neither.  Cooperative matrix below 1.6 needs
  `requireFullSubgroups`.

## Adding a shader

1. Add the `.comp` to `XPUPEAK_VK_SHADERS`.
2. Put the code that uses `vk_shaders::<name>` under `#ifdef VK_HAS_<NAME>`.  A
   shader glslc rejects is left out of the build with a warning, and declared
   nowhere.
3. Include the shared chain of its kind.  The build then compiles it twice, the
   second time as `<name>_alt` with that header's other shape.  Pass
   `VK_ALT_SHADER(<name>)` as the variant's last field, or in a cooperative
   matrix descriptor's `altSpirv`.  The runner times both and reports the
   faster.  A dot-product shader gets a third build, `<name>_nosat`, passed as
   `VK_NO_SAT_SHADER(<name>)`.
4. A float family, and int8's dot product, sets `raceHalfSubgroup` too:
   `include/common/kernel-rules.md` § The second float shape.
5. A cooperative-matrix shader takes M, N, K and the work-group width as
   specialization constants 0 to 3, and the push block `{A, trips, spread}`
   (`CoopPush` in `coopmat.cpp`).  `spread` stays 0.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- `CompileShaders.cmake` → build once with a shader glslc rejects, and once
  with one whose second build alone fails.
