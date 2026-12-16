# src/webgpu — WebGPU Backend Implementation

`WebgpuPeak` class implementation: dynamic WebGPU C API loader (`--webgpu-lib`
or standard library search), adapter/device setup, WGSL compute shaders, and
per-benchmark runners. Built as `peak_webgpu` static library with only the
vendored standard `webgpu.h` header (`third_party/webgpu/webgpu.h`, the
revision the pinned wgpu-native was built against) needed at build time.

## Key Files

| File | Purpose |
|------|---------|
| `webgpu_runtime.h` / `webgpu_runtime.cpp` | `dlopen` loader for a `webgpu.h` implementation (or `--webgpu-lib` / `xpupeak_set_webgpu_library`, fixed per process by the first load: an `xpupeak::RuntimeLibrary`, `include/common/runtime_library.h`), `webgpuRuntimeStatus()` for the GUI's settings card, X-macro symbol resolution, and `wgpuWaitOne()` future waiter |
| `webgpu_device.cpp` | `WebgpuDevice`: adapter info/limits/feature probing, device creation requesting full adapter limits and optional `ShaderF16` feature, error scopes, buffer/texture/pipeline helpers |
| `webgpu_peak.h` | The backend's declarations: `WebgpuPeak`, `WebgpuDevice`, `wgpu_device_info_t`, the compute descriptors, `wgpuWidthNote()`, the runtime status; `webgpu.h`'s handle types only forward-declared. The public entry header, `include/webgpu/webgpu_backend.h`, declares `webgpuBackend()` and the setter the app calls, `webgpuSetLibraryOverride()` |
| `webgpu_peak.cpp` | `WebgpuPeak`: instance/adapter enumeration (by power preference, then over D3D12 and Vulkan each, so a GPU an implementation reaches two ways is two devices, told apart by `native_api`), `runKernel()` calibrated timing, `runAll()`, `enumerate()`; `webgpuDescribe()`, each adapter's description (*Identity and description*); `webgpuBackend()`, the registry's entry |
| `wgsl_shaders.h` | WGSL compute shader generators matching the exact MAD-chain, DP4a, bandwidth, and latency op/byte budgets in `include/common/kernel_constants.h` |
| `compute_kernel.cpp` | Shared compute-peak runner (output storage + uniform seed buffer, squaring vs alt chain race with `MAX_ALT_CHAIN_RATIO` guard, and the float families' `fma()` vs `a*b + c` spelling race, a `FormRace`) |
| `compute_float.cpp` | `runComputeSP`, `runComputeHP` (`f16`), `runComputeMP` (`f16 -> f32`) |
| `compute_int.cpp` | `runComputeInt32`, `runComputeInt8DP` (`dot4I8Packed`) |
| `global_bandwidth.cpp` | `runGlobalBandwidth` (fp32 widths `x1` / `x2` / `x4`) |
| `local_bandwidth.cpp` | `runLocalBandwidth` (`var<workgroup>`) |
| `image_bandwidth.cpp` | `runImageBandwidth` (`rgba32float` `textureLoad`, 4 walk shapes via WGSL `override` constants) |
| `transfer_bandwidth.cpp` | `runTransferBandwidth` (`copyBufferToBuffer` H2D/D2H) |
| `kernel_latency.cpp` | `runKernelLatency` (empty 1x1x1 dispatch roundtrip) |

## Identity and description

Each adapter is described once, by `webgpuDescribe()` in `webgpu_peak.cpp`,
from the runtime and the `WGPUAdapter` alone: `runAll()` hands the
description to `beginDevice()` and `enumerate()` to the listing, so
`--list-devices`, the app's catalog and the saved run show and link a device
alike (`include/common/AGENTS.md` § What a backend describes at
`beginDevice()`).  All of it comes from `WGPUAdapterInfo` and the adapter's
limits.

- **Identity**, read by `include/common/hardware_link.h`: `webgpu.h` names no
  UUID, LUID, PCI address or registry ID, so nothing links strongly: a GPU
  joins the other backends' views of it by the sole rule, by its vendor.  A
  CPU adapter (lavapipe, SwiftShader, WARP) is the host CPU.
- **Facts**: vendor and device ids (the API under it's: PCI ids on Vulkan and
  D3D12), the implementation's `vendor` string unless it is the adapter's
  name again (a Mali's), and integrated or discrete
  from the adapter type.  wgpu-native over Metal gives no ids and no vendor;
  on Apple silicon the description says Apple's PCI vendor id, as
  `metalIdentify()` does, and the integrated adapter type puts the GPU in the
  SoC package, so a WebGPU-only run on a Mac has `gpu0` there too.
- **Software**: `implementation` and `version` as the loader found them
  (`WebgpuRuntime::implementation`, set in `resolveApi()`): `webgpu.h` has no
  query for it, so only a library that identifies itself is named --
  wgpu-native, by its own `wgpuGetVersion()`, with `version` from it where
  the build was stamped with one (a release's is; Homebrew's returns 0, and
  no version is written).  Any other implementation (Dawn, …) has none
  rather than a guessed one.  `native_api` is the adapter's backend type
  (`webgpuNativeApi()`), and `driver` the adapter's description, where
  wgpu-native puts the driver's own version.
- **Properties**: `Architecture`, the implementation's own word, where it
  gives one, and `Largest storage buffer` (`maxStorageBufferBindingSize`),
  which bounds the bandwidth tests' buffers.  Never the library's path.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  WebGPU's are Vulkan's for the same
measurement, so `webgpu` sits under the same measure keys:

- `wgpu_compute_desc_t::dims` (the test: its `dtype`) and
  `wgpu_compute_variant_t::dims` (one reading, beside its note: `width`, or
  int8_dp's `chains`); `runComputeKernel()` forwards them on every path,
  skips included, and spells each reading's id from them (`x4`).
- Bandwidth: global `{op: read}` and `width`, local `width`, image
  `pixel_format: rgba32f` (the walk shapes raced are Vulkan's, by Vulkan's
  names, in the `--verbose` log), transfer `direction` and `memory: pinned`
  (a mappable buffer the implementation allocated).  Latency: `op`.
- `revision` 2 on the float families (fp32, fp16, mixed precision): since
  3.1.0 shipped them they race the spelling of their multiply-add
  (`compute_float.cpp`'s header).  The rest have none: no method has changed.
- int8_dp on a GPU without the instruction measures the implementation's
  lowering of `dot4I8Packed`; why Apple's GPUs read below Vulkan's is beside
  `runComputeInt8DP()`.

A lost device (the device-lost callback, `WebgpuDevice::isLost()`) stops the
device's remaining tests, with one error line in the log.

## wgpu-native

The runtime the mobile apps carry (`app/AGENTS.md`, Building), and Homebrew's
on desktop.  It departs from `webgpu.h`: some calls abort the process and
every future it returns is null.  `WebgpuRuntime::wgpuNative` marks it; the crash gates are in
the root `NOTES.md`, and a new call into the runtime has to be tried against it.
