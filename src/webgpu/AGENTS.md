# src/webgpu — WebGPU backend

`WebgpuPeak`, built as `peak_webgpu`.  It loads whichever `webgpu.h`
implementation is on the machine at run time, and needs only the vendored
header (`third_party/webgpu/webgpu.h`) to build.

## Quick Lookups

- Which library loads, and what it is called? → `webgpu_runtime.cpp`
- A call that aborts under wgpu-native? → *wgpu-native* below, and `NOTES.md`
- What a kernel does? → `wgsl_shaders.h`, which generates every one
- Why a compute peak has two spellings and two shapes? →
  `include/common/kernel-rules.md` § Which backend races what

## Key Files

| File | Purpose |
|------|---------|
| `webgpu_runtime.{h,cpp}` | The loader: the library's choice (`include/common/runtime_library.h`), its symbols, who made it, and `wgpuWaitOne()` |
| `webgpu_peak.h` | Every declaration: `WebgpuPeak`, `WebgpuDevice`, the compute descriptors, `wgpuWidthNote()` |
| `webgpu_peak.cpp` | `runAll()`, the adapter list, `webgpuDescribe()`, and the timing (`runKernel()`) |
| `webgpu_device.cpp` | `WebgpuDevice`: limits, features, error scopes, buffers and pipelines |
| `wgsl_shaders.h` | The WGSL generators, written from the budgets of `include/common/kernel_constants.h` |
| `compute_kernel.cpp` | `runComputeKernel()`, the one runner behind every compute peak |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests |
| `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`, `kernel_latency.cpp` | One test each |
| `cmake/configure.cmake` | The option |

`include/webgpu/webgpu_backend.h` also declares `webgpuSetLibraryOverride()`,
which the app's settings call.

## Identity and description

By `webgpuDescribe()`, from the adapter's info and limits.

- **Identity**: `webgpu.h` gives no identifier, so a GPU joins the other
  backends' views as the only one of its vendor.  A CPU adapter is the host
  CPU.
- **Facts**: vendor and device ids, integrated or discrete.  Over Metal
  wgpu-native gives neither id, and the description says Apple's.
- **Software**: `implementation` and `version` only where the library
  identifies itself, never a guess; the API under it as `native_api`; the
  adapter's description as `driver`.
- **Properties**: the implementation's architecture word, and the largest
  storage buffer, which bounds the bandwidth buffers.  Never the library's
  path.

## Rules

- **A GPU reached over two APIs is two devices**, told apart by `native_api`.
- **The readings' dims are Vulkan's** for the same measurement, so both sit
  under one measure key.
- **A test's text and dims ride its descriptor** (`wgpu_compute_desc_t`,
  `wgpu_compute_variant_t`), which `runComputeKernel()` forwards on every path,
  skips included.
- **A lost device ends its remaining tests**, with one error in the log
  (`WebgpuDevice::isLost()`).

## wgpu-native

The implementation the mobile apps carry (`app/android/AGENTS.md`), and Homebrew's.
It departs from `webgpu.h`: some calls end the process, and every future it
returns is null.  `WebgpuRuntime::wgpuNative` marks it, `NOTES.md` lists the
gates, and a new call into the runtime is tried against it first.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- The vendored header → `tools/update_runtimes.sh`: it is the revision the
  pinned wgpu-native was built against.
