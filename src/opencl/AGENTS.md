# src/opencl — OpenCL Backend Implementation

`clPeak` class implementation: device init, per-benchmark runners, and
OpenCL C kernels (in `kernels/`).  Built as `peak_opencl` static library.

## Quick Lookups

- Looking for the main class / orchestrator? → `cl_peak.cpp`
- Looking for device init / platform enumeration? → `cl_peak.cpp` (top of file)
- Looking for kernel string definitions? → `cl_kernels.cpp`
- Looking for the unified compute test helper? → `compute_test.cpp` (`runComputeTest`)
- Looking for OpenCL utility types? → `cl_common.cpp` + `cl_common.h`
- Looking for .cl kernel sources? → `kernels/*.cl`
- Looking for why a compute family races several chain shapes? → `kernels/mad_chain.cl`
- Looking for the CMake build logic? → `CMakeLists.txt`

## Key Files

| File | Purpose |
|------|---------|
| `cl_peak.h` | The backend's declarations: `clPeak`, `clWidthNote()` / `clChainNote()`, `clGetTestKernels()`. The public entry header, `include/opencl/opencl_backend.h`, declares only `openclBackend()` |
| `cl_peak.cpp` | `clPeak` class: constructor, `runAll()` (devices numbered consecutively across platforms), `run_kernel()`, `enumerate()`; `openclDescribe()`, each device's description, and `openclIdentify()`, who it is (*Identity and description*); `openclBackend()`, the registry's entry |
| `cl_kernels.cpp` | Kernel source strings (stringified .cl includes); `clGetTestKernels(which)` is the source of one test's program -- `runAll` builds one program per selected test, side by side on worker threads |
| `compute_test.cpp` | `runComputeTest()` — shared compute-peak driver for float/int/char/short/etc. |
| `cl_common.h` / `cl_common.cpp` | `device_info_t` struct, device capability queries |
| `cl_utils.h` / `cl_utils.cpp` | OpenCL-only helpers (`roundToMultipleOf`, `trimString`) |
| `global_bandwidth.cpp` | `runGlobalBandwidthTest()` — global memory bandwidth |
| `local_bandwidth.cpp` | `runLocalBandwidthTest()` — local memory bandwidth |
| `image_bandwidth.cpp` | `runImageBandwidthTest()` — image object bandwidth |
| `transfer_bandwidth.cpp` | `runTransferBandwidthTest()` — host↔device transfer |
| `kernel_latency.cpp` | `runKernelLatency()` — launch latency of an empty kernel at one work-item (`kernels/kernel_latency_kernels.cl`) |
| `kernels/` | OpenCL C kernel sources (`.cl` files) |
| `kernels/mad_chain.cl` | The alternate MAD chains (`AF*` affine, `RT*` rotating) every `compute_*_alt_v*` kernel expands.  Included first in `cl_kernels.cpp` so the macros exist before use |
| `cmake/` | `BuildSdk.cmake` — SDK fallback finder; `configure.cmake` — `XPUPEAK_ENABLE_OPENCL` and the configure-summary line, included by the root (the search itself is in `CMakeLists.txt`, where the Android build predefines it) |

## Identity and description

Each device is described once, by `openclDescribe()` in `cl_peak.cpp`, from
the `cl::Device`, its `device_info_t`, its platform and its index: `runAll()`
hands the description to `beginDevice()` and `enumerate()` to the listing,
so `--list-devices`, the app's catalog and the saved run show and link a
device alike (`include/common/AGENTS.md` § What a backend describes at
`beginDevice()`).

- **Identity** (`openclIdentify()`, read by `include/common/hardware_link.h`):
  `cl_khr_device_uuid`'s UUID and LUID, a PCI address by whichever of
  `cl_khr_pci_bus_info`, `cl_nv_device_attribute_query` and
  `CL_DEVICE_TOPOLOGY_AMD` the driver has, on macOS
  `CL_DEVICE_REGISTRY_ID_APPLE` (0 on Apple silicon, so the M1's GPU joins
  Metal's by the sole rule).  A CPU device (PoCL, Intel's CPU runtime) is the
  host CPU.
- **Platform**: `platform` and `platformIndex` are identity of their own, and
  what tells two runtimes on one processor apart (`Intel(R) OpenCL` and
  `Portable Computing Language` on one CPU).  The platform is never copied
  into `software`.
- **Facts**: the vendor id and string, unified memory as integrated,
  NVIDIA's `sm_` arch, compute units named for the vendor
  (`computeUnitName()`), the clock, and a discrete part's memory.  Apple's
  OpenCL answers 1000 MHz for its own GPU, a placeholder, so that device has
  no clock, nor has one whose clock is under 100 MHz (an Adreno on Windows
  answers 1).
- **Software**: `api_version` is the number in `CL_DEVICE_VERSION`
  (`openclApiVersion()`: `3.0` of `OpenCL 3.0 CUDA`), `driver` is
  `CL_DRIVER_VERSION`.  No `implementation`: the platform names it.
- **Properties**: `Largest allocation` (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`),
  which bounds the bandwidth tests' buffers.

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  OpenCL specifics:

- `runComputeTest()` takes the test-level text as a `description` parameter
  (after `unit`); the per-width readings are documented inside the helper,
  which also classifies every test it drives as homogeneous — a "vector
  width" sweep, or int8_dp's "chains in flight" — that is all it ever runs.
- `clWidthNote()` (`cl_peak.h`) is the shared wording for the
  `x1`/`x2`/…/`x16` width readings, used by the compute helper and the
  global/local bandwidth tests.
- `transfer-bandwidth` reports the same two readings as the CUDA/ROCm/oneAPI
  backends -- `h2d` / `d2h`, with the memory in each reading's `memory`
  dim -- so the four are directly comparable on one machine.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  OpenCL specifics:

- `runComputeTest()` takes the test's `dims` -- its family's data type -- at
  each call in `runAll()`, and gives each reading its `width`, or int8_dp's
  `chains`: its v2..v16 are independent chains (`clChainNote()`), as
  Vulkan's are.  Each reading's id is spelled from those (`x1` … `x16`).
  The integer families are int32, int24 (mad24), int8 and int16;
  integer-compute's `x8` is an 8-wide int32 vector.
- Bandwidth: global `{op: read}` and `width`, local `width`, image
  `pixel_format: rgba32f`, transfer `direction` and `memory`.  A driver that
  will not map the pinned buffer gets the same ids with `memory: pageable`,
  so they never compare as pinned ones.  Latency: `op`, on the skips of a device with no
  profiling queue too.
- `skipAll()` records no dims, so it stays only where the readings differ in
  `width` alone.
- `revision` is 2 where a test's method changed in a release after it first
  shipped, in a way that moved its numbers (the compute families, global,
  local and image bandwidth, kernel launch latency); the reason is beside the
  line that sets it.  1 otherwise.

## Chain shapes

Every compute family defines its kernels at least twice: `compute_<fam>_v<W>`
with the squaring chain, and `compute_<fam>_alt_v<W>` with a second shape from
`kernels/mad_chain.cl`.  Float families use the affine `AF*` macros, written
once per width as `<FAM>_ALT_V<W>(NAME, ATTR)`; where `runAll` passes
`-DXPUPEAK_ALT_SG16` (a device offering sub-group 16 through
`cl_intel_required_subgroup_size`) the same macro also instantiates
`compute_<fam>_alt_sg16_v<W>` pinned to 16.  Integer families use the rotating
`RT*` ones -- an integer affine recurrence folds legally and Apple's compiler
folds it.  `compute_int8_dp` defines its own second shape, a four-accumulator
dot cycle (`DP_ALT_V<W>`, widths 1, 2 and 4), and pins it to 16 the same way.
`runComputeTest` times every kernel a width has and reports the fastest; a
family with no `_alt` kernel simply races nothing.  All shapes must spell the
same number of chain instructions per work-item so the readings stay
comparable.  Per loop
trip, the fp32/fp16 squaring kernels run 128 (`MAD_128`, but 16 at width 16),
mixed precision runs 128 in both shapes (`AF*_128`), and everything else 16.
Full rationale: `mad_chain.cl` and the MAD chain block in
`include/common/kernel_constants.h`.

## When You Change This Directory

- If you add a new benchmark `.cpp` → update `CMakeLists.txt` + this file.
- If you add a new `.cl` kernel → update `cl_kernels.cpp` + the kernels table above.
- If you change `clPeak` interface → update `cl_peak.h`.
- If you change the SDK detection → test on macOS (framework) and Linux (ICD).
