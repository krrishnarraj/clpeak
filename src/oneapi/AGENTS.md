# src/oneapi — oneAPI/SYCL backend

`OneapiPeak`, built as `peak_oneapi`.  Kernels are C++ lambdas: DPC++ emits
SPIR-V at build time and the SYCL runtime compiles it at first launch, so
nothing is embedded.

It builds only with `icpx` and the IntelSYCL package, and is left out without
them.  Source the oneAPI toolkit's `setvars.sh`, then:

```console
cmake -S . -B build -DXPUPEAK_ENABLE_ONEAPI=ON -DCMAKE_CXX_COMPILER=icpx
```

## Key Files

| File | Purpose |
|------|---------|
| `oneapi_peak.h` | Every declaration, and the one include of `<sycl/sycl.hpp>`: `OneapiPeak`, `OneapiDevice`, `oneapi_device_info_t`, `oneapiWidthNote()`, `oneapiSkipWidths()` |
| `oneapi_peak.cpp` | `runAll()`, `enumerateDevices()` (GPUs, else whatever else there is), `oneapiDescribe()`, and the timing (`runKernel()`) |
| `oneapi_device.cpp` | `OneapiDevice`: the queue, and each capability a test asks |
| `compute_kernel.cpp` | Block sizing and the flops arithmetic of the compute tests |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests, swept over widths 1 to 16.  The float families share their chains (`affineChains`, `narrowAffineChains`) and their race (`raceShape`) |
| `joint_matrix.cpp` | `matrix-compute@joint_matrix`, XMX: one row per type triple and tile the device advertises |
| `joint_matrix_block.cpp` | The second shape that test races, in a file of its own so that a driver which cannot build it keeps the first |
| `joint_matrix_spread.h` | `jmSpread()`, which keeps the compiler from holding a tile as one value |
| `onemkl.cpp` | `gemm@oneMKL`: each data type in a context of its own, so that a fault stays with it |
| `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`, `kernel_latency.cpp` | One test each |
| `cmake/configure.cmake` | The option, the IntelSYCL and oneMKL search, the compiler check |

`XPUPEAK_ONEAPI_HAS_ONEMKL` and `XPUPEAK_ONEAPI_HAS_JOINT_MATRIX` are defined
where the build found each.  Without one its test records skips.

## Identity and description

By `oneapiDescribe()`.

- **Identity**: the PCI address and UUID, through Intel's SYCL extensions
  where the device has them.  A CPU device is the host CPU.
- **Facts**: PCI ids, vendor, compute units (EUs on Intel), clock; for a GPU,
  integrated or its memory.
- **Software**: the SYCL backend under it as `native_api`, and its driver.
- **Properties**: the sub-group sizes.  The compiler is
  `OneapiPeak::buildSdk()`, a fact of the build.

## Rules

- **Text and dims are written at each call.**  There is no descriptor.  A
  width's note and `width` dim come off the template parameter, in
  `runFpWidth` and `runIntWidth`.
- **Every width does the same work per work-item**: `baseIters / W` trips at
  width W.
- **Each kernel shape has its own SYCL kernel-name type.**  The shapes, and
  which are raced: `include/common/kernel-rules.md`.
- **`matrix-compute` and `gemm` are one test each.**  The integer rows carry
  `ops` as their own unit.
- **joint_matrix rows are what the device advertises** (`matrix_combinations`),
  never a list.  joint_matrix takes its tile at compile time, so an advertised
  shape outside `XPUPEAK_JM_SHAPES` records a skip that names it.
- **An 8-bit integer pair is `int8` whatever its signs.**  The mixed-sign rows
  keep them in the id (`s8u8`).
- **The winner of a race is the row's `form`**: `chain_spread`, `blocks_4acc`,
  `gemm_bias_s8u8_tn`.
- **oneMKL's rows are checked once they are timed**, by the table of
  `include/common/AGENTS.md` § What a row's data type claims, so a check that
  faults the context costs a float row nothing.  A refused int8 form hands over
  to the next fastest.

## Gotchas

- **No int8 dot-product test, on purpose.**  SYCL has no dot-product
  intrinsic: `dot_acc` is plain C++ that the compiler does not turn into the
  instruction, so the row would read emulation.  OpenCL and Vulkan measure it
  on the same GPU.  What adding one takes is at the top of `compute_int.cpp`.
- **No `double` in an fp32 or fp16 kernel**, seeds included.  One pulls in the
  fp64 aspect, and the kernel then fails to launch on an Arc.  Width 1 folds it
  away, so the symptom is that every width above it fails.
- **A function that a kernel's loop calls is `[[gnu::always_inline]]`**, and
  the seed reaches the kernel as an argument, never a constant.  Otherwise
  DPC++ unrolls the loop differently or folds the seed, and the row measures
  another kernel.
- **joint_matrix's B operand is `layout::ext_intel_packed`.**  XMX refuses a
  `row_major` one at launch.
- **A new joint_matrix kernel decides whether the compiler may see a tile as
  one value**, which changes the rate both ways.  `joint_matrix_spread.h` and
  `runJmVariant` say when to spread it.  `spread` reaches the kernel as a parameter, never a
  constant.
- **A work-group is not one sub-group on Intel**, so work counted per
  sub-group has to be measured in the kernel.  Read `JM_SG_COUNT_NOTE` in
  `joint_matrix.cpp` before writing another sub-group collective.
  `reqd_sub_group_size` works on plain vector kernels only.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A device capability → `oneapi_device_info_t`, filled in
  `OneapiDevice::init()`.
