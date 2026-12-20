# src/oneapi — oneAPI/SYCL Backend Implementation

`OneapiPeak` class implementation: SYCL queue/device init, per-benchmark
runners, and SYCL kernels expressed inline as C++ lambdas. Built as
`peak_oneapi` static library. Compiles only with `icpx` or
`clang++ -fsycl`; the IntelSYCL CMake package is required.

Unlike the CUDA/ROCm/OpenCL backends there is no runtime kernel compilation
and no kernel-source embedding step — the DPC++ compiler emits SPIR-V at
build time and the SYCL runtime JITs it on first launch.

## Quick Lookups

- Looking for the main class / orchestrator? → `oneapi_peak.cpp`
- Looking for OneapiDevice class (SYCL device/queue init, info)? → `oneapi_device.cpp`
- Looking for SYCL device enumeration? → `oneapi_peak.cpp` (`enumerateDevices` — prefers GPUs, falls back to CPU/accelerator when no GPU is visible; `syclPlatforms` — when `get_platforms()` throws, hands SYCL the OpenCL platforms through interop)
- Looking for the shared compute helpers (block sizing, flops math)? → `compute_kernel.cpp`
- Looking for kernel timing? → `oneapi_peak.cpp` (`OneapiPeak::runKernel`)
- Looking for FP compute benchmarks? → `compute_float.cpp`
- Looking for int compute benchmarks? → `compute_int.cpp`
- Looking for joint_matrix (XMX) benchmarks? → `joint_matrix.cpp` (its sixteen-product block kernels: `joint_matrix_block.cpp`; the per-lane tile refill both use: `joint_matrix_spread.h`)
- Looking for oneMKL GEMM benchmark? → `onemkl.cpp`
- Looking for bandwidth benchmarks? → `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`
- Looking for kernel latency? → `kernel_latency.cpp`

## Key Files

| File | Purpose |
|------|---------|
| `oneapi_peak.h` | The backend's declarations: `OneapiPeak`, `OneapiDevice`, `oneapi_device_info_t`, `oneapiWidthNote()`; the one header that includes `<sycl/sycl.hpp>`. The public entry header, `include/oneapi/oneapi_backend.h`, declares only `oneapiBackend()` |
| `oneapi_peak.cpp` | `OneapiPeak`: ctor, `runAll()`, `runKernel()`, `enumerate()`, `enumerateDevices()`; `oneapiDescribe()`, each device's description, and `buildSdk()` (*Identity and description*); `oneapiBackend()`, the registry's entry |
| `oneapi_device.cpp` | `OneapiDevice::init()` — sets up `sycl::queue`, populates `oneapi_device_info_t` (vendor, CUs, sub-group sizes, fp16/fp64/bf16/XMX flags) |
| `compute_kernel.cpp` | Shared helpers (`pickComputeBlocks`, `computeFlops`) reused by `compute_float.cpp` / `compute_int.cpp` |
| `compute_float.cpp` | `runComputeSP`/`HP`/`DP` (vector-width sweep `{1,2,4,8,16}` via `sycl::vec<T,W>`+`fma`, readings `x1` … `x16`), `runComputeMP`/`runComputeBF16` (scalar) |
| `compute_int.cpp` | `runComputeInt32` (width sweep `x1` … `x16`). No int8 dot-product test — see Gotchas |
| `joint_matrix.cpp` | `runJointMatrix` — XMX matrix engine via `sycl::ext::oneapi::matrix` (gated by `XPUPEAK_ONEAPI_HAS_JOINT_MATRIX`). The row list is **derived from the device's `matrix_combinations` table**, not hardcoded: one row per advertised (A, B, accumulator) type triple and tile shape. `XPUPEAK_JM_SHAPES` is the compiled (M,N) set — joint_matrix needs the tile at compile time — and an advertised shape outside it records an `Unsupported` row naming the shape. A row's id is spelled from its dims (`finalizeTiles()`): the data type and an accumulator off its usual one (`bf16`, `int8`) for the first tile of each, the tile added for any further one (`bf16 32x32x16`); a mixed-sign int8 pair, whose dims are int8's, keeps `jmBaseName()`'s stem (`s8u8`, `u8s8`, `u8u8`). Each tile is timed as its one-mad-a-trip chain on filled tiles and on spread ones (`runJmVariant`'s `SPREAD`), and as sixteen-product blocks (`joint_matrix_block.cpp`) on one accumulator and, where four fit `JM_FOUR_ACC_BYTES_PER_LANE`, on four; the fastest is reported and named in the note |
| `joint_matrix_block.cpp` | `runJmBlock` — one tile as Vulkan coopmat's sixteen-product block (four A × four B tiles a trip) on one accumulator or four, the shapes `runJointMatrix` races against its chain. A file of its own so its kernels build as a device image apart from the chain's, and a driver that cannot build them cannot take the chain's reading down too — see its header comment |
| `joint_matrix_spread.h` | `jmSpread()` — the per-lane refill every joint_matrix kernel runs its A/B tiles through, behind a `spread` kernel argument the host leaves 0, so IGC cannot hold a tile as one value and re-copy it before every DPAS — see its header comment |
| `onemkl.cpp` | `runOnemkl` — oneMKL GEMM peak; fp32/fp64/fp16/bf16/int8 (fp32/fp64/fp16/bf16 flops, int8 ops). Gated by `XPUPEAK_ONEAPI_HAS_ONEMKL`. Each dtype runs in its **own private context + queue + buffers** so one that faults the driver (fp64 → sticky `CL_OUT_OF_RESOURCES`) can't poison the others or the shared `dev.stream`; each reports its own pass/fail. fp16, bf16 and int8 race **forms** — overload × layout (NN, NT, TN, TT): fp16 out vs fp32 out, `gemm_bias` s8×u8 vs `gemm` s8×s8 — on a short probe each, after an untimed warm-up that builds the kernel, and time the fastest over the 5 s budget, naming it in the reading's note. `RowProbe` is each row's answer check (*oneMKL's answers*) |
| `global_bandwidth.cpp` | `runGlobalBandwidth` (fp32 widths `x1`/`x2`/`x4`) |
| `local_bandwidth.cpp` | `runLocalBandwidth` (fp32 widths `x1`/`x2`/`x4` via `local_accessor`) |
| `image_bandwidth.cpp` | `runImageBandwidth` (`rgba32f` via `sycl::image<2>`) |
| `transfer_bandwidth.cpp` | `runTransferBandwidth` (H2D / D2H via `queue.memcpy` on USM-host pinned memory) |
| `kernel_latency.cpp` | `runKernelLatency` (empty kernel submit + `queue.wait_and_throw()`) |

## Identity and description

`oneapiDescribe()` (`oneapi_peak.cpp`) builds each device's
`DeviceDescription` once, for `enumerate()` and the run's `beginDevice()`
alike, so the listing and the result cannot disagree
(`include/common/AGENTS.md` § What a backend describes at `beginDevice()`).

- **Identity** (read by `include/common/hardware_link.h`): its PCI address
  and UUID through Intel's SYCL extensions (`ext_intel_pci_address`,
  `ext_intel_device_info_uuid`) where the device has the aspect.  A CPU
  device is the host CPU.
- **Facts**: its PCI vendor and device ids, the vendor's string, its
  compute units (EUs on an Intel GPU) and clock; for a GPU, whether it is
  integrated (`ext_oneapi_is_integrated_gpu`, where the compiler has the
  extension) and, if discrete, its memory.
- **Software**: `native_api` is the SYCL backend the device is reached
  through (`level_zero`, `opencl`, `cuda`, `hip`, `native_cpu`); `driver` is
  its `driver_version`.
- **Properties**: the sub-group sizes.  The compiler the build used is
  `OneapiPeak::buildSdk()` ("DPC++ 2026.2.1", from `__INTEL_LLVM_COMPILER`)
  -- `build.backends[].sdk`.

## Build

Needs the Intel oneAPI Base Toolkit; source `setvars.sh` first, then:

```console
cmake -S . -B build -DXPUPEAK_ENABLE_ONEAPI=ON -DCMAKE_CXX_COMPILER=icpx
```

Gates:

- `XPUPEAK_ENABLE_ONEAPI` — CMake option (default ON), declared with the IntelSYCL / oneMKL search and the icpx/icx check in `cmake/configure.cmake`, which the root includes. Backend silently no-ops if `IntelSYCL` package is not found or the compiler is not icpx/icx.
- `XPUPEAK_ONEAPI_HAS_ONEMKL` — defined when `MKL::MKL_SYCL` target was found. `onemkl.cpp` records skip rows otherwise.
- `XPUPEAK_ONEAPI_HAS_JOINT_MATRIX` — defined when `<sycl/ext/oneapi/matrix/matrix.hpp>` is available. `joint_matrix.cpp` records skip rows otherwise. The benchmark additionally skips at runtime on devices without XMX (detected via vendor/name heuristic in `oneapi_device.cpp`).

## Gotchas

- **No INT8 dot-product test here, deliberately — do not re-add one.** SYCL
  exposes no DP4a intrinsic. `sycl::ext::oneapi::dot_acc`
  (`sycl_ext_oneapi_dot_accumulate`) is pure portable C++ in the header — a
  union of `char[4]` and four multiply-adds, no `__SYCL_DEVICE_ONLY__`, no
  `__spirv_*`, no inline asm — so whether the dot-product unit is used at all
  is left to IGC pattern-matching. It does not match: the kernel this backend
  used to carry read **1.83 TOPS on an Arc A380 where Vulkan read 16** on the
  same silicon, because each "dot" issued 4 muls + 4 adds + 7 unpack shifts
  instead of one instruction. Spelling it as `dot_acc` changes nothing — both
  compile to byte-identical IR. A number that low under a DP4a label is worse
  than no number, and the OpenCL (`dot_acc_sat`) and Vulkan
  (`dotPacked4x8AccSatEXT`) backends already measure this properly on the same
  device. Reviving it needs a device-specific builtin under
  `__SYCL_DEVICE_ONLY__` (IGC's `__builtin_IB_dp4a_ss`, or `OpSDotAccSat` via a
  `__spirv_` declaration), which is Intel-GPU-only and would leave the CPU path
  on the emulation.

- **Compute kernels must carry a real data-dependency chain** or the SYCL
  compiler hoists loop-invariant work out and reports a fabricated peak. The
  FP/INT MAD kernels alternate `x = fma(y,x,y); y = fma(x,y,x);`. A symptom of
  getting this wrong was the (now removed) INT8 test reporting ~768 TOPS on a
  Xeon CPU (physically impossible). Keep every new compute kernel's output
  dependent on the loop — but the dependency may not cost an extra instruction
  either: an op beside the work is throughput the per-WI budget does not
  credit, and the reading comes out deflated instead. Chain-shape rules live in
  the MAD chain block in `include/common/kernel_constants.h`.
- **Vector-width sweeps keep ops/WI constant** by running `baseIters/W`
  outer iterations for width `W` (the uniform-b shape: `baseIters/(W*D)` trips
  of `D` `MAD_16`s, `D` = 8 for fp32/fp16, 1 at width 16 and for fp64), so the
  same work-constant (`COMPUTE_FP_WORK_PER_WI` etc.) is reported for every
  width and the numbers stay comparable.
- **No `double` inside fp32/fp16 kernels.** A stray `double` (even just for
  computing per-lane seeds) pulls in the `fp64` aspect, so the kernel fails to
  *launch* on devices without fp64 (Intel Arc) with "Required aspect fp64 is not
  supported". The scalar W=1 case constant-folds the double away and survives,
  so the symptom is "scalar works, every vector width fails" — compute seeds in
  the kernel's own element type.
- **Intel XMX needs the `joint_matrix` B operand in `layout::ext_intel_packed`**
  (VNNI). A `row_major` B is rejected at launch on Xe-HPG (Arc/DG2) as an
  unsupported combination. Launch only tile shapes the device's
  `matrix_combinations` table advertises.
- **Whether IGC can see a `joint_matrix` A or B tile as one value changes
  the rate, both ways.** IGC holds a filled tile as uniform, in a few
  registers, and copies it out to full width before every DPAS that reads
  it. Where the tiles fit the registers that costs issue slots, so the
  blocks run their tiles through `jmSpread()` behind a `spread` argument
  (`joint_matrix_spread.h`), as Vulkan's coopmat shaders do. Where they do
  not fit, the compact uniform tile is what keeps the kernel out of spills,
  so the chain is raced both ways (`runJmVariant`). A new joint_matrix
  kernel picks one of the two on the same grounds, with `spread` reaching
  it as a function parameter, never a constant.
- **A work-group is not one sub-group on Intel**, so per-sub-group ops
  accounting cannot assume it is. On a `joint_matrix` kernel
  `reqd_sub_group_size` cannot pin it (IGC internal compiler error on DG2, whose
  DPAS is SIMD8), and IGC may compile a 32-wide work-group as four SIMD8
  sub-groups, each running the whole chain. `joint_matrix.cpp` measures the
  real count in-kernel and reports it back — read `JM_SG_COUNT_NOTE` there
  before writing another sub-group-collective test. Plain vector kernels do
  pin 16 (the compute twins below).

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  oneAPI specifics:

- No descriptor struct: the description is the 5th field of the braced
  `TestSpec` at each `beginTest()` call site, with `shape` and `axis` the two
  after it.
- The width note comes off the **template parameter**, not a call site:
  `runFpWidth<…,W>` / `runIntWidth<…,W>` call `oneapiWidthNote(W)` once inside
  the function.  The helper lives in `oneapi_peak.h`.
- `joint_matrix.cpp`: `jmNote()` composes each row's note from its dtype pair
  and tile shape, so a row documents the shape it actually ran.  All of them
  land in ONE test (`matrix-compute@joint_matrix`); integer rows carry their own `ops` unit.  The readings are discovered from what the device
  advertises, so the set of them is itself a description of the hardware.
- `onemkl.cpp` writes a row's text in `rowOpts()`, on every emit and skip,
  likewise into one `gemm@oneMKL`: it names the operands, and what it says of
  the accumulator comes from the row's check alone, so a skipped row names
  none.

## oneMKL's answers

oneMKL picks the kernel, so a GEMM row's data type is checked against its
product (`include/common/arith_proof.h`).  Once a dtype's fastest form is
timed, `checkAnswer()` runs it once on the probe's operands, at the row's own
size, in its own layout and private context, and reads the product back.

| row | question | if the answer says otherwise |
|---|---|---|
| `fp32`, `fp64` | were the operands held at that width | skipped as Unsupported |
| `int8` | is it the exact integer sum | the next fastest form; none left, skipped as Unsupported. A check that could not be made skips it too |
| `fp16`, `bf16` | what were the products added up in | `acc` and the text name what it shows |

- The check comes after the timing, so one that faults the context costs a
  float row nothing: it is published as asked for, and the run's log says why
  its total is unknown.
- A CPU device is the host CPU, so one without fp16 or bf16 arithmetic
  (`cpuLacksArithmetic()`) has no row for it: oneMKL multiplies it in a wider
  type there.
- An x86 int8 kernel without VNNI saturates on full-range values.  One that is
  exact on 7-bit values is integer arithmetic all the same: its row stays and
  says so.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  oneAPI specifics:

- Vector tests carry their data type on the test's `TestSpec` and `width`
  per reading, off the template parameter in `runFpWidth` / `runIntWidth`
  beside the note.  `integer-compute`'s `x8` and `x16` are widths of
  int32; `bfloat16-compute` is `{dtype: bf16, acc: fp32}`.
- `matrix-compute@joint_matrix`: `jmDims()` reads a row's dims off the combination it ran:
  A's type as `dtype`, B's as `weights` where the two differ, the
  accumulator as `acc` where it is not the usual one, and the shape as
  `tile`.  An 8-bit integer pair is `int8` whatever its signs (`s8u8`,
  `u8s8` and `u8u8` rows included, and their s32 or u32 accumulator), as
  oneMKL's s8 x u8 form and every CPU's VPDPBUSD are.  The race's winner is its `form` (`chain_filled`,
  `chain_spread`, `blocks_1acc`, `blocks_4acc`).
- `gemm@oneMKL` is `impl` onemkl.  Where a dtype races forms, the winner is
  its `form`, `GemmForm::form`, made beside the name in `layouts()`
  (`fp16_out_tn`, `gemm_bias_s8u8_tn`).
- Bandwidth and latency as the other GPU backends: global `{op: read}`,
  image `pixel_format: rgba32f`, transfer `{memory: pinned}` and
  `direction`, latency `op`.
- `revision` is 2 where a test's method changed, in a release after the test
  first shipped (its history before a 3.0 rename included), in a way that
  moved its numbers; the reason is beside the line that sets it.  1
  otherwise.  The Vulkan and OpenCL backends count the same way.

## Chain shapes

`runFpWidth` and `runIntWidth` each submit two kernels -- the squaring chain
and a second shape -- and report the faster.  Float families use an affine
chain, integer families a rotating one, because an integer affine recurrence
folds legally and one compiler in the fleet folds it.  The float families
(and mp, bf16) race a third kernel too: the affine chain with a uniform `b`,
128 deep for fp32/fp16, which is what Alchemist's register banks and these
rolled loops want but which loses to the second shape on Intel's CPU runtime
at widths 2-4 -- so it races instead of replacing it.  Where the device offers
a sub-group of 16 they race a fourth: the affine chain with a per-lane `b`,
pinned to 16 (`reqd_sub_group_size`), as Vulkan and OpenCL time theirs at two
sub-group widths; across a family's vector widths that race is a
`xpupeak::FormRace` that drops only a clear loser (`compute_float.cpp`).  This
backend runs on Intel GPUs, where the squaring chain alone reports half rate
on Alchemist.
Each shape needs its own SYCL kernel-name type.  Why: the MAD chain block in
`include/common/kernel_constants.h`.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate file + update `CMakeLists.txt` + this file.
- If you add a new device-capability gate → populate it in `oneapi_device.cpp::init()` and document it under `oneapi_device_info_t`.
- If you change the `OneapiPeak` interface → update `oneapi_peak.h`.
