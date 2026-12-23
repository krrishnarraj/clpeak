# src/coreml — Core ML Backend Implementation

`CoreMLPeak` class implementation: benchmarks run through Apple's Core ML
framework on each of its compute devices.  Built as `peak_coreml` static
library, Apple only (macOS and iOS; the simulator has no Neural Engine).

This backend exists to reach the **Apple Neural Engine** without ONNX
Runtime.  The ANE has no public compute API of any kind -- no ISA, no kernel
language, no dispatch call -- and Core ML is the only framework that reaches
it.  The ONNX backend's CoreML execution provider wraps the same framework;
this backend also expresses Core ML's own compressed weight formats and runs
on a phone without ONNX Runtime.  Each Core ML compute device (Neural Engine,
GPU, CPU) is one device, so one machine gets the same micro-graphs on all
three side by side.

The rules this backend shares with the ONNX Runtime and LiteRT backends --
the measurement shape, ladder bounds (on the GPU one prediction is held to
`--max-time-ml-gpu`), memory gates, the placement guard, the read-back, the
answer check, decode bytes, races, statuses -- are `include/common/AGENTS.md`
§ ML runtimes.  This file says how Core ML differs; the reasons, and what was
measured, sit in comments beside the code.

## Quick Lookups

- Looking for the main class (`CoreMLPeak` ctor, `runAll`, device enumeration)? → `coreml_peak.mm`
- Looking for how a model is written, compiled, loaded, and its plan read? → `coreml_session.mm` (+ `coreml_session.h`, the C++ surface the tests use)
- Looking for how ML Program models are emitted without coremltools? → `coreml_model.cpp` + `coreml_model.h`
- Looking for the weight formats and the shared projection recipe? → `coremlEmitWeight` / `coremlEmitProjection` in `coreml_model.cpp`
- Looking for the measurement shape every test follows? → `coreml_bench.h`
- Looking for the matmul ladder? → `gemm.cpp`; the accuracy rows? → `numeric_error.cpp`
- Looking for why a unit has no `int8_qdq` or fp16 rate, or where an fp16 row's `acc` comes from? → `proof.cpp`, and *The arithmetic is proven* below
- Looking for the transformer block (prefill / decode)? → `block.cpp`
- Looking for why the dispatch, transfer and memory-bandwidth tests are shaped unlike the ONNX ones? → *The planner shapes three tests* below, and each file's header
- Looking for the fault Core ML crashes on, and its fence? → `NOTES.md` § Core ML backend

## Key Files

| File | Purpose |
|------|---------|
| `coreml_peak.h` | The backend's declarations: `CoreMLPeak`, `coreml_device_info_t`, `coremlDevices()`, `coremlSpecVersion()`, `coremlOsMajorVersion()`. The public entry header, `include/coreml/coreml_backend.h`, declares only `coremlBackend()` |
| `coreml_peak.mm` | `CoreMLPeak`: `applyOptions()` (takes `--max-time-ml-gpu`), `runAll()`, `enumerate()`; `coremlDevices()` from `MLAllComputeDevices()`; `coremlSpecVersion()` (the newest model spec this OS accepts), `coremlOsMajorVersion()`; `coremlDescribe()`, each device's description; `coremlBackend()`, the registry's entry |
| `coreml_session.{h,mm}` | `CoremlSession`: writes the `.mlpackage`, compiles it (synchronously, inside `@try`), loads it for the device's `MLModelConfiguration`, loads its `MLComputePlan`, binds inputs to session-owned buffers, times predictions.  `onDevice()` / `offDevice()` / `offDeviceCapable()` are the placement guard |
| `coreml_internal.h` | ObjC helpers shared by the `.mm` files (`coremlKindOf`, `coremlConfigurationFor`); never included from a `.cpp` |
| `coreml_model.{h,cpp}` | `CoremlProgram` — emits `Model.proto` wrapping a `MILSpec.Program` plus the MIL storage-format weight blob; the weight formats (`CoremlWeight`), the projection recipe, `coremlWeightDims()`, and every model recipe (`coremlMatMulChainModel`, `coremlBlockModel`, the probes' `coremlProofMatMulModel` / `coremlProofConvModel`, …); `coremlFloatScalar()` (the formats themselves are `include/common/float_formats.h`) |
| `coreml_bench.h` | `coremlMeasure()` (warmup / probe / timed), `coremlBindScalar()`, `coremlOffDeviceReason()`, `coremlNonFiniteReason()`, `CoremlLayoutRace`, `coremlHeldBytes()`, `coremlWeightOnly()` |
| `gemm.cpp` | `runGemm` (`--gemm`) — `gemm`: the sixteen-layer chain per arithmetic type over a doubling width ladder; fp16, fp32, bf16 in flops, int8_qdq in ops |
| `numeric_error.cpp` | `runNumericError` (`--numeric-error`) — relative RMS error vs a double-precision host reference (Accelerate `cblas_dgemm`), in ppm: one row per gemm type and per block weight format (`int8_weight`, `int4_weight`, its blocked and table forms raced); the answer checks behind every rate row (`CoreMLPeak::answerCheck` / `wrongAnswer`) |
| `proof.cpp` | What a unit's answer shows of its arithmetic, by the probes of `include/common/arith_proof.h`: `CoreMLPeak::proof()` (exact integer arithmetic, per format and weight layout), `unprovenAnswer()` (why an int8 or 16-bit float rate row is skipped), `runningTotal()` / `convRunningTotal()` (the type the products of fp16 activations are added up in), `weightOnlyKernel()` (whether a weight-only kernel multiplied integers) |
| `conv.cpp` | `runConv` (`--convolution`) — one row per type (fp16, fp32): the 3×3 at stride 2 races the 1×1 at 256 channels, swept over feature-map size |
| `block.cpp` | `runBlock` (`--transformer-block`) — the shared decoder block, one row per format: `transformer-block.prefill` at 512 tokens (flops, `ops` for int8_qdq, whose projections have to be proven), `transformer-block.decode` at 2048 of context (bps); fp16's attention and int4's two encodings raced as spellings; `decodeFence` |
| `memory_bandwidth.cpp` | `runMemoryBandwidth` (`--global-memory-bandwidth`) — `read`: a GEMV against a resident fp16 weight on `ml_stream.h`'s plateau ladder, the two matmul layouts racing a 1x1 convolution |
| `transfer.cpp` | `runTransferBandwidth` (`--transfer-bandwidth`) — h2d / d2h / round trip as differences between three spellings of one matmul |
| `dispatch_latency.cpp` | `runDispatchLatency` (`--kernel-launch-latency`) — `roundtrip`: the smallest multiply and the smallest matmul the planner sends to the unit, raced |

## Identity and description

Each compute device is described once, by `coremlDescribe()` in
`coreml_peak.mm`, called by both `enumerate()` and `runAll()`'s
`beginDevice()` (include/common/AGENTS.md § What a backend describes at
`beginDevice()`).  The Neural Engine is the SoC's NPU (its core count a
fact), the GPU the `MTLDevice` Core ML names, by its registry ID
(`coreml_device_info_t::gpuRegistryId`), which links it to the Metal
backend's view and whose Metal name it has, and the CPU the host, named
plainly `CPU`.  `software.accelerator` is
`neural_engine`, `gpu` or `cpu`; there is no driver, since the OS is Core
ML's and `system.os` holds its release.  The one property is the newest
model spec this OS accepts (`coremlSpecVersion()`), which decides which
operations -- and so which data types -- a model may use.

## Models are protobuf bytes, not built with coremltools

`coreml_model.cpp` writes the ML Program wire format by hand, as
`src/onnx/onnx_model.cpp` writes ONNX, checked against the coremltools
sources (`mlmodel/format/MIL.proto`, `converters/mil/backend/mil/load.py`,
`MILBlob/Blob/StorageFormat.hpp`).  `coreml_session.mm` writes the package
under `NSTemporaryDirectory()`.  The rules a new recipe keeps:

- **Every parameter of a generic op is a `const` operation bound by name**,
  `axes`, `transpose_x` and the dtype string of `quantize` included
  (`CoremlProgram::op`).
- **Compressed-weight ops are serialized two ways**: the iOS 16/17 ops carry
  their parameters as attributes, the iOS 18 ones as Value-bound inputs.
- **Model I/O is fp16, fp32 or int32**: nothing narrower crosses the
  boundary.
- **Declare the lowest specification version the model needs, never the
  OS's newest** (`coremlSpecNeeded()`; `coreml_model.h` says why).  The opset
  name is the spec version minus one (`coremlOpsetName()`).

## The compute plan is the guard

Core ML never refuses a model for lack of a kernel on the unit asked for:
there is no Neural-Engine-only configuration, and an operation a unit cannot
take moves to the CPU without a word.  `MLComputePlan` (macOS 14.4 / iOS
17.4) says so per operation, and the backend declines to run on an OS
without it.  Every session reads its plan, and `onDevice()` passes when the
operations placed off its device carry under `kCoremlOffDeviceShare` of the
plan's estimated cost.

- **Two things put an operation elsewhere, and the reason tells them apart**
  (`coremlOffDeviceReason()`): the unit cannot run it in this form, or the
  planner judged it too small to send (`offDeviceCapable()`).  Both are
  `Unsupported` -- no configuration can force a unit.
- **A plan costed at zero everywhere is judged by count, not weight**
  (`CoremlSession::create`).  The ONNX backend reads the same plan through
  its provider (`src/onnx/onnx_coreml_plan.h`) and applies the same rule.

## The read-back and the answer check

Both are the shared rules: `coremlNonFiniteReason()` reads the reduced row,
and `CoreMLPeak::answerCheck` / `wrongAnswer` check the answer against a
double-precision host reference built from the exact scale-times-code values
(`dequantizedTo`, `coreml_model.cpp`).  What differs:

- **Each weight layout is checked on its own**, since a layout can change the
  kernel: the check builds and times both, the accuracy row reads the faster
  of those that answer right, and a wrong layout leaves the gemm and block
  races.  `int4_weight`'s accuracy row races its blocked form against its
  table (`FormRace::pick` on the read layouts' timing) and names the winner
  in `quant`.
- **The convolution rows' product is `coremlPlainConv1x1Model`.**
- **A check that could not be measured** includes a format the OS lacks and
  a session sent to another unit.

## The arithmetic is proven

Core ML names no kernel, and its plan says where a graph ran, never in what
arithmetic.  So the gemm, convolution and transformer-block rows ask the
unit for an answer that tells (`proof.cpp`), once per device, format and
form, where they ask `wrongAnswer()` and before the first timed point:

- **gemm has an `int8_qdq` row only where its answer is exact int8
  arithmetic** (`unprovenAnswer()`).  A layout that fails leaves the race;
  with neither left the row is `Unsupported`, and so is one whose probe could
  not be built, or ran on another unit.  Its accuracy row stays.  On an M1
  Pro the Neural Engine passes, and the GPU and the CPU do not.
- **fp16 and bf16 have no rate row on a host CPU without that arithmetic**
  (`xpupeak::cpuLacksArithmetic()`): an Intel Mac's, whose fp16 `matmul`
  multiplies in a wider type.  A format Core ML refuses keeps its refusal as
  the reason, which is bf16's on every unit.
- **An fp16 row takes `acc` from its running total** (`runningTotal()`, per
  weight layout; `convRunningTotal()`, per convolution shape), which is
  16-bit on an M1 Pro's CPU and wider on its GPU and Neural Engine.  Its
  text claims the operands and the total (`xpupeak::totalClause()`), never
  the width of the multiply.  A total that could not be read publishes the
  row and says so.
- **The block's prompt follows the same rules**: `int8_qdq` only in a weight
  layout proven exact, and `Unsupported` with neither; fp16 and bf16 not on a
  host CPU without them.  Its fp16 prompt takes `acc` as gemm's row does.
- **A weight-only prompt and its accuracy row say what the kernel did**
  (`weightOnlyKernel()`, `xpupeak::nameWeightOnly()`): ops if a check product
  came back as integers, else flops, with the `acc` of their own graph in the
  layout they ran -- an M1 Pro's CPU adds `int8_weight` up in 16 bits, and
  blocked `int4_weight` in 16 or more by the layout it is stored in.  No
  Apple unit has multiplied one in integers.
- **A token row makes no claim of arithmetic**: it counts the bytes its
  format stores, is worded for that (`Variant::stored`), and is measured
  whether or not the prompt stands.
- **A probe is the row's own graph over other operands**
  (`coremlProofMatMulModel`, `coremlProofConvModel`), so a change to a
  timed operator is made to the probe's.  Its depth stays at 8192 or under:
  a deeper 1x1 convolution hung inside the OS.

## Every weight is raced in both layouts

`coremlEmitWeight` stores a weight matrix as `[in, out]`, the way it
multiplies, or as `[out, in]` read with `transpose_y`, the layout a
converted Linear layer carries.  Which one a unit runs faster depends on the
unit, the format and the shape, so no test fixes one: the gemm chain races
the two at every width, the block at every point (its prompt and its cache
separately), and the accuracy matmul times both.  Each row reports the
faster and names its layout.  `CoremlLayoutRace` (`coreml_bench.h`) has the
cases, and `xpupeak::FormRace` the rule that closes a race.

## The compile cache is purged, and free space is checked

- **`xpupeak::purgeCoreMLCompileCache()`** (`include/common/coreml_cache.h`,
  which says why) runs from every `CoremlSession`'s destructor and before
  the first session of `runAll()`, which clears what a crashed run or the
  ONNX backend left.
- **`CoremlSession::create` checks real free space** (`statvfs`) against six
  times the model plus a gigabyte, and refuses the session with the numbers.
- **The package is deleted once the compiler has copied it**, and packages
  left by dead processes (`xpupeak-coreml-<pid>-*`) are swept before the
  first session (`sweepStalePackages()`).

## The planner shapes three tests

Core ML's planner keeps small work on the CPU whatever unit was asked for,
so the ONNX shapes of these tests would measure the CPU under the Neural
Engine's name.  Each file's header has the design:

- **`kernel-launch-latency`** climbs a ladder of sizes per workload to the
  smallest the planner sends to the unit, and races the two workloads'
  results; the trivial graph is salted so the compile cache cannot answer.
- **`transfer-bandwidth`** builds one matmul three ways -- input resident,
  input handed in, whole result handed back -- and reports the differences.
- **`global-memory-bandwidth`** climbs past a planner refusal at its first
  rungs (`ml_stream.h`'s refusal climb): the GPU's planner takes a matmul
  at 256 MB that it kept on the CPU at 64 and 128.

## Weight formats

A graph's `matmul` is fp16 or fp32 and nothing else.  Every narrow format
is storage, decompressed into a float multiply by a `constexpr_*` op --
except `int8_qdq`, whose `quantize` / `dequantize` pair a unit may take as
one int8 multiply, which its answer has to prove (above).  So
the narrow rows report flops and only `int8_qdq` reports ops -- a block
weight-only row would turn to ops only if its answer were integer
arithmetic's (above).  An ops row of the block counts its projections alone
(`projectionFlops()`), as attention stays in floating point.

| label | stored as | decompression | needs |
|---|---|---|---|
| `fp16` / `fp32` | plain | — | spec 8 |
| `bf16` | bfloat16 constant | none exists | attempted; no operation takes it |
| `int8_weight` | int8, one fp scale per output column | `constexpr_affine_dequantize` | spec 8 |
| `int4_weight`, `quant: block` | int4, one fp scale per 32 along K | `constexpr_blockwise_shift_scale` | spec 9 (macOS 15 / iOS 18) |
| `int4_weight`, `quant: lut` | 4-bit indices into one 16-entry table | `constexpr_lut_to_dense` | spec 9 |
| `int8_qdq` | int8 weights, int8 activations | `quantize` / `dequantize` + affine weights | spec 8 |

The two `int4_weight` encodings store the same sixteen levels and differ
only in how a level is found, so they are spellings of one format: every
test that reports it races them, and `quant` names the winner (the Neural
Engine takes only the table).  `bf16` is attempted so the refusal is Core
ML's own sentence.  The compile is synchronous and inside `@try`
(`coreml_session.mm`), since Core ML's parser raises an Objective-C
exception on a model it cannot read.

The block's fp16 attention has two spellings, raced: Core ML's fused
`scaled_dot_product_attention` where the OS has it (spec 9), as a
converted model carries, and the explicit form over a key cache stored
already transposed, the ONNX backend's (`coreml_model.cpp` says why the
layout matters); the other formats use the fused op.  A spelling the
prompt refused is not asked at decode, and a point the planner declined
for its size, or whose build was capped (`Point::capped`), stands as that
point's row.  macOS 27 crashes compiling the
decode form for the GPU and CPU units: `decodeFence`, and `NOTES.md` §
Core ML backend.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  Core ML specifics:

- **`coremlWeightDims()`** (`coreml_model.cpp`, beside
  `coremlWeightLabel()`) is every weight format's dims, so gemm, numeric
  error and the block cannot drift apart: `int8_weight` is `{dtype: fp16,
  weights: int8, quant: channel}`, `int4_weight` `{fp16, int4, block}` or
  `{fp16, int4, lut}` (`quant` is variant, so the two encodings share a
  key), `int8_qdq` `{dtype: int8, quant: qdq}`.
- **`acc`** is what the unit's answer shows (*The arithmetic is proven*), on
  the fp16 rows of gemm, convolution, the block's prompt and numeric error,
  and the weight-only rows of the last two: `fp16 acc_fp16` where the total
  is kept in 16 bits.  Nothing here asks for one
  (`coremlConfigurationFor()` leaves `allowLowPrecisionAccumulationOnGPU`
  off).
- **gemm** adds `problem_size`, the layer width it peaked at; the layout
  race's winner stays in the description.
- **conv**: `dtype`, and `form` -- `conv3x3s2` or `conv1x1`, the shape that
  won (the file's own `DType` is the table row: qualify `xpupeak::DType`).
- **The block**: the format's dims, `phase`, `context` (512, the prompt's
  tokens, or 2048, the cache's) and `form` -- `sdpa` for the fused op,
  `explicit` where attention is spelled out (`pointDims`); the row id is the
  format's word alone, and the winning layout and spelling are in the
  description.
- **The rest**: memory `{op: read, form}` (the form names the width, the
  operator and the layout, `fp16 matmul [out, in]`), transfer `direction`,
  dispatch `{op: roundtrip, form: trivial_op | small_matmul}`, with the
  `problem_size` the planner first sent the unit when the matmul won.
- **`revision`**: 4 for `gemm` and 3 for `convolution` (a cheap size does not
  end the climb, 4.0.0; gemm's 3 was subnormals kept, 4.0.0, and 2 the chain
  and the layout race, 3.0.1; convolution's 2 was the 3x3 at stride 2), 3 for
  `numeric-error` (subnormals kept, 4.0.0; 2 was the layout race, 3.0.1) and
  for `transformer-block.prefill` (ops rows count the projections alone,
  4.0.0; 2 was the prompt through a seed), 2 for
  `transformer-block.decode` (the layout race) and
  `global-memory-bandwidth` (one reduction depth at every rung, 4.0.0), 1
  elsewhere, with the reason beside each line.

## When You Change This Directory

- Adding a benchmark → new `.cpp` here, entry in `CMakeLists.txt`, a call in
  `runAll()` gated by `admit()` on a `Benchmark` value, and a row in Key
  Files.  Reuse an existing value when the measurement already has a name on
  another backend (`include/common/benchmark_enums.h`); a new one needs its
  row in `kFamilies` (`src/common/vocabulary.cpp`: flag, title, category,
  defaults) -- named for what it measures, never for Core ML -- and its help
  line in `src/common/options.cpp`.
- Adding a weight format → `CoremlWeight` + `coremlEmitWeight` (+ its
  `dequantized` values, which the accuracy reference depends on),
  `coremlWeightBytes`, `coremlSpecForWeight`, `coremlWeightLabel`,
  `coremlWeightDims`, `cancelSpecFor` (`proof.cpp`) for its codes, and a
  variant row in `numeric_error.cpp` and, for an arithmetic type,
  `gemm.cpp`, or, for a stored width, `block.cpp`.
- Adding a model that multiplies by weight matrices → race their layouts
  (`CoremlLayoutRace`) rather than picking one.
- Adding an ObjC helper → declare in `coreml_internal.h`; keep
  `coreml_session.h` free of Objective-C so the tests stay `.cpp`.
- The `.mm` files build with `-fobjc-arc`; the compile call stays
  synchronous and inside `@try`.
