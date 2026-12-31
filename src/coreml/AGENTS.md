# src/coreml — Core ML backend

`CoreMLPeak`, built as `peak_coreml` on macOS and iOS.  Core ML is the only
framework that reaches the Apple Neural Engine.  Each of its compute devices
(Neural Engine, GPU, CPU) is one device.

Read `include/common/ml/AGENTS.md` first: the rules it shares with ONNX
Runtime and LiteRT.  This file is how Core ML differs.

## Key Files

| File | Purpose |
|------|---------|
| `coreml_peak.h` | Every declaration: `CoreMLPeak`, `coreml_device_info_t`, `coremlDevices()` |
| `coreml_peak.mm` | `runAll()`, `enumerate()`, `coremlDescribe()`, the newest model spec this OS takes |
| `coreml_session.{h,mm}` | `CoremlSession`: a model written, compiled, loaded, its compute plan read, its predictions timed.  The header is plain C++, so the tests are `.cpp` |
| `coreml_internal.h` | Objective-C helpers of the `.mm` files.  Never included from a `.cpp` |
| `coreml_model.{h,cpp}` | `CoremlProgram`, which writes ML Programs; the weight formats, `coremlWeightDims()`, and every model recipe |
| `coreml_bench.h` | `coremlMeasure()`, `coremlHeldBytes()`, `CoremlLayoutRace`, and the reasons a row is refused with |
| `proof.cpp` | What a unit's answer shows of its arithmetic |
| `gemm.cpp`, `conv.cpp`, `block.cpp`, `numeric_error.cpp`, `memory_bandwidth.cpp`, `transfer.cpp`, `dispatch_latency.cpp` | One test each.  `numeric_error.cpp` also has the answer check |
| `cmake/configure.cmake` | The option |

## Identity and description

By `coremlDescribe()`.  The Neural Engine is the SoC's NPU, with its core
count.  The GPU is the `MTLDevice` Core ML names, linked to Metal's by its
registry ID.  The CPU is the host.  `software.accelerator` is `neural_engine`,
`gpu` or `cpu`, and there is no driver.  The one property is the newest model
spec this OS takes, which decides the data types a model may use.

## Writing a model

- **Every parameter of an operation is a `const` operation bound by name**,
  axes and dtype strings included (`CoremlProgram::op`).
- **Compressed weights are written two ways**: the iOS 16 and 17 operations
  carry their parameters as attributes, the iOS 18 ones as inputs.
- **Inputs and outputs are fp16, fp32 or int32**, nothing narrower.
- **A model declares the lowest spec it needs**, never the OS's newest
  (`coremlSpecNeeded()`).
- **Compiling is synchronous and inside `@try`**: Core ML's parser raises an
  Objective-C exception on a model it cannot read.

## Where it ran

Core ML never refuses a model a unit cannot take: it moves the work to the CPU
in silence.  `MLComputePlan` says so for each operation, and an OS without it
does not run this backend.

- **A session passes `onDevice()`** when what its plan puts elsewhere is under
  `kCoremlOffDeviceShare` of the estimated cost.  The ONNX backend applies the
  same rule to its Core ML provider.
- **A refusal says which of two things it is** (`coremlOffDeviceReason()`): the
  unit cannot run the operation, or the planner found it too small to send.
- **The planner's size limit shapes three tests**, each explained in its own
  file.  Launch latency climbs to the smallest work the unit is sent.
  Transfer is the difference between three spellings of one matmul.  Memory
  bandwidth climbs past a refusal at its first rungs.

## Weight formats

A graph multiplies in fp16 or fp32.  Every narrow format is storage, unpacked
by a `constexpr_*` operation before a float multiply, except `int8_qdq`, whose
quantize and dequantize pair a unit may take as one int8 multiply.

| row | stored as | needs |
|---|---|---|
| `fp16`, `fp32` | plain | spec 8 |
| `bf16` | a bfloat16 constant | tried, so that the refusal is Core ML's own |
| `int8_weight` | int8, one scale per output column | spec 8 |
| `int4_weight`, `quant: block` | int4, one scale per 32 values | spec 9 (macOS 15, iOS 18) |
| `int4_weight`, `quant: lut` | indices into a table of 16 | spec 9 |
| `int8_qdq` | int8 weights and activations | spec 8 |

- **A matmul's weight is raced in both layouts** (`CoremlLayoutRace`): as it
  multiplies, and transposed, as a converted model stores it.  Which is faster
  depends on the unit, the format and the shape.  Two graphs have one layout:
  a convolution, and the transfer matmul, whose own time cancels.
- **`int4_weight`'s two encodings are one format**, raced, with `quant` naming
  the winner.
- **A layout can change the kernel**, so each one's answer and arithmetic are
  checked by themselves.
- **The block's fp16 attention has two spellings**, Core ML's fused operation
  and the explicit one, raced.  `decodeFence` withholds a form that macOS 27
  crashes on (`NOTES.md`).
- **`acc` is never asked for**, only read from the answer.
- **A probe stays at a depth of 8192 or under.**  `proof.cpp` says why, and why
  the integer probe has one depth.

## What it leaves on disk

- `purgeCoreMLCompileCache()` runs as each session ends and before the first,
  since Core ML's own cache never empties.
- A session checks the disk's free space against the model's size first.
- The model package is deleted once compiled, and one left by a dead process is
  swept at the next start.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- A weight format → `CoremlWeight` and `coremlEmitWeight` with its
  `dequantized` values, then `coremlWeightBytes`, `coremlSpecForWeight`,
  `coremlWeightLabel`, `coremlWeightDims`, `cancelSpecFor` (`proof.cpp`), and a
  row in `numeric_error.cpp` and in `gemm.cpp` (an arithmetic type) or
  `block.cpp` (a stored one).
- A graph whose matmul is what the row reports → race its layouts.
- An Objective-C helper → `coreml_internal.h`.
