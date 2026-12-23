# src/litert — LiteRT backend

`LitertPeak`, built as `peak_litert`.  LiteRT (once TensorFlow Lite) is the one
API over Android's NPUs: Qualcomm, MediaTek, Google Tensor, Samsung.  It also
carries a GPU accelerator (OpenCL on Android, Metal on Apple, WebGPU on Linux
and Windows) and a CPU one.  Each accelerator is one device.

Read `include/common/ml/AGENTS.md` first: the rules it shares with ONNX
Runtime and Core ML.  This file is how LiteRT differs.  The reasons, and what
was measured, are in comments beside the code.

## Quick Lookups

- An accelerator is missing? → `litertUsableDevices()` in `litert_peak.cpp`,
  whose reason the listing shows
- What a format is on one accelerator? → `litertPlanFor()` in
  `litert_model.cpp`
- An accelerator crashes on a graph? → *Fences*, and `NOTES.md`
- An NPU's performance mode? → its vendor's payload in `litert_session.cpp`
- No row of a data type, or an `acc` that surprises? → `proof.cpp`

## Key Files

| File | Purpose |
|------|---------|
| `litert_peak.h` | Every declaration: `LitertPeak`, `LitertAccel`, `LitertForm`, `litert_device_info_t` |
| `litert_peak.cpp` | `runAll()`, `enumerate()`, `litertDescribe()`, the probe of each accelerator, the NPU vendors |
| `litert_runtime.{h,cpp}` | Finding and loading the library, its entry points (one X-macro list) and its ABI |
| `litert_session.{h,cpp}` | `LitertSession`: environment, options, compile, buffers, run and wait, the placement guard, the profiler, the runtime's log |
| `tflite_model.{h,cpp}` | The `.tflite` writer |
| `litert_model.{h,cpp}` | `LitertFormat`, `litertPlanFor()`, `litertFormatDims()`, and every model recipe |
| `litert_bench.h` | `litertMeasure()`, `litertHeldBytes()`, the statuses, the kernel a row names |
| `proof.cpp` | What an accelerator's answer shows of its arithmetic |
| `gemm.cpp`, `conv.cpp`, `block.cpp`, `numeric_error.cpp`, `memory_bandwidth.cpp`, `transfer.cpp`, `dispatch_latency.cpp` | One test each.  `numeric_error.cpp` also has the answer check |
| `cmake/configure.cmake` | The option |

`include/litert/litert_backend.h` also declares the setters the app's settings
call.

## Identity and description

By `litertDescribe()`.  The C API names no adapter, so a device is what its
accelerator is for.

- **Identity**: the NPU is the SoC's, a GPU on Android the SoC's, and the CPU
  the host.  Elsewhere the WebGPU accelerator logs the adapter it chose, which
  the probe reads.  Where several GPUs fit, on Windows, the memory it took says
  which.
- **Name**: the adapter's, the NPU's unit name, or the plain word.
- **Software**: `accelerator`, and a GPU's API as `native_api`, which the
  WebGPU fences key on.  LiteRT reports no driver and no version.
- **Properties**: the library's C API version, and an NPU's SoC model.

## The runtime

- **It is loaded, never linked**, and never closed, on every OS.  Each entry
  point is found by name.  One every path needs is REQUIRED in the list of
  `litert_runtime.h`; any other is OPTIONAL, and its callers check it.
- **One library per process**, by the rule of `src/onnx/AGENTS.md` (*One
  runtime setup per process*).  The NPU directory may change between runs.
- **LiteRT looks for its accelerators and NPU libraries beside itself**, or
  where `--litert-npu-dir` says.
- **The ABI is the library's own**, not the vendored headers' (`abiVersion`,
  `abi11`), and the fences key on it.

## Sessions

- **Options are payloads this backend writes** (`addOpaque()`), since the
  library exports no builder for them.  A name the runtime does not know is
  ignored in silence, so a new version is checked against
  `litert/c/options/*.cc` at its tag.
- **An environment holds one accelerator**, and is torn down once that device's
  tests are done, with its memory and its file descriptors.
- **A session asks for its own accelerator alone**, so the guard
  (`LiteRtCompiledModelIsFullyAccelerated`) sees a partial delegation.  The
  delegation metrics word a refusal and never decide one.
- **Every timed batch waits for the accelerator** (`LitertSession::sync()`),
  because a run returns once the work is submitted.
- **A profile is taken in a session of its own**, never in a timed one.
- **What the runtime says becomes the row's reason.**  Its log comes through a
  sink and TFLite's through stderr, so creation and a session's first run are
  captured, and later ones are not.
- **A lost WebGPU device returns success from runs that compute nothing.**
  `runAll()` watches the log for the words that announce it, and ends that
  device's tests.

## Formats and forms

`LitertFormat` is what a shipped model is, and `litertPlanFor()` how one
accelerator runs it.  Ids are the other ML backends', and `int16x8` is this
one's own.

- **A GPU computes an fp32 graph in fp16 unless told otherwise.**  `fp32`,
  `fp16` and `fp16_acc32` are its three policies over fp32 graphs.
  `fp16_acc32` writes no row where its answers match `fp16`'s.
- **A form is one way to run a format** (`LitertForm`), raced by
  `xpupeak::MultiFormRace`: int8 layers as FULLY_CONNECTED or 1x1 CONV_2D, a
  GPU's 8-bit kernels allowed or not, its two graph pipelines, and the block's
  attention spelled out or as the composite converters ship.
- **Each form's answer and arithmetic are checked by themselves**, because each
  can change the kernel.  A wrong one leaves the race.
- **An integer graph's inputs and outputs are integers where the accelerator
  answers right with them**, else fp32 quantized inside the graph
  (`LitertPeak::resolveIo`).
- **The answer check marks the output first**, so an answer never written is
  told from a wrong one.
- **A row names the kernel that ran**, and nothing rests on the name.

## Writing a model

- **Every activation has a leading batch dimension of one**, and the graph takes
  the runtime scalar.
- **Full-integer layers carry the int32 zero bias** a converted model has, and
  an NPU's float layers a zero bias of their type.
- **A GPU's large float constants are stored as fp16** where its policy is fp16.
- **Weights are written straight into the model's bytes**, which the session
  owns and LiteRT reads in place.

## Fences

A graph that ends the process is withheld in `litertPlanFor()`,
`gpuOptions()` in `litert_session.cpp`, `litertUsableDevices()`, or `block.cpp`'s
`decodeFence` and `variantFence`, with the fault in the row's reason.
`NOTES.md` lists each and the ABI it applies to.  Run a new format or
accelerator under guard malloc (`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib`)
before trusting that it completes.

## Packaging

- **Android**: the app packages the runtime and its GPU accelerator from their
  AARs, and the vendors' NPU libraries as feature modules (`app/android/AGENTS.md`,
  NPU delivery; `tools/fetch_android_libs.sh`).  LiteRT loads the first NPU library
  it lists, so `litertStageNpuVendor()` links this SoC's vendor's into a
  directory of their own.
- **Desktop**: `--litert-lib` names the library of an `ai-edge-litert` wheel, or
  one of Google's builds.  Its accelerators sit beside it.
- **iOS**: `tools/build_ios_native.sh` fetches the library and its Metal
  accelerator, and the app embeds both.  There is no NPU device: Core ML is the
  route to the Neural Engine.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark, as a `phase()`
  in `runAll()`.
- A format → *Adding a format*, below.
- An entry point → the list in `litert_runtime.h`, checked against
  `nm -gU libLiteRt.dylib`.
- LiteRT's version → `tools/update_runtimes.sh`.

### Adding a format

1. `litert_model.h`: a `LitertFormat` value.  A storage type the writer lacks is
   `tflite_model.h`'s.
2. `litert_model.cpp`: its word in `litertFormatLabel()`, its dims in
   `litertFormatDims()`, its plan on each accelerator in `litertPlanFor()`, with
   any fence, and a `storedValue` case if it stores codes.
3. Its proof: its codes in `cancelSpecFor()` (`proof.cpp`), or for a 16-bit
   float its type in `litertHalfType()` (`litert_bench.h`).
4. `numeric_error.cpp`: its accuracy row, which is also its answer check.
5. `gemm.cpp`, for an arithmetic type, or `block.cpp`, for a stored width: its
   row.
