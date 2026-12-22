# src/litert — LiteRT Backend Implementation

`LitertPeak` class implementation: benchmarks run through LiteRT (the
runtime formerly TensorFlow Lite) on each of its accelerators.  Built as
`peak_litert` static library.

This backend exists to reach **Android's NPUs**.  The vendor AI runtimes
there -- Qualcomm's QNN, MediaTek's NeuroPilot, Google's Tensor TPU driver,
Samsung's AI LiteCore -- sit behind one first-party API that compiles on the
device, LiteRT's `CompiledModel`.  The same runtime carries a GPU
accelerator (OpenCL on Android, Metal on Apple, WebGPU on Linux and Windows)
and XNNPACK on the CPU.  Each accelerator slot -- NPU, GPU, CPU -- is one
device, as a Core ML compute unit is.

The rules this backend shares with the ONNX Runtime and Core ML backends --
the measurement shape, ladder bounds (on a GPU one run is held to
`--max-time-ml-gpu`), memory gates, the placement guard, the read-back, the
answer check, decode bytes, races, statuses -- are `include/common/AGENTS.md`
§ ML runtimes.  This file says how LiteRT differs; the reasons, and what was
measured, sit in comments beside the code.

## Quick Lookups

- Looking for the main class (`LitertPeak`, `runAll`, device probing)? → `litert_peak.cpp`
- Looking for how the runtime library is found/loaded, or how `--litert-lib` / `--litert-npu-dir` pick one? → `litert_runtime.cpp` + `litert_runtime.h`
- Looking for how an APK carrying every vendor's NPU shims picks the one for this SoC? → `litertStageNpuVendor()` in `litert_peak.cpp`
- Looking for the NPU performance modes (Qualcomm burst and context-init acceleration, Tensor burst, MediaTek turbo)? → the `"qualcomm"` / `"google_tensor"` / `"mediatek"` payloads in `litert_session.cpp`
- Looking for environments, options payloads, compilation, buffers, the fallback guard, the profiler, the log capture? → `litert_session.cpp`
- Looking for how `.tflite` models are written without flatc? → `tflite_model.cpp` + `tflite_model.h`
- Looking for the formats, per-accelerator plans and model recipes? → `litert_model.cpp` + `litert_model.h`
- Looking for the measurement shape every test follows? → `litert_bench.h`
- Looking for the matmul ladder? → `gemm.cpp`; the accuracy rows? → `numeric_error.cpp`
- Looking for why an accelerator has no `int8_qdq` rate row, or where an fp16 row's `acc` comes from? → `proof.cpp`, and *The arithmetic is proven* below
- Looking for convolution? → `conv.cpp`; the transformer block? → `block.cpp`
- Looking for the faults an accelerator crashes on, and their fences? → `NOTES.md` § LiteRT backend
- Looking for the vendored C headers? → `third_party/litert/`

## Key Files

| File | Purpose |
|------|---------|
| `litert_peak.h` | The backend's declarations: `LitertPeak`, `LitertAccel`, `LitertForm`, `litert_device_info_t`, `litertUsableDevices()`, the runtime status. The public entry header, `include/litert/litert_backend.h`, declares `litertBackend()` and the setters the app calls -- `litertSetLibraryOverride()`, `litertSetNpuDirOverride()`, `litertSetNpuStageDir()` |
| `litert_peak.cpp` | `LitertPeak`: `applyOptions()` (takes `--max-time-ml-gpu`), `runAll()`, `enumerate()`; `litertUsableDevices()` probes each accelerator with one tiny model; `kNpuVendors` (dispatch-library name → vendor) and `litertStageNpuVendor()`; `litertDescribe()`, each device's description; `litertBackend()`, the registry's entry |
| `litert_runtime.{h,cpp}` | `litertRuntime()` — dlopens libLiteRt and resolves every entry point by name into `LitertApi` (one X-macro, required and optional lists), and reads the library's own ABI from what it exports (`abiVersion`, `abi11`); `litertSetLibraryOverride()` / `litertPendingLibrary()`, `litertSetNpuDirOverride()`, `litertLoadDiagnostic()` |
| `litert_session.{h,cpp}` | `LitertSession`: one environment per accelerator, the options payloads, model load + compile, tensor buffers, `run()` / `sync()` / `timeRuns()`, the sink logger and console capture, the profiler; `litertResetEnvironment()`, `litertCreateFloorUs()`, `litertProfilesNameKernels()` |
| `tflite_model.{h,cpp}` | A minimal back-to-front FlatBuffer builder and `TfliteModel`, which serializes tensors, buffers, operators and their options tables to the `.tflite` wire format |
| `litert_model.{h,cpp}` | `LitertFormat` / `LitertPlan` / `litertPlanFor()` (what a format is on each accelerator), `litertFormatDims()`, `litertScalarBytes()` (the formats themselves are `include/common/float_formats.h`), `litertDistinctForm()`, the operand generator and quantization scales, and every recipe: matmul, matmul chain, plain matmul, the probes' two (`litertProofMatMulModel`, `litertProofConvModel`), GEMV, transfer, trivial, conv, transformer block |
| `litert_bench.h` | `litertMeasure()` (warmup / probe / timed), `litertBindScalar()`, `litertConfigFor()`, `litertFailureStatus()`, `litertNonFiniteReason()`, `litertHeldBytes()`, `litertProfiledKernel()`, `litertWeightOnly()` and the type its activations are in, `litertHeldInHalf()`, `litertNameTotal()` (an fp16 row's `acc` and first sentence) |
| `gemm.cpp` | `runGemm` (`--gemm`) — `gemm`: the sixteen-layer chain per arithmetic type (fp32, fp16, `fp16_acc32` on a GPU, bf16, int8_qdq, int16x8) over a doubling width ladder, in flops or ops, naming the kernel that ran; a form whose answer is not the row's arithmetic leaves the race; the int8 layers raced as FULLY_CONNECTED and 1x1 CONV_2D, and on a GPU the 8-bit kernels and both graph pipelines (`xpupeak::MultiFormRace`) |
| `numeric_error.cpp` | `runNumericError` (`--numeric-error`) — relative RMS error vs a double-precision host reference, in ppm: one row per gemm type and per block weight format (`int8_weight`, `int4_weight`), reading the form gemm's race won; the answer checks behind every rate row (`LitertPeak::answerCheck` per form, with the never-written marker; `resolveIo`; `wrongAnswer`) |
| `proof.cpp` | What an accelerator's answer shows of its arithmetic, by the probes of `include/common/arith_proof.h`: `LitertPeak::proof()` (exact integer arithmetic, per format, form and convolution shape), `runningTotal()` (the type the products of 16-bit float and weight-only formats are added up in), `weightOnlyKernel()` (whether a weight-only kernel multiplied integers), `unprovenAnswer()` (why a rate row is skipped), `acc32IsFp16()` |
| `conv.cpp` | `runConv` (`--convolution`) — one row per format (fp32, fp16, full-integer int8): the 3×3 at stride 2 races the 1×1 at 256 channels, swept over feature-map size; on a GPU the shape is one more choice in its `MultiFormRace` |
| `block.cpp` | `runBlock` (`--transformer-block`) — the shared decoder block, one row per format: `transformer-block.prefill` at 512 tokens, `transformer-block.decode` at 2048 of context; fp16's attention raced explicit against the composite, and a GPU's choices as gemm's are; `decodeFence`, `variantFence` |
| `memory_bandwidth.cpp` | `runMemoryBandwidth` (`--global-memory-bandwidth`) — `read`: a GEMV against a resident fp16 weight on `ml_stream.h`'s plateau ladder, FULLY_CONNECTED racing a 1x1 CONV_2D |
| `transfer.cpp` | `runTransferBandwidth` (`--transfer-bandwidth`) — h2d / round trip / d2h through LiteRT's tensor buffers |
| `dispatch_latency.cpp` | `runDispatchLatency` (`--kernel-launch-latency`) — `roundtrip`: a one-operator graph raced against a 256-cube matmul |

## Identity and description

Each accelerator is described once, by `litertDescribe()` in
`litert_peak.cpp`, called by both `enumerate()` and `runAll()`'s
`beginDevice()` (include/common/AGENTS.md § What a backend describes at
`beginDevice()`).  The C API names no adapter, so a device is what its
accelerator is for: the NPU is the SoC's (its dispatch library's vendor in
`facts.vendor_name`), a GPU on Android the SoC's GPU, a GPU elsewhere the
platform's default GPU, and the CPU the host.  The WebGPU accelerator logs
the adapter it selected as its first model compiles, and the probe reads it
(`litertSelectedAdapter()`, from the session's `creationLog()`): its name is
the device's, its vendor `facts.vendor_name` -- which links it to
that vendor's one GPU -- and its type `facts.integrated`.  Where that leaves
several of a Windows machine's GPUs, the memory the accelerator takes says
which (`litertAdapterByMemory()`), as the device's LUID.  The NPU has its
vendor's unit name and every other device the kind's plain word
(include/common/hardware_names.h).  `software.accelerator` is
`npu`, `gpu` or `cpu`; the GPU's `native_api` is the API of the GPU memory
its probe's compiled model asks for (`LitertSession::gpuBackend()`), OpenGL
ES where the OpenCL accelerator says it fell back to it, and where neither
names one, the accelerator library that loaded
(`gpuBackendFromLoadedLibrary()`) -- the WebGPU fences key on that name.
Absent when nothing names it.  No driver and no version:
LiteRT reports none.  The properties are `C API version` (the ABI, below)
and an NPU's `SoC model` where Android gives one.

## The runtime is dlopen'd, never linked

- **Every entry point is resolved by name** through the X-macro lists in
  `litert_runtime.h` -- LiteRT has no `OrtGetApiBase`-style table.  A
  REQUIRED symbol missing fails the load with its name; an OPTIONAL one
  (the profiler, the sink logger, error strings, ABI 1.1.0's calls) leaves a
  null its callers check.  A new entry point is REQUIRED only if every path
  uses it.
- **The library's directory is remembered** (`LitertRuntime::libraryDir`):
  LiteRT looks there for its GPU accelerator library and the NPU dispatch
  libraries, unless `--litert-npu-dir` (`litertNpuDir()`) says otherwise.
- **Never `dlclose` the runtime**, nor a file that failed to be one
  (`include/common/dynlib.h`).
- **The ABI a run reports is the library's, not the headers'.**
  `litertRuntime()` asks `LiteRtGetRuntimeAbiVersion` (LiteRT 2.4 on); an
  older library is read from its exports: one with
  `LiteRtCompiledModelIsNonCpuFullyAccelerated` is ABI 1.1.0 (LiteRT 2.3.0),
  and one without is 1.0.0.  `LitertRuntime::abi11` is that entry point's
  presence, and the fences for faults 2.3.0 fixed key on it (`NOTES.md`).
- **One LiteRT per process**, the ONNX backend's rule for the same reasons
  (`src/onnx/AGENTS.md` § The runtime is dlopen'd): the first library that
  loads is kept, and a later choice waits for the next start
  (`litertSetLibraryOverride()`, `litertPendingLibrary()`, through the
  `xpupeak::RuntimeLibrary` the three chosen runtimes share).  The device-list
  memo (`litert_peak.cpp`) and the environments (`litert_session.cpp`) are
  keyed by the library handle, `LitertRuntime::lib`, and the NPU directory,
  which may change between runs.

## Sessions

- **Options are TOML payloads, not linked helpers.**  The `Lrt*Options`
  builders in `litert/c/options/*.h` are client-side SDK sources, not
  exports of libLiteRt, so `litert_session.cpp` writes the opaque payloads
  itself (`addOpaque()`: `"cpu_options"` and the pre-2.4 `"xnnpack"`,
  `"gpu_options"`, a vendor's identifier, `"runtime_options_string"`).  An
  identifier the runtime does not know is ignored, not refused: a rename
  upstream shows as a setting that silently stops applying, so a bump
  diffs each one against `litert/c/options/*.cc` at the new tag.  The vendored option headers are
  kept for their enums.  An NPU session asks its dispatch library's vendor
  for peak clocks, as the ONNX backend asks QNN for burst.
- **One environment per accelerator**, created with only its own
  accelerator registered and owned by the runtime that made it.  `runAll()`
  tears each down once its device's tests are done
  (`litertResetEnvironment()`): it holds the accelerator's memory, device and
  file descriptors, which a lost device would otherwise keep from every
  backend after it.  A later session rebuilds it.
- **Sessions select only their target accelerator**, so a partial
  delegation is what the placement guard catches rather than a second
  accelerator masking it.  The guard is
  `LiteRtCompiledModelIsFullyAccelerated`, which counts XNNPACK as an
  accelerator, plus `LiteRtCompiledModelIsNonCpuFullyAccelerated` where the
  runtime has it.  A refusal is worded by the runtime's delegation metrics
  where it has them (LiteRT 2.4, `delegationWords()`: what each accelerator
  took, in how many partitions), after what a compiler plugin took
  (`partitionWords()`); the metrics word a refusal and never decide one.
- **Every timed batch ends with a wait for the accelerator**
  (`LitertSession::sync()`): the OpenCL accelerator returns from a run once
  the work is submitted.  The launch-latency row waits after every run
  (`syncEach`), and on WebGPU a batch also reads back every
  `kWebGpuRunsPerRead` runs.
- **Profiling never touches a timed session.**  The kernel a row names comes
  from one profiled run in a session of its own (`litertProfiledKernel()`),
  and once a profile on an accelerator names no kernel -- an NPU's dispatch
  is one operator to the profiler -- none is taken there again.
- **Creation has a floor** (`litertCreateFloorUs()`), the part that does not
  grow with the graph, which the conv ladder's build prediction sets apart.
  A profiled session is built through the guard as well, under the plan of
  the graph it profiles.

## Models

`tflite_model.cpp` writes the `.tflite` wire format by hand: a back-to-front
FlatBuffer builder, every field id and union position transcribed from
`schema.fbs` with its source beside it.  Weights are generated straight into
the model bytes (`addBufferFill`, the fills parallel and vectorised), the
model is loaded from that buffer in place (`LiteRtCreateModelFromBuffer`),
and the session owns the bytes.  Under `--verbose` every session logs how
long its model took to build, to load and compile, and to run once.

- **Every activation tensor carries a leading batch dimension of one**
  (`litert_model.h` says why).  A new recipe keeps it, and the runtime
  scalar.
- **Under the GPU's fp16 policies the large float constants are stored as
  fp16** and dequantized into the fp32 graph (`LitertPlan::halfConstants`):
  half the host memory per rung.
- **Full-integer FULLY_CONNECTED and CONV_2D carry the int32 zero bias** a
  converted model has (`litertFcVersion()`), and an NPU's float
  FULLY_CONNECTED a zero bias of its type (`LitertPlan::floatBias`).

## A format is one graph, run as each accelerator can

`LitertFormat` is what a shipped model *is* -- its storage types and
quantization -- and `litertPlanFor()` says how one accelerator expresses it:
the graph's tensor types plus the accelerator policy that goes with them.
A row's id is the ONNX and Core ML backends' where the format is the same;
`int16x8` is this backend's own.  `fp16_acc32` asks the GPU's third policy:
there its rows read `fp16` against the fp16 policy's `fp16 acc_fp16`.  Off
the GPU, and on one whose answers show both policies adding up in the same
type, it would be `fp16`'s row again and writes none
(`LitertPeak::acc32IsFp16()`).

- **The GPU computes an fp32 graph in fp16 unless told otherwise**, so
  `fp32` asks for its fp32 policy, `fp16` is its fp16 policy over an fp32
  graph with fp16 constants (it refuses half-typed activations), and
  `fp16_acc32` its third policy, which applies nowhere else.  The
  weight-only formats ask for the fp16 policy too, so their rows can say
  fp16.
- **A row names the kernel that ran, and rests nothing on the name**:
  XNNPACK names its GEMM by the types it packed, a GPU kernel by its shader.
- **Forms are raced** (`LitertForm`, `xpupeak::MultiFormRace`): the int8
  layers as FULLY_CONNECTED and as 1x1 CONV_2Ds (`conv1x1`); on a GPU, the
  accelerator's 8-bit kernels allowed and not (`gpuInt8Kernels`,
  `allow_src_quantized_fc_conv_ops`) for the formats `gpuInt8KernelChoice`
  marks; and on an ABI 1.1.0 runtime every GPU row through both graph
  pipelines, GraphFloat32 and IrModel (`gpuIrModel`, `litertWithPipelines()`).
  Ties are weighed by what a form took to be ready, its first inference
  included, and the first form listed keeps a tie.  Each form's answer is
  checked on its own, and a wrong one leaves the race.
- **Constant sharing goes only where it is taken**
  (`LitertPlan::gpuShareConstants`, `int8_weight`): an int32 bias fails the
  whole delegate, and the WebGPU accelerator crashes on it (`NOTES.md`).
- **An integer graph's inputs and outputs are settled by its answer, not
  raced** (`LitertPeak::resolveIo`): int8 or int16 while the accelerator
  answers right with them, else float32 quantized inside the graph
  (`LitertPlan::floatIo`).  The OpenCL accelerator needs the float form;
  `numeric_error.cpp` has the source.
- **The answer check** is memoised per device, format and form
  (`LitertPeak::answerCheck`).  It fills the output with a marker first, so
  an answer never written, or one that lands after the run returns, is told
  from a wrong one (`AnswerCheck::unwritten`).  The accuracy row reads
  FULLY_CONNECTED without the 8-bit kernels and quotes what the other forms
  read.  The read-back skips integer rows, and the block asks its answer
  with float inputs and outputs.
- **The composite is a form of the block's fp16**: attention as the
  `odml.scaled_dot_product_attention` `STABLEHLO_COMPOSITE` that AI Edge
  Torch and LiteRT-LM ship, in the exporter's boundary layout, with the
  explicit form as its decomposition subgraph (`litertBlockModel()`,
  `sdpaAttributes()`), raced after the explicit forms; what an accelerator
  makes of it decides the race.  `variantFence` and `decodeFence` withhold
  the form, not the row, and the row says so.

## The arithmetic is proven

LiteRT says where a graph ran, never in what arithmetic, and a kernel's name
is no proof (`proof.cpp` has the case).  So gemm, convolution and the
transformer block ask the accelerator for an answer that tells, once per
device, format and form, where they ask `wrongAnswer()` and before the first
timed point:

- **`int8_qdq` and `int16x8` have a rate row only where the answer is exactly
  that arithmetic's** (`unprovenAnswer()`).  Every `LitertForm` is asked for
  itself -- the operator, the GPU's 8-bit kernels, its pipelines and the
  float boundary each change the verdict -- and convolution asks each shape
  too, the 3x3 as a 3x3.  A form that fails leaves the race; with none left
  the row is `Unsupported`, as is one whose probe could not run.  Its
  accuracy row stays.  On a Dimensity 7300 the APU passes up to a depth,
  int8 at 2048 and int16x8 at 1024.  On an M1 Pro the CPU passes in every form and the GPU
  in none; on an RTX 5060 only FULLY_CONNECTED and the 1x1 convolution with
  the GPU's 8-bit kernels do.
- **fp16 and bf16 have no rate row on a host CPU without that arithmetic**
  (`xpupeak::cpuLacksArithmetic()`), whatever the runtime ran instead.
- **An fp16 row takes `acc` from its running total** (`runningTotal()`, of
  the form and shape that won), which is 16-bit on an M1 Pro's CPU and under
  its GPU's fp16 policy.  Its text claims the operands and the total
  (`litertNameTotal()`), never the width of the multiply.  A total that could
  not be read publishes the row with the `acc` its policy asks for, and says
  so.
- **The block's prompt follows the same rules**: `int8_qdq` in the forms
  proven exact, fp16 and bf16 not on a host CPU without them.  The token
  beside it makes no claim of arithmetic -- it counts the bytes its weights
  are stored in and its cache is held in (`litertHeldInHalf()`, and two
  bytes where the accelerator is seen to hold fp32 so), and is
  worded for that (`Variant::stored`) -- so it runs every form and stays.
- **A weight-only prompt and its accuracy row say what the kernel did**
  (`weightOnlyKernel()`, `xpupeak::nameWeightOnly()`): ops, its integer
  projections alone (`projectionFlops()`), if a check product came back as
  integers, else flops, with the `acc` of their own graph in the form they
  ran.  XNNPACK multiplies both in integers; a GPU only `int8_weight`, and
  only where it has 8-bit kernels to allow (an RTX 5060's has, an M1 Pro's
  has not).
- **A probe is the row's own operator over other operands**
  (`litertProofMatMulModel`, `litertProofConvModel`), through the emitters the
  timed graphs use, at gemm's first rung: small layers get other kernels.

## What the runtime says reaches the row

- **LiteRT's logger is replaced by a sink** once per runtime
  (`installSink`); TFLite's kernel errors reach stderr instead, at the first
  inference on the CPU.  So creation, environment setup and each session's
  first `run()` are wrapped in `ScopedConsoleMute(Capture::Always)`, and
  `lastLines()` distils what came out into the row's reason, led by what a
  compiler plugin took when it took less than the graph
  (`partitionWords()`).  Later runs are bare: a timed loop does not pay for a
  mute.  A kernel that declines at prepare time is `Unsupported`
  (`litertFailureStatus()`), and where no text came to say so -- on Windows
  the capture gets none of LiteRT's -- a CPU format whose check graph fails
  its first inference while fp32's runs is (`answerCheck()`, `runFailure()`).
- **One stderr-only mute spans each device's benchmarks** (`runAll()`): the
  desktop wheels export no sink logger, and the GPU accelerators log from
  their own threads between and after calls.  On an accelerator it also
  watches for the phrases a lost device prints (`sawWatched()`): a lost
  WebGPU device returns success from runs that compute nothing.  The first
  test that trips it ends that device's tests, and a `Warning` after the
  scope says its rates are unreliable.

## Crash gates

The faults that take the process down instead of declining are fenced in
`litertPlanFor()`, `LitertSession::create()`, `litertUsableDevices()` and
`block.cpp`'s `decodeFence` / `variantFence`, with the fault in the row's
reason.  `NOTES.md` § LiteRT backend lists each, with what lifting it takes;
the fences for faults 2.3.0 fixed apply to an ABI 1.0.0 runtime only, and
the one 2.4.1 fixed (blockwise int4 on the GPU) to an ABI below 1.7.0.  Run a
new format or accelerator path under guard malloc
(`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib`) before trusting a run
that merely completes.

## Packaging

- **Android**: the app packages the `litert` and `litert-gpu` AARs without
  `litert-api` (`app/android/app/build.gradle.kts`); the vendors' NPU shims
  and Qualcomm's QNN runtime come from `tools/fetch_android_libs.sh` into the
  NPU feature modules (`app/AGENTS.md`, NPU delivery).  The backend's part:
  LiteRT loads the first dispatch library it lists, so where every vendor's
  shims are packaged `litertStageNpuVendor()` links the SoC's vendor's into a
  directory of their own (`xpupeak_set_litert_npu_stage_dir`) and sets
  `ADSP_LIBRARY_PATH` for Qualcomm's DSP loader; and `litertUsableDevices()`
  opens a single vendor's shims itself first, so a shim that cannot load is
  the device's skip reason in the linker's words (`npuShimLoadFailure()`).
- **Desktop**: `--litert-lib` at a pip `ai-edge-litert` wheel's library or a
  build from Google's `litert/binaries` bucket; the GPU accelerator and the
  Intel OpenVINO NPU dispatch sit beside it.
- **iOS**: dlopen'd too, unlike ONNX Runtime: `tools/build_ios_native.sh`
  fetches the bucket's `libLiteRt.dylib` and `libLiteRtMetalAccelerator.dylib`
  for the version the vendored headers name, and the Runner embeds and signs
  both in `Frameworks/`, where the loader looks and where the runtime finds
  its accelerator (`RuntimeLibraryDir`).  `--no-litert` leaves the backend
  out.  No NPU device: Core ML is the route to the Neural Engine.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  LiteRT specifics:

- **`litertFormatDims(format, plan)`** (`litert_model.cpp`, beside
  `litertPlanFor()`) is every format's dims on one accelerator, for gemm,
  conv, numeric error and the block.  The weight-only formats are
  dynamic-range quantization, whose graph's activations are fp32, or fp16
  under the GPU's fp16 policy: `int8_weight` is `{dtype: fp32, weights: int8,
  quant: channel}`, or `{fp16, int8, channel}` on the GPU, and `int4_weight`
  the same with `{int4, block}`.  The full-integer ones are `quant: qdq` --
  `int8_qdq` `{int8}`, `int16x8` `{int16, weights: int8}` -- like the ONNX
  rows of that name.
- **`acc`** is what the answer shows (*The arithmetic is proven*), on the
  fp16 and bf16 rows of gemm, convolution, the block's prompt and numeric
  error, and the weight-only rows of the last two whose kernel was not shown
  to multiply integers: `fp16 acc_fp16` where the total is kept in 16 bits.
  The block's token carries none.
- **gemm** adds `problem_size`, and `form` (`matmul` or `conv1x1`) where
  the int8 layers' spelling was raced.  The GPU's other raced choices (its
  8-bit kernels, its graph pipeline) stay in the description.
- **conv**: the format's dims and `form`, `conv3x3s2` or `conv1x1`.
  **The block**: the format's dims, `phase`, `context` and `form` --
  `explicit`, or `sdpa` where the composite won (`pointDims`); the id is the
  format's word, with the prompt's `acc` where it has one.
- **The rest**: memory `{op: read, form}`, transfer `direction`, dispatch
  `{op: roundtrip, form: trivial_op | small_matmul}`.
- **`revision`**: 3 for `gemm` and `convolution` (a cheap size does not end
  the climb, 4.0.0; 2 was the sixteen-layer chain and the 3x3 at stride 2,
  3.0.1), for `transformer-block.prefill` (ops rows count the projections
  alone, 4.0.0; 2 was the prompt through a seed, 3.0.1) and for
  `transformer-block.decode` (a GPU's fp16 cache counted at two bytes, 4.0.0;
  2 was fp32 held at half width, 4.0.0), 2 for `numeric-error` (fp8 codes
  round ties to even, 4.0.0) and `global-memory-bandwidth` (one reduction
  depth at every rung, 4.0.0); 1 elsewhere, with the reason beside each line.

## When You Change This Directory

- A new benchmark: a new `.cpp` here, its entry in `CMakeLists.txt`, a
  `phase()` in `runAll()` on a `Benchmark` value (its `admit()` gate), and a
  row in Key Files.  Reuse an existing value when the measurement has a name
  on another backend (`include/common/benchmark_enums.h`).
- A new format: a `LitertFormat` value, its plan in `litertPlanFor()` (with
  any GPU fence), its dims in `litertFormatDims()`, its codes in
  `cancelSpecFor()` (`proof.cpp`) or its type in `litertHalfType()`, a row in
  `numeric_error.cpp`'s table and in `gemm.cpp`'s (an arithmetic type) or
  `block.cpp`'s (a stored width), a `storedValue` case if it stores codes.
- A new entry point: the X-macro in `litert_runtime.h`, checked against
  `nm -gU libLiteRt.dylib`.
- A new recipe: `litert_model.h` declares, `litert_model.cpp` builds
  through `Recipe`.
- Bump LiteRT with `tools/update_runtimes.sh litert=<version>`.
