# src/litert — LiteRT Backend Implementation

`LitertPeak` class implementation: benchmarks run through LiteRT (the
runtime formerly TensorFlow Lite) on each of its accelerators.  Built as
`peak_litert` static library.

This backend exists to reach **Android's NPUs**.  ONNX Runtime is the
Windows-native route to an NPU and Core ML the Apple-native one; on Android
the vendor AI runtimes -- Qualcomm's QNN, MediaTek's NeuroPilot, Google's
Tensor TPU driver, Samsung's AI LiteCore -- are fronted by exactly one
first-party API with on-device compilation for all of them, LiteRT's
`CompiledModel`.  The same runtime carries a GPU accelerator on every OS
(OpenCL on Android, Metal on Apple, WebGPU on Linux and Windows) and XNNPACK
on the CPU, so it also answers what the mainstream mobile ML runtime gets
out of silicon XpuPeak already measures raw.  Each accelerator slot -- NPU,
GPU, CPU -- is one device, exactly as a Core ML compute unit is.

## Quick Lookups

- Looking for the main class (`LitertPeak`, `runAll`, device probing)? → `litert_peak.cpp`
- Looking for how the runtime library is found/loaded, or how `--litert-lib` / `--litert-npu-dir` pick one? → `litert_runtime.cpp` + `litert_runtime.h`
- Looking for how an APK carrying every vendor's NPU shims picks the one for this SoC? → `litertStageNpuVendor()` in `litert_peak.cpp`
- Looking for the NPU performance modes (Qualcomm burst, Tensor burst, MediaTek turbo)? → the `"qualcomm"` / `"google_tensor"` / `"mediatek"` payloads in `litert_session.cpp`
- Looking for environments, options payloads, compilation, buffers, the fallback guard, the profiler, the log capture? → `litert_session.cpp`
- Looking for how `.tflite` models are written without flatc? → `tflite_model.cpp` + `tflite_model.h`
- Looking for the formats, per-accelerator plans and model recipes? → `litert_model.cpp` + `litert_model.h`
- Looking for the measurement shape every test follows? → `litert_bench.h`
- Looking for the matmul ladder? → `gemm.cpp`; the accuracy rows? → `numeric_error.cpp`
- Looking for convolution? → `conv.cpp`; the transformer block? → `block.cpp`
- Looking for the vendored C headers? → `third_party/litert/`

## Key Files

| File | Purpose |
|------|---------|
| `litert_peak.cpp` | `LitertPeak`: `applyOptions()` (takes `--max-time-ml-gpu`), `runAll()`, `enumerate()`; `litertUsableDevices()` probes each accelerator with one tiny model; the NPU vendor table (dispatch-library name → display name); `litertDescribe()`, each device's description (*Identity and description*) |
| `litert_runtime.{h,cpp}` | `litertRuntime()` — dlopens libLiteRt and resolves every entry point by name into `LitertApi` (one X-macro, required and optional lists), and reads the library's own ABI from what it exports (`abiVersion`, `abi11`); `litertSetLibraryOverride()` (fixed for the process by the first library that loads; `litertPendingLibrary()` reports a later choice), `litertSetNpuDirOverride()`, `litertLoadDiagnostic()` |
| `litert_session.{h,cpp}` | `LitertSession`: one environment per accelerator (with the recreation the Metal accelerator needs), the options payloads, model load + compile, tensor buffers, `run()`, the sink logger and console capture, the profiler |
| `tflite_model.{h,cpp}` | A minimal back-to-front FlatBuffer builder and `TfliteModel`, which serializes tensors, buffers, operators and their options tables to the `.tflite` wire format |
| `litert_model.{h,cpp}` | `LitertFormat` / `LitertPlan` (what a format is on each accelerator), scalar conversions, the operand generator and quantization scales, and every recipe: matmul, matmul chain, plain matmul, GEMV, activations, transfer, trivial, conv, transformer block |
| `litert_bench.h` | `litertMeasure()` (warmup / probe / timed), `litertBindScalar()`, `litertConfigFor()`, `litertFailureStatus()`, `litertNonFiniteReason()` (the timed graph's readback), `litertHeldBytes()` (what a session holds: every memory gate's count), `litertRateUnit()` (a rate row's unit) |
| `gemm.cpp` | `runGemm` (`--gemm`) — `litert_gemm`: FULLY_CONNECTED peak per format, the ONNX backend's chain (sixteen distinct square layers per dispatch from a 64-wide live seed) over a doubling width ladder, in flops or ops, naming the kernel that ran; `int8_qdq` races it against the same chain of 1x1 CONV_2Ds, and on a GPU the int8 rows race the accelerator's 8-bit kernels and every row its two graph pipelines (`xpupeak::MultiFormRace`) |
| `numeric_error.cpp` | `runNumericError` (`--numeric-error`) — relative RMS error per format vs a double-precision host reference, in ppm; and the answer checks behind every rate row (`answerCheck`, per form, with the never-written marker; `resolveIo`; `wrongAnswer`) |
| `conv.cpp` | `runConv` (`--convolution`) — 3×3 at stride 2 / 1×1 / depthwise 3×3 at 256 channels in fp32, fp16 and full-integer int8, swept over feature-map size; a GPU's int8 rows race its 8-bit kernels, and every row its two graph pipelines |
| `block.cpp` | `runBlock` (`--transformer-block`) — the ONNX backend's decoder block: `litert_block_prefill` (flops, `ops` for int8_qdq and where the projections multiplied int8), `litert_block_decode` (bps), `litert_block_latency` (s); a GPU's int8 variants race its 8-bit kernels, and every variant its two graph pipelines, point by point |
| `activation.cpp` | `runActivation` (`--activation`) — SiLU / softmax / layer norm as GB/s at 8/32/128 MB, net of a reference graph |
| `tensor_bandwidth.cpp` | `runTensorBandwidth` (`--tensor-bandwidth`) — GEMV against a resident fp16 weight, 8 MB to 2 GB, net of the dispatch floor |
| `transfer.cpp` | `runTransferBandwidth` (`--transfer-bandwidth`) — h2d / round trip / d2h through LiteRT's tensor buffers |
| `dispatch_latency.cpp` | `runDispatchLatency` (`--kernel-launch-latency`) — a one-operator graph, a 256-cube matmul, and compiled-model creation |

On a GPU, gemm, conv and the block also hold one run to `--max-time-ml-gpu`
(`gpuRunCapUs()`), and gemm predicts each operator's first rung from one run
of a 512-wide chain -- the ONNX backend's rule, for its reason
(`src/onnx/AGENTS.md`, "Bound a ladder on what it measured").

Test ids are lower_snake and keep the `litert_` prefix (`litert_gemm`,
`litert_block_decode`); the CLI flags that gate them are backend-neutral
(`--gemm`, `--transformer-block`, …) and shared with the ONNX and Core ML
backends through the same `Benchmark` values.  Every test is heterogeneous:
each reading is a different format, shape, size or context length.

## Identity and description

Each accelerator is described once, by `litertDescribe()` in
`litert_peak.cpp`, called by both `enumerate()` and `runAll()`'s
`beginDevice()` (include/common/AGENTS.md § What a backend describes at
`beginDevice()`).  Who it is (read by `include/common/hardware_link.h`): the
C API names no adapter, so it is what the accelerator is for -- the NPU is
the SoC's (type `npu`, its dispatch library's vendor `facts.vendor_name`), a
GPU delegate on Android the SoC's GPU, and elsewhere -- Metal on Apple,
WebGPU on a desktop -- the platform's default GPU, which joins the run's one
GPU and never one of several.  The CPU is the host.

`software.accelerator` is `npu`, `gpu` or `cpu`, and the GPU's
`native_api` is the API its accelerator library runs on, from the backend
its log names (`gpuBackendFrom()`): `opencl`, `opengles` (the GPU delegate's
GL path is OpenGL ES 3.1), `metal`, `webgpu` or `vulkan`.  No driver and no
version: LiteRT reports none of its own.  The properties are `C API version`
(the ABI read from the library's exports, below) and an NPU's `SoC model`,
where Android gives one.

## The runtime is dlopen'd, never linked

Only the platform's conventional names are searched (`libLiteRt.so` on
Android, where the app packages the `com.google.ai.edge.litert` AAR and the
bare soname resolves out of the APK; `@executable_path/Frameworks/
libLiteRt.dylib` on iOS, where the Runner embeds Google's dylib and iOS
would load nothing from outside the bundle anyway; `libLiteRt.dylib` /
`.dll` on desktops, where the pip `ai-edge-litert` wheel or `--litert-lib
PATH` supplies one).
Every C entry point is resolved by name -- LiteRT has no single
`OrtGetApiBase`-style getter on its public surface -- through the X-macro
lists in `litert_runtime.h`: a REQUIRED symbol missing fails the load with
its name, an OPTIONAL one (the profiler, the sink logger, error messages)
leaves a null the callers check.  The directory the library loaded from is
remembered because LiteRT looks for its GPU accelerator library and the NPU
dispatch libraries there unless told otherwise; `--litert-npu-dir` is that
telling.  **Never `dlclose` the runtime -- nor a file that failed to be one.**
The runtime keeps accelerator contexts and worker threads alive, and the
Linux x86_64 wheel of ai-edge-litert 2.2.0 showed the second half: its
`libLiteRt.so` registers a hundred-odd static destructors through
`__cxa_atexit` but ships without `.fini_array` / `__cxa_finalize`, so a
dlclose leaves them dangling in glibc's exit list and the process
segfaults at `exit()` inside whatever library was later mapped over the
hole (`--litert-lib <wheel>/libLiteRt.so --list-devices` died in
libonnxruntime.so's exit handler).  That wheel also lacks
`LiteRtGetStatusString` -- the Android AAR and macOS wheel of the same
version export it -- which is why that symbol is OPTIONAL.

**The ABI a run reports is the library's, not the headers'.**  LiteRT has
no call that says its version, and `--litert-lib` takes any wheel, so
`litertRuntime()` reads it from the exports: ABI 1.1.0 (LiteRT 2.3.0) added
`LiteRtCompiledModelIsNonCpuFullyAccelerated`, and a library without it is
1.0.0.  `LitertRuntime::abi11` is what the fences for faults 2.3.0 fixed
key on (below), so an older runtime keeps them.  A later ABI needs its own
new entry point added to the probe.

**One LiteRT per process.**  The first library that loads is the one for
the process (`litertSetLibraryOverride()`): until one has, a choice applies
at the next `litertRuntime()`, however many attempts that takes; from then
on it is kept, reported by `litertPendingLibrary()` -- the status's
`pendingRuntime`, a listing's info line, a run's notes, the GUI settings
panel's inactive "Next launch" block -- and loads the next time the process
starts.  The same rule as the ONNX Runtime backend's, for the same reasons:
a runtime keeps worker threads and accelerator contexts that cannot be
unloaded, and two runtimes in one process is where that backend crashed
and hung (`src/onnx/AGENTS.md`, "One runtime setup per process").  The
record `litertRuntime()` returns is written once and never again.  The
device-list memo in `litert_peak.cpp` and the environments in
`litert_session.cpp` are still keyed by the library handle,
`LitertRuntime::lib` (unique per mapped file, never unmapped), and the
NPU directory -- which, unlike the library, may change between runs.

**Accelerator and vendor options are TOML strings, not linked helpers.**
The `Lrt*Options` builders in `litert/c/options/*.h` are client-side
sources in LiteRT's C++ SDK, not exports of libLiteRt (they need Abseil).
What the runtime receives is an opaque payload under an identifier --
`"xnnpack"` with `num_threads = 10`, `"gpu_options"` with `precision = 2`,
`"qualcomm"` with `htp_performance_mode = 2`, `"runtime_options_string"`
with `enable_profiling = true` -- and `litert_session.cpp` writes those
strings directly.  The vendored option headers are kept for their enums.
An NPU session sends the vendor of its dispatch library a performance
mode, the way the ONNX backend asks QNN for "burst": `"qualcomm"`
`htp_performance_mode` / `dsp_performance_mode` = Burst, `"google_tensor"`
`performance_mode` = Burst, `"mediatek"` `performance_mode` =
TurboBoost (the keys are those of the `litert/c/options/*.cc` TOML
parsers, the values the vendored enums).  Every vendor's default is a
power policy for an app, and on sustained work the difference is a large
multiple.  `"qualcomm"` also sets `log_level` = Warn: QNN at INFO narrates
every tensor and node, and that is most of a run log.  Unverified on NPU silicon, like the rows themselves.

## Models are emitted as FlatBuffer bytes, not built with a converter

`tflite_model.cpp` writes the `.tflite` wire format by hand, as the ONNX
and Core ML backends write protobuf: no flatc, no FlatBuffers library, no
1.1 MB `schema_generated.h`, and byte-identical models on every platform.
The builder is the reference implementation reduced to what a model needs
(back-to-front, vtables, forward offsets, 16-byte-aligned weight buffers,
the `TFL3` identifier), and every field id and union position it writes is
transcribed from `schema.fbs` with the source noted beside it.  Weights are
generated straight into the model bytes (`addBufferFill`), so a rung's
operands exist once in memory rather than twice -- on a phone the
difference between a 1 GB rung and a killed process.  Models are loaded
from that buffer in place (`LiteRtCreateModelFromBuffer`), and the session
owns the bytes for its lifetime.

**The fills run on every core and vectorise, and their cost is logged.**
`fillTensor` hands rows out to every hardware thread in small chunks (so a
phone's little cores do not decide when its big ones finish) and each row
is one integer hash per element with nothing carried between elements, so
the inner loop vectorises; on AArch64 the fp16 rounding is the `fcvt`
instruction (`litertHalfConversionsAgree()` proves it matches the bit-level
routine, checked once per `--verbose` run).  An M1 Pro fills a 256 MB
constant in 40 ms.  The element-by-element original took a Pixel-class
phone 11 s per 256 MB, which was most of every test there.  Under
`--verbose` every session logs how long the model took to build, to load
and compile, and its first inference, so the next phone run says where the
time went.

**Under the GPU's fp16 policies the large float constants are stored as
fp16 and dequantized into the fp32 graph** (`LitertPlan::halfConstants`;
`DEQUANTIZE` version 3, the form the converter's own float16 quantization
writes).  Both the Metal and XNNPACK accelerators fold the dequantize at
load -- the profile shows no kernel for it, the rate and the output are
identical to an fp32 constant's, and creation is faster because the
accelerator skips its own conversion.  What it buys is half the host
memory per rung on the GPU (a 2048-wide block's weights are 101 MB in the
model rather than 202), which on a 4 GB phone is the difference between the
block running and the memory gate refusing it, and correct byte accounting:
the decode row counted the fp32 model bytes for weights the GPU streamed as
half and read twice the truth (203 GB/s on an M1 Pro whose bus does 200).

**Every activation tensor carries a leading batch dimension of one.**  The
GPU accelerator maps a 2-D tensor's first dimension onto its batch axis and
reduces over it wrongly: `REDUCE_MAX` over axis 0 of a `[D, D]` matmul
result returned one row of the input on an M1 Pro, while the CPU was right
to the last bit.  With `[1, M, K]` activations every accelerator agrees.

## A format is one graph, run as each accelerator can

`LitertFormat` is what a shipped model *is* -- its storage types and
quantization scheme -- and `litertPlanFor()` says how one accelerator
expresses it: the graph's tensor types plus the accelerator policy that goes
with them.  The rows are then honest about arithmetic the way the ONNX rows
are: the rate row says how fast, the accuracy row how accurately, and the
kernel name from one profiled run says which kernel it was.

- **XNNPACK names its GEMM by the types it packed** -- `Fully Connected
  (NC, F16) GEMM`, `(NC, QS8, QC8W)`, `(NC, QP8, F32, QC8W)`, `(NC, QD8,
  F32, QB4W)`.  The last two are the finding: the weight-only formats
  (`int8_weight`, `int4_weight`) run as *int8 arithmetic on dynamically
  quantized activations*, not as float multiplies of unpacked weights.  On
  an M1 Pro that is why `int8_weight` reads 2.8 TOPS against fp32's 488
  GFLOPS, and why its accuracy row reads 3918 ppm where the Metal GPU's --
  which unpacks the same weights to half and multiplies in float -- reads
  4692 because it accumulates in fp16.
- **The GPU accelerator computes an fp32 graph in fp16 unless told
  otherwise**, so `fp32` asks for its fp32 policy, `fp16` is its fp16 policy
  over an fp32 graph whose constants are stored as fp16 (it refuses
  half-typed *activations* outright), and `fp16_acc32` is its third policy,
  fp16 storage with fp32 accumulation.  On an M1 Pro: 4.25 / 4.66 / 3.43
  TFLOPS and 0.57 / 4690 / 388 ppm -- the GPU accumulates fp16 in fp16 by
  default.  `fp16_acc32` applies nowhere else.
- **Its quantized graphs are mostly float kernels between quantize and
  dequantize passes** (`convolution1x1(conv_wave_matrix) ->
  quantize_and_dequantize` on Metal), so an `int8_qdq` "TOPS" figure there
  equals the fp16 rate.  But Mali has real int8 kernels --
  `convolution_int8(conv_generic) -> dequantize_to_float16` -- whose tags
  carry a dequantize tail too, so a tail proves nothing;
  `litertKernelArithmetic()` reads the kernel's own name instead.
- **A full-integer row counts ops on every accelerator; a weight-only one
  counts flops unless its kernel multiplied int8** (`litertRateUnit()`).
  An `int8_qdq` or int8 convolution graph is integer arithmetic whichever
  kernel carries it out, and a float one says so after its name
  (`litertKernelNote()`); an `int8_weight` or `int4_weight` graph is float
  arithmetic over compressed weights, which XNNPACK and a GPU's 8-bit
  kernels turn into int8 multiplies by quantizing the activations as they
  go -- so those rows read TOPS there, TFLOPS on Metal.  Where a tag names
  no arithmetic (an NPU's), the format's unit stands.  gemm and conv profile
  every form they race; the block profiles its projections at each prompt it
  reports, in the form that won there, for the formats whose weights are
  integer, until a profile names nothing it can read.  Once a profiled run
  that worked names no kernel at all, no test on that device takes another
  (`litertProfiledKernel()`): an NPU's dispatch is one operator to the
  profiler, and each profile is a compile of its own.
- **A fast kernel can be a wrong one, and a right one's answer can fail to
  come back.**  The accuracy measurement is memoised per device, format and
  form (`LitertPeak::answerCheck`, `LitertForm`) and every rate test asks
  `wrongAnswer()` of each form it would time: at or past
  `xpupeak::kWrongAnswerPpm` (50% RMS, the three ML backends' line --
  `include/common/answer_check.h` says why it sits there), or with NaN or
  infinity anywhere in the answer, the gemm, conv and block rows leave that
  form out -- and are refused, with the figure or the non-finite answer in
  the reason, when no form answers right -- and the accuracy row is an
  `Error` carrying the figure.  A figure near 2.5 million ppm
  says little by itself: any full-range int8 output uncorrelated with the
  product reads that against XpuPeak's operands (a right one reads 9,300 to
  10,500).  What says more is the marker: the check fills the output with
  0x80 bytes before the run, an answer still holding it after two runs was
  never written, and one that holds it only after the first landed after
  the run returned (`AnswerCheck::unwritten`; both go into the reason).
  That check runs the accuracy matmul, not the graph a rate is timed on, so
  gemm, conv and the block also read back the row their own last timed run
  reduced to: a NaN or an infinity there (`litertNonFiniteReason()`, the ONNX
  backend's rule) withholds the gemm or conv row, or the block's point, as
  an `Error`.  Nothing in those graphs can overflow, and integer rows hold
  no NaN and are not read.  Convolution rows ask the format's answer as a
  1x1 convolution -- the conv1x1 row's own graph, and for the 3x3 and the
  depthwise the nearest there is, so their own kernels go unchecked -- and
  the block asks it with float inputs and outputs, its own boundary.  The
  full-integer FULLY_CONNECTED graphs carry the int32 zero bias a converted
  model always has (version 5 with keep_num_dims), as CONV_2D's must.
- **An integer graph's inputs and outputs are settled by its answer**
  (`LitertPeak::resolveIo`): `int8_qdq` and `int16x8` exchange int8 and
  int16 tensors while the accelerator answers right with them, and
  otherwise take and return float32, quantized inside the graph by a
  QUANTIZE and a DEQUANTIZE (`LitertPlan::floatIo`; `addInput` /
  `addOutput` in `litert_model.cpp`), the form a converter writes by
  default.  The OpenCL accelerator needs it (below).  Not raced: the
  boundary is a scalar and one reduced row, so it moves no rate, and a graph
  that answers right with int8 is left byte for byte as it was.  On Metal
  the float form reads 10526 ppm against 10430, the boundary's conversions
  done by the GPU in fp16 rather than by the delegate on the host.
- **`int8_qdq` races its forms** (`xpupeak::MultiFormRace`,
  `include/common/form_race.h`): its chain is timed with the layers written
  as FULLY_CONNECTED and as 1x1 CONV_2Ds over a grid of as many positions as
  a layer is wide (`litertMatMulChainModel(..., conv1x1)`) -- an NPU
  compiler's convolution path can be its faster int8 one (`gemm.cpp` has
  the ONNX backend's numbers) -- and on a GPU each with the accelerator's
  8-bit kernels allowed and not (`LitertForm::gpuInt8Kernels`,
  `allow_src_quantized_fc_conv_ops`, without which ML Drift adds
  `kDisallow8bitConvs`): four forms, the fastest reported and named.
  `int8_weight`, dynamic-range quantization -- what
  those kernels were written for -- races the two policies on a GPU too, in
  gemm, conv and the block.  The policy also sends
  `enable_constant_tensors_sharing`, which the option's documentation
  requires, but only for `int8_weight` (`LitertPlan::gpuShareConstants`):
  sharing takes int8, int4 and int2 weights alone, and the int32 bias every
  full-integer FULLY_CONNECTED and CONV_2D carries fails the whole delegate
  ("Only quantized int8, int4, and int2 weights are supported for sharing",
  Metal).  It is never sent to the WebGPU accelerator, which crashes on it
  (below) and runs its 8-bit kernels without it: `int8_weight`'s answer
  moves from 1212 ppm to 3926 when they are allowed.  The Metal
  accelerator has no 8-bit kernels: every int8_qdq form
  runs `convolution1x1(conv_wave_matrix)` and ties, at 10430 ppm; for
  int8_weight the sharing converts the weights on the GPU and runs a
  generic `convolution(conv_wave_matrix)` at the same rate, ready five times
  sooner, which wins the tie.  A Pixel 7a's Mali has real int8 kernels, and
  behind the float boundary they answer right: as `convolution_int8(
  conv_generic)` its `int8_qdq` chain ran 1.24 TOPS against 702 GOPS
  without them (11098 ppm against 10535), and `int8_weight` 1.28 TOPS
  against 678 GFLOPS (7876 ppm against 4692, the activations'
  quantization), where fp16 runs 848 GFLOPS.  Ties are weighed by what a
  form took to be ready to run, its first inference included: sharing moves
  the weight conversion out of creation and into that inference.  A
  convolution row's race settles only on sizes where every form's pass took
  eight times its first size's (the kernels are for large layers, and at 64
  by 64 every form ties on the cost of asking), and the block races each
  point in full.
  Each form's answer is checked on its own: a wrong one leaves the race
  rather than withholding the row, and the accuracy row reads
  FULLY_CONNECTED without the 8-bit kernels, with what the other forms read
  beside it.
- **Every GPU row of gemm, conv and the block races the accelerator's two
  graph pipelines** on a runtime that has both (LiteRT 2.3.0, ABI 1.1.0):
  ML Drift turns a model into its GPU graph through GraphFloat32, or
  through the IrModel pipeline when the GPU options say `use_ir_model`
  (`LitertPlan::gpuPipelineChoice`, `LitertForm::gpuIrModel`,
  `litertWithPipelines()`), and the two choose kernels and refuse operators
  differently.  Every form above runs through both, the GraphFloat32 ones
  first so they keep a tie, and the row names the pipeline that won.  On an
  M1 Pro's Metal the two tie, timed side by side: within 1% on the matmul
  chain and on every convolution at every size, so the pipeline a row names
  there is noise; the IrModel one refused the int8 convolutions, and its
  answers matched to the ppm.  The race costs the GPU device half again
  (352 s against 234 on the M1 Pro; the block twice, since it races every
  point), and is what says whether an Adreno or a Mali differs.
- `int16x8` has no XNNPACK kernel: the CPU row is the runtime's reference
  kernel, three orders of magnitude slower, which is the honest number for
  a format that only an NPU implements -- and, sixteen multiplies to a
  dispatch, the gemm test's slowest row there (140 s on an M1 Pro, 30 of
  them the profiled run that names the kernel).
- `bf16` and `fp8_weight` are in the schema (fp8 since 2.2.0) and no kernel
  takes them on the CPU; the rows record the runtime's refusal.

**Labels are the ONNX and Core ML backends' where the format is the same
one** (`fp16`, `int8_qdq`, `int8_weight`, `int4_weight`), so a block
reading here divides by a GEMM reading there.  `int16x8` and `fp16_acc32`
are this backend's own.

**The block's `fp16_composite` variant spells attention as the
`odml.scaled_dot_product_attention` composite** AI Edge Torch and LiteRT-LM
ship: a `STABLEHLO_COMPOSITE` (BuiltinOptions2 union position 21) over
(q, k, v) in the exporter's `[1, tokens, heads, head_dim]` boundary layout,
its FlexBuffer attributes `{"scale": 1/sqrt(head_dim)}` written byte for
byte as the Python encoder does (a 64-bit map), and the explicit form --
head transposes included -- as its decomposition subgraph.  What each
accelerator does with it is the row: Metal reads it into its own graph with
its own transposes and lands within 1% of the explicit spelling (no fused
kernel); XNNPACK runs the decomposition, and decode pays the two cache
transposes it carries (58 GB/s against 102); an NPU compiler that fuses it
is what the variant exists to find.  The boundary layout matters: with
heads leading, Metal silently computed something else (a 4400 where the
explicit graph gave 207).

## The runtime's own answer is the guard

`LiteRtCompiledModelIsFullyAccelerated()` says whether every operation
landed on an accelerator; LiteRT otherwise keeps the CPU as a silent
fallback and a matmul it handed back would be timed on the CPU under the
accelerator's name.  It counts XNNPACK's delegate as an accelerator, so
where the runtime has ABI 1.1.0's `LiteRtCompiledModelIsNonCpuFullyAccelerated`
-- every operation on a GPU or NPU delegate, none on the CPU's -- that is
asked too.  Every GPU and NPU session checks them and a row they fail
reports unsupported with the reason.  Sessions select *only* the target
accelerator in their options, so partial delegation is what the check
catches rather than being masked by a second accelerator.

The profiler (`enable_profiling = true`, `LiteRtCompiledModelGetProfiler`)
is the second witness: one profiled run per variant at the smallest size
names the kernel that did the multiply, and that name goes into the row.
**Profiling never touches a timed session** -- on the Metal GPU it waits on
every kernel and cut a 4 TFLOPS matmul to 0.4.

**Every timed batch ends with a wait for the accelerator**
(`LitertSession::sync()`, a read lock on the first output).  The GPU
accelerator's OpenCL path returns from `LiteRtRunCompiledModel` once the
work is *submitted* (`hint_waiting_for_completion: false` in its log), so
on a phone the one-inference probe timed a submission, `pickIters` sized the
batch for a run a hundred times shorter than the real one, and a 1 s budget
ran for 10 s at every 128 MB rung -- the activation test alone took six
minutes.  The batch mean was right (the queue back-pressures) but the
budget was not.  Metal waited already, so the desktop numbers did not
move.  The latency rows sync after *every* run (`syncEach`): the toll is
per piece of work handed over and taken back, not per submission.  The
activation test's noise floor is two timed batches of one session, not
two sessions: LiteRT compiles a graph the same way each time, and building
and uploading every constant twice was the other half of that six minutes.

## What the accelerator libraries do wrong, and how the backend stays up

Six faults in LiteRT 2.2.0's GPU accelerators would take the whole run
down, and a benchmark that dies to prove a point has proved the wrong one.
Each is fenced in `litertPlanFor()`, `litert_session.cpp`,
`litert_peak.cpp` or `block.cpp` with the fault recorded in the row's reason, so lifting
the fence when a release fixes it is a one-line change.  2.3.0 fixed three
of them in whole or part, re-tested on an M1 Pro and an arm64 emulator
(2026-10-11/14): those fences now apply to an ABI 1.0.0 runtime only
(`LitertRuntime::abi11`), and `NOTES.md` lists every gate.

- **Unsupported tensor types abort the process.**  The graph reader
  `CHECK`s that a tensor is fp32/fp16/int8/uint8/int4/int2/bool/int32
  (`object_reader.cc`) and glog aborts on anything else -- int16, bfloat16,
  float8 -- rather than declining.  Those formats are never sent to such a
  GPU.  2.3.0 declines bfloat16 and float8, and its refusal is the row; it
  declines an int16 FULLY_CONNECTED too, but in the sixteen-layer chain it
  took another operator whose input is int16 and aborted reading it, so
  `int16x8` is never sent to any GPU.
- **Blockwise int4 corrupts the heap.**  The weight conversion transposes
  the packed nibbles with an 8-bit 16×16 transpose microkernel
  (`xnn_x8_transposec_ukernel__16x16_reuse_dec_zip_neon`) that runs past the
  buffer; guard malloc catches it on the first model, a normal run dies some
  rungs later.  Per-row int4 goes through a different path and is safe, but
  it is not the format language models ship in, so the blocked format is not
  sent to the GPU rather than measured as something else.  Still so in
  2.3.0, through both pipelines.
- **A composite with a constant input aborts the process.**  The graph
  reader CHECK-fails on `CanReadValue(node_input_index)` (`object_reader.cc`)
  when a `STABLEHLO_COMPOSITE`'s operand is a constant tensor, which the
  block's decode form has (its K/V cache); the composite variant's decode
  rows are not sent to the GPU, its prefill rows are (except to WebGPU,
  below).  Still so in 2.3.0, whose IrModel pipeline answers NaN there
  instead.
- **The OpenCL accelerator crashes without an OpenCL library.**  On a
  machine with no `libOpenCL` at all (an emulator, a box without a driver)
  `libLiteRtClGlAccelerator` dereferences a null inside `strlen` when it
  compiles its first model instead of declining.  `litertUsableDevices()`
  brings the GPU environment up on its own first, reads which accelerator
  library registered, and when it is the OpenCL one requires an OpenCL
  library to be loadable before any model is sent.  2.3.0's runs on OpenGL
  ES there instead ("OpenCL not supported on this platform. Using OpenGL
  instead."), and the device is named after the API the probe's log says
  answered: "GPU via LiteRT (OpenGL)".
- **The Metal accelerator leaks a residency set per compiled model** and
  `IOGPUMetalCommandQueue` asserts on the 33rd ("command queue residency
  set limit of 32 exceeded").  The `enable_metal_residency_set` option does
  not stop it and neither does an autorelease pool; only a new command
  queue does, so on Apple the GPU environment is torn down and rebuilt
  every `kGpuModelsPerEnvironment` (24) compiled models, between sessions,
  for ~300 ms of Metal initialisation each time.  2.3.0 compiled 125 models
  in one environment, and keeps it.
- **The WebGPU accelerator reads the runtime's subgraph through the wrong
  layout.**  It carries its own copy of TFLite and reaches into the
  runtime's `tflite::Subgraph` (`TfLiteContext::impl_`) through it, and the
  two copies disagree on that class: in the ai-edge-litert 2.3.0 Linux
  wheel libLiteRt keeps its list of subgraphs at offset 0x248 and the
  accelerator reads it at 0x230.  What reaches in segfaults inside
  `LiteRtCreateCompiledModel`, in 2.2.0 as in 2.3.0.  Constant tensor
  sharing does, on any model, so `LitertSession::create()` never sends it
  there (its 8-bit kernels run without it); so does a
  `STABLEHLO_COMPOSITE`, prefill's included, so the block's composite
  variant is not sent there at all (`variantFence`).

Verify a new format or accelerator path under guard malloc
(`DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib`) before trusting a run
that merely completes: the int4 overrun completed several runs first.

**One more fault returns where those crash: the OpenCL accelerator never
converts an integer graph's inputs and outputs.**  ML Drift builds a
quantized model's GPU graph on float staging tensors (TFLite's
`quant_conversion_map_`), and the Metal and WebGPU `Invoke`s dequantize the
int8 inputs into them and quantize the outputs back (`DequantizeInputs` /
`QuantizeOutputs`); the OpenCL one, `ml_drift_delegate/delegate/
delegate_opencl.cc`, calls neither -- in v2.2.0, in v2.3.0 and on main as
of 2026-10-07.  So with int8 inputs and outputs the GPU computes from a staging
tensor nothing wrote, and the output keeps whatever its buffer held: an
Adreno 750 and a Mali-G710 both read 2.5 million ppm.  The one sign LiteRT
gives is `Failed to get buffer requirements for tensor` for each int8 input
and output (`compiled_model.cc`: the delegate registered its staging
tensors, so the model's own fall back to host memory), which Metal prints
too and answers right.  `resolveIo` gives those graphs float inputs and
outputs; the int8 check still runs first everywhere, so a release whose
OpenCL `Invoke` converts goes back to int8 without a change here.

## What the runtime says reaches the row

LiteRT logs through a process-wide logger, replaced once per runtime with
its sink logger so the console stays clean and every line reaches the run
log at LiteRT's own severity under `--verbose`.  TFLite's kernel errors take
a different road -- its error reporter, which is stderr -- and they arrive at
the *first inference* on the CPU, not at compile time ("input->type !=
kTfLiteFloat32 (BFLOAT16 != FLOAT32)").  So creation, environment setup and
the first `run()` of every session are wrapped in `ScopedConsoleMute
(Capture::Always)`, and `lastLines()` distils whatever came out into the
sentence the row quotes -- less the warnings the accelerator's sessions print
on their way to working (MediaTek's NPU stack warns on every one), and led by
LiteRT's count of what a compiler plugin took when it took less than the
graph (`partitionWords()`), which is the refusal a vendor's own lines can
leave out.  Later runs are bare: a mute is two `dup2` calls a
timed loop must not pay.  A refusal that arrives as "failed to prepare" is
reported as unsupported, not as an error: it is the runtime saying it has
no kernel for the format.

**Two things defeat the per-call mutes, both real on the desktop
`ai-edge-litert` wheels.** First, those wheels export *no* sink logger
(`LiteRtCreateSinkLogger` and friends are absent, like `LiteRtGetStatusString`
on Linux), so `installSink` no-ops and LiteRT's own logger writes straight to
stderr.  Second, the GPU delegates (WebGPU/Dawn especially) log from their own
worker threads -- weight upload, kernel compile -- *asynchronously*, between
and after the calls that spawned them, so no per-call scope can bracket it.
The result on an NVIDIA box was hundreds of lines a non-verbose run never
asked for.  The fix is one `ScopedConsoleMute` per **device** spanning its
whole benchmark (`litert_peak.cpp`), `stderrOnly` so the result table on
stdout stays visible while the vendor's stderr noise is discarded (or, under
`--verbose`, captured to the run log).  Every device's scope is muted, not
just the accelerators': a lost GPU's Dawn threads keep logging into the *next*
device's (the CPU's) scope.

**A lost accelerator returns success from invokes that do nothing.** A WebGPU
device that exhausts Vulkan's file descriptors (`VK_ERROR_OUT_OF_HOST_MEMORY`,
"Ran out of file descriptors") is lost, yet `LiteRtRunCompiledModel` keeps
returning `kLiteRtStatusOk`; the failure is reported only asynchronously on
the console ("[Device] is lost", "failed to invoke").  So the timed loop
divides real work by a no-op's time and would publish an impossible rate
(16 PFLOPS of fp32 conv on a mid-range GPU).  The device-scope mute therefore
*watches* for those phrases (`ScopedConsoleMute`'s `watch` list, `sawWatched()`);
the first test that trips it latches `deviceLost`, the rest of that device's
tests are skipped, and a `Warning` after the scope says the numbers already
shown for it are unreliable.  This is the only backend that needs it because
it is the only one whose device can die mid-run while still reporting OK.

**What ran the descriptors out was the timed batch.**  Dawn takes a fence
for every queue submission and recycles them only when the device is next
polled, which the WebGPU accelerator does when an output is read, and
NVIDIA's Linux driver holds a descriptor (`/dev/nvidia0`) for every fence:
on the RTX 5060 box a 500-run batch read once at its end took ~950, met the
process's limit of 1024, and lost the device in the gemm test's first
1024-wide rung.  So on WebGPU `timeRuns()` reads an output back every
`kWebGpuRunsPerRead` (64) runs; the pool stays at its high-water mark, and
the whole device's run then held under 270 descriptors, its gemm ladders
level from rung to rung.  The watch stays for whatever else can lose a
device.

**The loss does not stay inside this backend.**  Its environment -- the
Dawn device and whatever Vulkan objects and descriptors it leaked -- used
to live until the process ended, and on the RTX 5060 box a run that lost
the WebGPU device first then had every ONNX GPU provider fail after it:
the descriptors were gone for everyone.  `runAll()` now tears down each
device's environment as soon as its tests are done
(`litertResetEnvironment`), lost or not: nothing needs it afterwards, a
later run rebuilds it (`environmentFor`), and destroying the device is the
only thing that can return what it holds.  The count of open descriptors
before and after goes to the verbose log for every device, and into the
loss warning, so the next run of that scenario says whether the teardown
gave the process its descriptors back or whether the delegate leaked them
past its own device -- in which case nothing short of a new process helps,
and the WebGPU device should run last, or not at all.

## Reference readings, M1 Pro (LiteRT 2.2.0, macOS 26)

One run, 2026-09-16, after the fill/sync/fp16-constant changes; CPU rows
move ±15% between runs on a laptop (and more if anything else is
compiling), GPU rows ±10%.  The gemm rows are 2026-10-01's (macOS 27.0.1),
the sixteen-layer chain: against the single multiply, XNNPACK read 4-13%
more in a back-to-back pair of one build (inside its run-to-run spread) and
Metal up to 8% more in fp32, the same elsewhere; on sf1-ub's Threadripper
PRO 3955WX, XNNPACK fp32 went from 1.10-1.17 to 1.27-1.33 TFLOPS over two
interleaved pairs, the other rows within 5%.  The conv row is 2026-10-02's.

| row | GPU (Metal) | CPU (XNNPACK, 10 threads) |
|---|---|---|
| gemm fp32 / fp16 / fp16_acc32 | 4.25 / 4.66 / 3.43 TFLOPS | 488 GFLOPS / 967 GFLOPS / — |
| gemm int8_qdq / int16x8 | 4.67 "TOPS" (float kernel) / aborts | 2.43 TOPS / 1.24 GOPS |
| gemm int8_weight / int4_weight | 4.73 TFLOPS / heap overrun | 2.83 / 1.67 TOPS |
| error fp32 / fp16 / fp16_acc32 | 0.57 / 4690 / 388 ppm | 0.57 / 4690 / — |
| error int8_qdq / int8_weight / int4_weight | 10430 / 4692 / — | 9317 / 3918 / 4377 |
| conv3x3s2 fp32 / fp16 / int8 | 3.25 / 4.02 TFLOPS / 4.15 "TOPS" (float kernel) | 464 G / 922 G / 2.09 TOPS |
| block prefill fp16 s2048 / decode fp16 kv2048 | 4.34 TFLOPS / 102 GB/s | 0.85 TFLOPS / 101 GB/s |
| block fp16_composite prefill s512 / decode kv2048 | 4.33 TFLOPS / aborts (fenced) | 0.95 TFLOPS / 58 GB/s |
| activation softmax 32mb / 128mb | 92-117 / 122 GB/s | 111 / 116 GB/s |
| activation layernorm 32mb / 128mb | 138-203 / **36-39** GB/s | 16.4 / 16.9 GB/s |
| tensor_bw 8mb / 128mb | 484 / 142 GB/s | 261 / 115 GB/s |
| dispatch trivial / matmul_256 / create | 268 µs / 390 µs / 1.36 ms | 602 ns / 144 µs / 277 µs |

The int8_qdq race ties on both: XNNPACK and Metal lower a 1x1 CONV_2D to
the kernel FULLY_CONNECTED runs (`Fully Connected (NC, QS8, QC8W)`,
`convolution1x1(conv_wave_matrix)`), to the microsecond and the ppm, so it
settles at the first width and costs one more model per accelerator.

The Metal delegate's layer norm falls off a cliff at 128 MB -- the 7-op
decomposition over [8192, 4096] reads 36-39 GB/s on three runs where the
32 MB tensor reads 138-203 and softmax at the same size reads 122 -- which
is reproducible and therefore the row, not noise; the SiLU rows and every
8 MB row are fused or lost in the reference's spread and say so.  The
whole backend, both devices, took 6:46 here before the gemm chain, which
adds about six minutes (sixteen multiplies a dispatch); the time is the timed
budgets (1 s per activation/tensor size, 2 s per gemm/conv rung, 5 s per
block point, the ONNX and Core ML backends' figures), not the models.

## Reference readings, Pixel 7a (Tensor G2, Mali-G710, Android 16)

The user's phone through the Flutter app, GPU device only, LiteRT 2.2.0's
OpenCL accelerator; the CPU device (XNNPACK) was not run.  A debug (`flutter
run`) build, so its host-side times are not the device's -- the numbers are.

| row | GPU (OpenCL, Mali-G710) |
|---|---|
| gemm fp32 / fp16 / fp16_acc32 | 180 / 287 / 260 GFLOPS |
| gemm int8_qdq / int8_weight | 1.01 TOPS (wrong answer, see above) / 294 GFLOPS |
| error fp32 / fp16 / fp16_acc32 / int8_weight | 0.57 / 4690 / 388 / 4692 ppm (the M1 Pro's figures exactly) |
| conv1x1 fp32 / fp16 / int8 | 125 / 280 / 369 G |
| block prefill fp16 s2048 / decode fp16 kv2048 | 280 GFLOPS / 10.5 GB/s |
| block latency fp16 prefill s512 / decode kv2048 / kv8192 | 178 ms / 11.2 ms / 34 ms |
| activation softmax / layernorm (32 MB) | 10.1 / 7.8 GB/s (silu fused, unresolvable) |
| tensor_bw 8mb / 128mb | 17.5 / 14.9 GB/s |
| transfer h2d / roundtrip / d2h | 2.5 / 2.2 / 3.8 GB/s |
| dispatch trivial / matmul_256 / create | 0.67 ms / 2.5 ms / 6.1 ms |

Nine and a half minutes for the device: 129 s of model generation (the
debug build's unoptimised fills -- `peak_litert` is now compiled with `-O2`
in every configuration, and the run document's `build.config` says which
it was), 98 s of the accelerator's own load-and-compile (an int8 model of
128 MB takes it 10 s), 13 s of first inferences, and the rest the timed
budgets.

## Packaging

- **Android**: `app/android/app/build.gradle.kts` packages two
  `com.google.ai.edge.litert` AARs, `litert` (arm64: `libLiteRt.so`, 5.6 MB)
  and `litert-gpu` (`libLiteRtClGlAccelerator.so`, 3.3 MB), without the
  `litert-api` both depend on -- its Kotlin surface, a JNI library, Guava
  and Play's AI delivery client, none of which XpuPeak calls.  That AAR also
  carries LiteRT's `uses-native-library` list (OpenCL, FastRPC, the Tensor
  and MediaTek NPU system libraries), so the app's manifest repeats it,
  plus `libneuronusdk_adapter.10.mtk.so`, which LiteRT opens on a
  NeuroPilot 10 phone and its list leaves out.  NPU dispatch and
  compiler-plugin shims come from Google's Maven too, one AAR per vendor
  (`litert-npu-runtime-{qualcomm,google-tensor,mediatek}`), via
  `tools/fetch_android_libs.sh` (every vendor's) into the NPU modules
  under `app/android/npu/`, and the build packages whatever is staged
  there -- there is no other switch.  Play installs a module only on
  the chipsets of its device groups (`app/AGENTS.md`, NPU delivery), so a
  Play install carries one vendor's shims; every module lands in the app's
  one lib dir.  LiteRT lists the dispatch
  directory and loads the first `libLiteRtDispatch_*` it finds
  (`litert_dispatch.cc`, still so on main), so in a universal APK, which
  carries every vendor's, the lib
  dir is not what it is handed: `litertStageNpuVendor()`
  (`litert_peak.cpp`) reads `ro.soc.manufacturer` ("Google", "QTI",
  "Mediatek", "Samsung"), links the
  matching vendor's shims into `<support dir>/litert-npu/<Vendor>/` (the
  app passes the directory through `xpupeak_set_litert_npu_stage_dir`; links,
  remade at every launch, because the lib dir moves with every install) and
  that directory answers `litertNpuDir()`.  The shim names are not
  consistent (`libLiteRtDispatch_GoogleTensor.so` beside
  `libLiteRtCompilerPlugin_google_tensor.so`), so the match drops case and
  underscores.  An unknown SoC, one vendor, or no stage directory leaves
  the lib dir as before.  `litertUsableDevices()` still labels the device
  from the path in LiteRT's log rather than from what is staged, and
  records `ro.soc.model` as the device detail.  That listing is also why an
  app carrying shims extracts its native libraries at install
  (`useLegacyPackaging`): an APK's internal `lib/` path can be dlopen'd but
  not listed.  The Tensor module goes to G3–G6 (Pixel 8 and later), the
  chipsets LiteRT's Tensor compiler targets; a Tensor G2 (Pixel 7a) is not
  served.  The MediaTek module goes to every chipset its compiler plugin
  names (Dimensity 700-class MT6853 to MT6993, and the MT81xx tablets).
  MediaTek and Google Tensor runtimes are system libraries on the device,
  and Samsung's shims are published nowhere (LiteRT builds them from source
  against Samsung's own SDK), so an Exynos lists no NPU.  Qualcomm's is
  bundled, and the script stages it with the shims, one QNN build for both
  backends: `com.qualcomm.qti:qnn-runtime:2.50.0` from Maven Central (every
  Hexagon generation's Skel/Stub plus `libQnnHtp`, `libQnnSystem` and the
  86 MB `libQnnHtpPrepare` the JIT needs; 67 MB compressed, arm64 only),
  and Qualcomm's ONNX Runtime QNN plugin (`onnxruntime-android-qnn:2.6.0`,
  4 MB, which the app registers by soname when the APK carries it).  The
  Maven package has no `libQnnIr.so` / `libQnnSaver.so`, and none is
  needed: `QnnManager` opens libQnnIr only for the IR backend
  (`qnn_backend`, or a `dlc_dir`) and libQnnSaver only for
  `saver_output_dir`, none of which XpuPeak sets.  (2.2.0's Android compiler
  plugin was linked against both, and bionic refuses a library one of whose
  DT_NEEDED entries is missing; 2.3.0's links no QNN library, and on an
  arm64 emulator it loads without them.)
  `build.gradle.kts` refuses a Qualcomm set with any QNN library missing
  (`npuStagingProblem`), and on Android `litertUsableDevices()` opens a
  single vendor's shims itself before the probe, so a shim that cannot load
  is the device's skip reason in the linker's words (`dlopen failed:
  library "..." not found`).  QAIRT 2.50.0.260828 is the build
  LiteRT 2.3.0's shims were built against (`third_party/qairt/
  workspace.bzl` at the tag) and the one the ONNX plugin was validated
  against -- one runtime for both stacks, to be confirmed on a Snapdragon.
  The DSP's loader finds the Skel through `ADSP_LIBRARY_PATH`, which
  LiteRT points at the dispatch directory (prepending when the variable is
  already set); with
  the shims in a directory of their own, `litertStageNpuVendor()` sets it
  to the lib dir first.  NPU needs API 31+ and arm64.  MediaTek's runs:
  a Dimensity 7300 (MT6878, NeuroPilot 8.2) lists its APU through the Maven
  shims and runs fp32 (in a narrower type, by its numeric-error row), int8
  and int16x8; every session there costs ~15 s whatever its graph
  (`litertCreateFloorUs()` has why), which the ladders' compile predictions
  set apart.  Unverified on Snapdragon and Tensor silicon: the APK builds and
  packages every vendor's shims and QNN, every staged shim's DT_NEEDED
  resolves to a library in it or the platform's, and on an arm64 emulator
  the Qualcomm plugin loads and its `QnnManager` takes the 2.50 runtime as
  far as "No Snapdragon SOC detected"; the testers' runs are the proof.
- **Desktop**: `--litert-lib` at a pip wheel's `libLiteRt.{so,dylib,dll}`;
  the GPU accelerator and the Intel OpenVINO NPU dispatch sit beside it.
  Google's bucket (`storage.googleapis.com/litert/binaries/<version>/
  {macos_arm64,linux_x86_64,linux_arm64,windows_x86_64}/`) has the runtime
  and its GPU accelerator for each, the quickest way to try a release.
- **Verified on Android** with the CLI built against the NDK (root
  CMakeLists with `android.toolchain.cmake`, every other backend off) and
  pushed to an arm64 emulator beside the AAR's two `.so` files: every test
  runs on XNNPACK, the numeric-error rows match macOS bit for bit, the GPU
  is declined for lack of OpenCL, and the fp32 block is skipped by the
  memory gate on 4 GB.  The release APK builds with `litert-api` excluded
  and R8 told not to chase the AARs' unused Java classes.
- **iOS**: the same dlopen design, unlike ONNX Runtime, because Google
  builds LiteRT for iOS as plain dylibs meant for an app's `Frameworks/`
  directory (install name `@rpath/libLiteRt.dylib`, rpath
  `@executable_path/Frameworks`, iOS 15) and iOS will load a library that
  sits inside the signed bundle.  They are not on CocoaPods (the `LiteRTC`
  pod is the old Interpreter API, nightlies that stopped in June 2025);
  Google publishes them per version in its bucket,
  `storage.googleapis.com/litert/binaries/<version>/{ios_arm64,
  ios_sim_arm64}/{libLiteRt,libLiteRtMetalAccelerator}.dylib`, 8-13 MB each
  (the `litert_prebuilts.zip` beside them carries only the accelerator).
  The GitHub release's `CLiteRT.xcframework` (since 2.3.0, behind its Swift
  package) is a different build of the runtime: it exports no profiler
  (`LiteRtStartProfiler` and its kin), so a GPU row could not name its
  kernel, and the bucket's stay.
  `tools/build_ios_native.sh` fetches the version named by the vendored
  headers' tag (`third_party/litert/README.md`), caches them under
  `build-ios/litert/<version>/`, stages them in `app/ios/xpupeak_native/
  embed-{device,simulator}/`, and the Runner's embed phase copies the
  slice's two into `Frameworks/` and signs them with the app's identity
  (Google's device slice is unsigned).  The loader's iOS list is the one
  path `@executable_path/Frameworks/libLiteRt.dylib`; `dladdr` resolves it
  to the real directory, which is passed as `RuntimeLibraryDir`, and that
  is where the runtime looks for `libLiteRtMetalAccelerator.dylib` -- the
  two must share a directory, which is why they are not wrapped as
  framework bundles the way Google's own `ios_framework` Bazel target
  does (`libLiteRt.dylib.framework`, the layout of its 2.1.5 upload).  An
  App Store submission may want that wrapping (bare dylibs have drawn
  ITMS-90171); the app has not been submitted, so this is untested.  All 49
  entry points the backend resolves are exported by both 2.3.0 slices
  (438 `LiteRt*` symbols, the macOS bucket build's set), XNNPACK is built
  in, and the runtime's own search list on iOS is `libLiteRtGpuAccelerator`,
  `libLiteRtMetalAccelerator`, `LiteRtMetalAccelerator` (a framework's
  executable, the layout of the release's xcframework),
  `libLiteRtWebGpuAccelerator`, each joined to `RuntimeLibraryDir`.  The settings
  picker is fixed on iOS, as for ONNX Runtime: `--litert-lib` could only
  name a file the platform refuses to load.  `--no-litert` leaves the
  backend out of the framework; `XPUPEAK_IOS_LITERT_DIR` points at a local
  directory holding both slices.  No NPU device: Core ML is the route to
  the Neural Engine.  Verified on the iOS 27 simulator (iPhone 18 Pro):
  both devices probe and the full run completes on each, the CPU rows the
  host M1 Pro's and the GPU rows the translated host GPU's (fp16 gemm 2.9
  TFLOPS against 4.7 native); unverified on a device.  One simulator
  observation to re-check there: the Metal accelerator's simulator slice
  logs LiteRT's own `WARNING: [compiled_model.cc:1357] Failed to get
  buffer requirements for tensor` for the gemm and conv sessions' scalar
  and output tensors -- upstream falling back to host-memory requirements
  when its buffer context has none for a tensor of a fully delegated model.
  macOS prints it for the int8 sessions' inputs and outputs, the staging
  path above, and answers right; whether the simulator's lines were more
  than those is unchecked.  Those lines reach the run log at LiteRT's
  severity, as any of its warnings do.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  LiteRT specifics:

- **`litertFormatDims(format, plan)`** (`litert_model.cpp`, beside
  `litertPlanFor()`) is every format's dims on one accelerator, for gemm,
  conv, numeric error and the block.  The weight-only formats are
  dynamic-range quantization, whose graph's activations are fp32:
  `int8_weight` is `{dtype: fp32, weights: int8, quant: channel}`,
  `int4_weight` `{fp32, int4, block}`, `fp8_weight` `{fp32, fp8_e4m3,
  channel}`.  The full-integer ones are `quant: qdq` -- `int8_qdq` `{int8}`,
  `int16x8` `{int16, weights: int8}` -- like the ONNX rows of that name.
- **`acc` comes from the GPU's precision policy and nothing else.** Its fp16
  policy computes in fp16 throughout, so the GPU's `fp16` rows are `{acc:
  fp16}` (4690 ppm against `fp16_acc32`'s 388, on an M1 Pro and a Pixel 7a),
  and `fp16_acc32` is `{acc: fp32}`.  XNNPACK's fp16 is left at the default
  although it accumulates in fp16 on an M1 too (4690 ppm; 207 on a Zen 2):
  the kernel chose it, nothing asked, and the numeric-error row shows it.
- **gemm** adds `problem_size`, and `form` (`matmul` or `conv1x1`) where
  the int8 layers' spelling was raced.  The GPU's other raced choices (its
  8-bit kernels, its graph pipeline) stay in the description.
- **conv**: the format's dims and `layer`.  **The block**: the format's
  dims, `kv: int8` for `int8_kv`, `phase`, `context` and `form` --
  `explicit`, or `sdpa` for `fp16_composite` (`pointDims`).
- **The rest**: activation `{op, working_set}`, tensor_bw `{working_set}`,
  transfer `direction`, dispatch `workload` (`matmul_256` is
  `small_matmul`, and `session_create` is `model_create`, as Core ML's
  creation row is).
- **`revision` is 2** for `litert_gemm` (the sixteen-layer chain),
  `litert_conv` (the 3x3 at stride 2), and `litert_block_prefill` and
  `litert_block_latency` (the prompt through a seed), all since 3.0.1; 1
  elsewhere, with the reason beside each line.

## When You Change This Directory

- A new format: a `LitertFormat` value, its plan in `litertPlanFor()` (with
  any GPU fence), a row in `gemm.cpp`'s and `numeric_error.cpp`'s tables, a
  `storedValue` case if it stores codes.
- A new entry point: the X-macro in `litert_runtime.h`, checked against
  `nm -gU libLiteRt.dylib` -- and REQUIRED only if every path uses it.
- A new recipe: `litert_model.h` declares, `litert_model.cpp` builds
  through `Recipe`; keep the leading batch dimension and the runtime scalar.
- Update `third_party/litert` with `tools/update_litert_headers.sh <tag>`.
