# src/onnx — ONNX Runtime Backend Implementation

`OnnxPeak` class implementation: benchmarks run through ONNX Runtime
execution providers.  Built as `peak_onnx` static library.

This backend exists to reach **NPUs**.  Vendor neural accelerators (Qualcomm
Hexagon, Intel AI Boost, AMD XDNA, Apple Neural Engine) expose no ISA, no
kernel language and no dispatch API -- the vendor's AI runtime *is* the
lowest reachable level.  ONNX Runtime fronts all of them on every OS XpuPeak
targets, so an execution provider (EP) is a device here, as a
`cl_device_id` is in the OpenCL backend.

The rules this backend shares with the Core ML and LiteRT backends -- the
measurement shape, ladder bounds, memory gates, the placement guard, the
read-back, the answer check, decode bytes, races, statuses -- are
`include/common/AGENTS.md` § ML runtimes.  This file says how ONNX Runtime
differs; the reasons, and what was measured, sit in comments beside the code.

## Quick Lookups

- Looking for the main class (`OnnxPeak` ctor, `runAll`, inventory, EP table)? → `onnx_peak.cpp`
- Looking for how the runtime library is found/loaded, or how `--onnx-lib` picks one? → `onnx_runtime.cpp` + `onnx_runtime.h`
- Looking for plugin providers (`--onnx-ep`), their registration on the environment and the OrtEpDevice enumeration? → `onnx_plugin.cpp` + `onnx_plugin.h`
- Looking for the Windows ML catalog (`--onnx-winml`), which installs vendor providers from the Store? → `onnx_winml.cpp` + `onnx_winml.h`
- Looking for session creation / per-EP options / the CPU-fallback guard / the crash fence / the device-loss latch? → `onnx_session.cpp` + `onnx_session.h`
- Looking for where the thread that runs a CPU provider's graphs is placed? → `onnx_threads.cpp`
- Looking for how models are built without protobuf? → `onnx_model.cpp` + `onnx_model.h`
- Looking for the probe every matmul-shaped test consults? → `onnx_probe.cpp` + `onnx_probe.h`
- Looking for why a provider has no row of a quantized format or of fp16, or where an fp16 row's `acc` comes from? → `proof.cpp`, and *The arithmetic is proven* below
- Looking for the MatMul benchmark? → `gemm.cpp` (+ `gemm_setup.cpp`, shared with the probe)
- Looking for the convolution benchmark? → `conv.cpp`
- Looking for the host-transfer benchmark? → `transfer.cpp`
- Looking for the dtype-accuracy benchmark and the answer checks? → `numeric_error.cpp`
- Looking for the transformer-block benchmark? → `block.cpp`
- Looking for the main-memory / dispatch-overhead benchmarks? → `memory_bandwidth.cpp`, `dispatch_latency.cpp`
- Looking for the iteration cap, the plateau rule, the compile caps? → `onnx_peak.h`
- Looking for the vendored C API header? → `third_party/onnxruntime/`

## Key Files

| File | Purpose |
|------|---------|
| `onnx_peak.h` | The backend's declarations: `OnnxPeak`, `onnx_ep_info_t`, the ladder constants (`kOnnxPlateauGain`, `kOnnxMaxCreateUs`, …), the runtime and plugin-library status. The public entry header, `include/onnx/onnx_backend.h`, declares `onnxBackend()` and the setters the app calls -- `onnxSetLibraryOverride()`, `onnxSetEpLibraries()` with `OnnxEpLibrary`, `onnxSetWinml()` |
| `onnx_peak.cpp` | `OnnxPeak`: `applyOptions()` (takes `--max-time-ml-gpu`), `runAll()`, `enumerate()`; `kEpTable` -- the EP → log-label/type map -- and `onnxAvailableEps()`; `onnxDescribe()`, each device's description; `onnxBackend()`, the registry's entry |
| `onnx_runtime.{h,cpp}` | `ortRuntime()` -- dlopens the runtime and resolves the `OrtApi` table; the runtime setup, fixed for the process by the first runtime that loads: `onnxSetLibraryOverride()` (`--onnx-lib` / the FFI setter, kept in an `xpupeak::RuntimeLibrary`), `onnxSetWinml()`, `onnxPendingSetup()` (a choice waiting for the next start); `onnxLoadDiagnostic()`; the Windows search (the runtime beside the Windows ML catalog, then the system's by absolute path); `XPUPEAK_ONNX_STATIC` swaps the dlopen for a direct `OrtGetApiBase()` call on iOS |
| `onnx_session.{h,cpp}` | `onnxEnv()`, `onnxCreateSession()` (its flags are documented in the header), `onnxStatusText()`; per-EP options (`appendProvider()`, `genericEpOptions()`), the CPU-fallback guard and the placement guard; `onnxDeviceLost()` / `onnxFailureStatus()`; `onnxProviderFenceReason()`; `onnxNonFiniteReason()`; `onnxHeldBytes()` and `onnxDeviceMemoryShortfall()`; `onnxCollectExecutedOps()` and the fusion judgement (`onnxOpsRanQuantizedMatMul()`); `onnxDtypeUnsupportedReason()` |
| `onnx_threads.{h,cpp}` | `OnnxCallerPin` -- on a CPU provider, the thread that calls `Run()` pinned to the CPUs ONNX Runtime's intra-op pool leaves free |
| `onnx_coreml_plan.{h,cpp}` | The CoreML provider's compute plan, parsed from the lines it logs under `ProfileComputePlan=1`, and the 5%-of-cost judgement; pure string handling, no Apple headers |
| `onnx_plugin.{h,cpp}` | Plugin execution providers (ORT 1.22+): `onnxSetEpLibraries()`, `onnxSyncEpLibraries()` (called by `onnxEnv()`), `onnxPluginDevices()` (one device per `OrtEpDevice`), `onnxAppendPluginDevice()` (the `_V2` append), `onnxSplitByAdapter()`, `onnxAttachBuiltinHardware()` |
| `onnx_winml.{h,cpp}` | Windows ML's execution-provider catalog through the flat C API of `Microsoft.Windows.AI.MachineLearning.dll`, dlopen'd: enumerate, install from the Store, read each provider's library path |
| `onnx_model.{h,cpp}` | `OnnxGraph` -- emits ONNX protobuf directly; `reduceRows()` and `OnnxReduceView`; the model recipes (`onnxMatMulModel()`, `onnxQdqMatMulModel()`, `onnxWeightOnlyMatMulModel()`, the `onnxResident*Model()` family, `onnxBlockModel()`, `onnxTransferModel()`); `OnnxLiveShape` / `OnnxLiveSeed`; `onnxFloatScalar()` and float4 (fp16, bf16 and fp8 are `include/common/float_formats.h`); `onnxOpsetForDtype()` / `onnxMinOrtApiForOpset()`; `onnxQuantScaleFor()` |
| `onnx_probe.{h,cpp}` | `onnxProbeGemmCache()` -- the 32³ probe: per variant, which quantization scheme fuses and which live shapes build; `onnxPrefersRank4Reduce()`, `onnxGemmReduceView()`; the streaming-width probe (`onnxStreamDtype()`, `onnxStreamBps()`, `onnxFp32Narrowed()`); the fold record (`onnxGemmFolded()`); `onnxEpViable()` |
| `gemm_setup.{h,cpp}` | The variant table (`onnxgemm::Variant`), quantization schemes (`schemesFor()`), operand generator and resident-session builder shared by `gemm.cpp`, `onnx_probe.cpp` and `proof.cpp` (`makeSetup()`; over given operands, the product whole, `makeProductSetup()` / `makeConvProductSetup()`); `liveShapesFor()`, `ladderShapes()` |
| `proof.cpp` | What a provider's answer shows of its arithmetic, by the probes of `include/common/arith_proof.h`: `OnnxPeak::proof()` (a quantized format's exact arithmetic, per gemm variant and live shape), `unprovenAnswer()` (why such a rate row is skipped), `runningTotal()` / `convRunningTotal()` (the type the products of 16-bit activations are added up in), `weightOnlyKernel()` (whether a weight-only kernel multiplied integers), `proveArithmetic()` (all of them, as a device opens); `onnxWidenedReason()` (why a 16-bit float row is) |
| `gemm.cpp` | `runGemm` (`--gemm`) -- `gemm`: the sixteen-layer chain over a doubling width ladder (NVFP4 alone a single multiply), then tall rungs where the square ladder fell off (`kTallCliffShare`), one row per arithmetic type.  fp32, fp16, bf16, fp8 e4m3/e5m2, fp4 e2m1 and nvfp4 in flops; int8 QDQ in `ops`, as MatMul layers and as 1x1 convolutions, the faster reported (`kIntVariants` says why).  The weight-only formats are probed and have no row (`gemm_setup.h`) |
| `conv.cpp` | `runConv` (`--convolution`) -- one row per type, fp32 and fp16: the 3×3 at stride 2 races the 1×1 (`kShapes` says why stride 2, and why no bf16), swept over feature-map size |
| `memory_bandwidth.cpp` | `runMemoryBandwidth` (`--global-memory-bandwidth`) -- `read`: a GEMV against a resident weight on `ml_stream.h`'s plateau ladder, fp16 and fp32 × MatMul and 1x1 convolution raced (fp32 dropped where `onnxFp32Narrowed()` says it is held at half width) |
| `transfer.cpp` | `runTransferBandwidth` (`--transfer-bandwidth`) -- h2d swept, round trip, d2h |
| `numeric_error.cpp` | `runNumericError` (`--numeric-error`) -- relative RMS error per format vs an fp32 CPU-EP reference, in ppm: one row per gemm row but `nvfp4`, `int8_qdq` reading the spelling gemm's race won, and one per block weight format (`int8_weight`, `int4_weight`); the answer checks behind every rate row (`OnnxPeak::answerCheck` / `wrongAnswer`, per provider and label, plus `fp32_conv1x1` / `fp16_conv1x1` for the convolution rows) |
| `block.cpp` | `runBlock` (`--transformer-block`) -- one fixed decoder block at each precision a model ships in (`kVariants`), one row per format: `transformer-block.prefill` at 512 tokens, `transformer-block.decode` at 2048 of context; `variantFence` |
| `dispatch_latency.cpp` | `runDispatchLatency` (`--kernel-launch-latency`) -- `roundtrip`: a trivial `Mul` raced against a small matmul at the stream probe's width |

## Identity and description

Each provider's device is described once, by `onnxDescribe()` in
`onnx_peak.cpp`, called by both `enumerate()` and `runAll()`'s
`beginDevice()` (include/common/AGENTS.md § What a backend describes at
`beginDevice()`).

**Who it is** (read by `include/common/hardware_link.h`): a CPU-class
provider is the host, an NPU-class one -- QNN's HTP, Vitis AI, CoreML,
OpenVINO's NPU, a plugin's NPU, all typed `npu` (`classRank()` ranks them
with the accelerators) -- the SoC's NPU, QNN's GPU the SoC's GPU
(`identity.socGpu`), and NNAPI the SoC, on no one unit it names.  A GPU is linked by the hardware device the runtime pairs with it: a
plugin device's own, and a built-in provider's where the environment pairs
exactly one (`onnxAttachBuiltinHardware()`) -- its PCI ids and vendor
(`facts.vendor_name`), and from its metadata the CUDA plugin's
`pci_bus_id`, DXGI's `LUID` and OpenVINO's `DEVICE_PCI_INFO`, `DEVICE_UUID`
and `DEVICE_LUID`.  Two built-in GPU providers choose an adapter of their
own when several are paired:

- **DirectML is one device per adapter** (`onnxSplitByAdapter()`, called by
  `onnxAvailableEps()`): each session passes `device_id` = the hardware
  device's `DxgiAdapterNumber` (`onnx_ep_info_t::dxgiAdapter`), which is what
  ONNX Runtime's own DirectML factory does with that device.  The second is
  "DirectML #2" in the log, its `epDevice` "GPU#2" keying the probe memos.
- **WebGPU takes Dawn's high-performance adapter** whatever device it is
  created for, and only one per process, so it stays one device, attached to
  the one discrete GPU where exactly one is, and to none otherwise.

**What it is called** (`onnxHardwareName()`): the hardware device's
`Description`, which ONNX Runtime has on Windows, or OpenVINO's
`FULL_DEVICE_NAME`; else the NPU's unit name or the kind's plain word
(include/common/hardware_names.h).  An NPU with no hardware device has its
provider's vendor (`onnxNpuVendor()`).  `onnx_ep_info_t::displayName` is the
provider, for notes and log lines alone.

**How it is reached** (`software`): `provider` and ONNX Runtime's `version`
-- the runtime is part of what is measured, since one provider's rows move
between releases; a built-in OpenVINO's `device_type` as its `accelerator`;
a plugin provider's own version as its `driver`, and no driver for a
provider the runtime has built in.

**Properties**: a plugin device's metadata, the only inventory an NPU
offers, less `onnxDescribe()`'s `kHidden`.  A built-in provider has none.

## The runtime is dlopen'd, never linked (except on iOS)

Only `OrtGetApiBase` is resolved by name; everything else comes through the
`OrtApi` table it returns.  A machine without ONNX Runtime gets a one-line
"library not found" note and no rows.  The build needs only the vendored
header (`third_party/onnxruntime/`, pinned to the release in its
`ORT_API_VERSION`); `onnx_runtime.cpp` asks for the API version the loaded
runtime's `GetVersionString()` names, in one call, and accepts nothing older
than `kMinApiVersion`.

**Choosing a runtime.**  `--onnx-lib PATH`, `xpupeak_set_onnx_library()` on
the C ABI (the GUI's settings screen), then the platform's conventional
names.  A named library is authoritative: if it will not load, the backend
reports itself unavailable rather than falling through to whatever else is
installed.  The LiteRT and WebGPU backends choose theirs the same way,
through the same `xpupeak::RuntimeLibrary` (`include/common/runtime_library.h`).
`onnxLoadDiagnostic()` carries the reason and `onnxRuntimeStatus()` packages
it for a UI.

**One runtime setup per process.**  The library, the Windows ML switch and
the Windows ML folder are one setup: the catalog's folder can choose the
runtime and decides which providers join it.  The first runtime that loads
fixes it for the process; until then a choice applies at the next
`ortRuntime()`, and from then on `onnxSetLibraryOverride()` and
`onnxSetWinml()` record a choice that `onnxPendingSetup()` reports (the
status's `pendingRuntime`, a listing's info line, a run's notes, the GUI's
"Next launch" block).  Two runtimes never share a process: a provider
library stays bound to the runtime that loaded it, and runtimes crash
releasing their environment.  So `onnxEnv()` creates the process's one
environment and never releases it (`onnx_session.cpp` has the faults), and
a change of plugin libraries is synced onto it.  On desktop each scan and
each run is a worker process of its own (`include/common/run_workers.h`),
which loads the setup afresh, so a change applies to the next one there.

**iOS is the exception** (`XPUPEAK_ONNX_STATIC`): the official pod ships a
static framework and iOS loads no library outside the app, so the runtime is
linked in, `OrtGetApiBase` is called directly, and the override does
nothing.

**Never `dlclose` the runtime**, nor a file that turned out not to be one
(`include/common/dynlib.h` has the exit crash).

## Plugin providers: a library registered on the environment

Since ONNX Runtime 1.22 a provider can ship as a separate library exporting
`CreateEpFactories`, registered on the environment by path; the runtime
enumerates every hardware device it serves (`GetEpDevices`, one
`OrtEpDevice` per provider × device), and a session attaches to one with
`SessionOptionsAppendExecutionProvider_V2`.  Qualcomm's QNN provider exists
only in this shape now.  `--onnx-ep NAME=PATH` (repeatable; the FFI's
`xpupeak_set_onnx_ep_libraries`) names libraries, `--onnx-winml [PATH]` adds
the catalog's.  The API is gated on `rt.apiVersion >= 22`.  `onnx_plugin.cpp`
holds what differs from a built-in provider:

- **Registration is on the environment, and stays live.**  `onnxEnv()` syncs
  the configured set onto the one environment when it creates it and
  whenever a change between runs bumps `onnxEpConfigGeneration()`
  (`onnxSyncEpLibraries()`: unregister what went, register what came, ahead
  of the Windows ML providers).  No session may be alive then.
  `onnxEpLibraryStatus()` is what the environment registered.
- **The devices come from the runtime, not from a table.**  Each
  `OrtEpDevice` is one `onnx_ep_info_t` with `epDevicePtr` set and `epDevice`
  a label ("NPU", "GPU#2") that keys the probe memos with the library
  (`epIdentity()`): a plugin can serve the device a built-in provider of the
  same name does, as a different build.  The log label is `kEpTable`'s
  only when the device is the one the table means.
- **The append is the V2 one** (`onnxAppendPluginDevice()`), with the same
  options as a built-in provider (`genericEpOptions()`).  A plugin XpuPeak
  has no wiring for runs with its defaults -- a person named that library --
  and the fallback guard still applies.
- **Its shared allocators are replaced after its tests** (`runAll()`): they
  outlive every session, and a provider run later would find the device's
  memory spoken for.

### The Windows ML catalog

On Windows 11 24H2 the vendor providers are Store packages that Windows ML
installs; `onnx_winml.cpp` dlopens `Microsoft.Windows.AI.MachineLearning.dll`
-- named by `--onnx-winml PATH` (the file or its directory), else found
beside the loaded runtime or the executable -- whose flat C API says which
providers fit, installs them and returns each library's path.  Every
certified provider joins the plugin set under the catalog's own name.  **A
library added by hand stands for the catalog's copy of its provider**, and
its status carries `replaces`.

The DLL is not shipped: `tools/fetch_winml.ps1` stages Microsoft's NuGet
package, and with a directory given to `--onnx-winml` and no `--onnx-lib`,
the `onnxruntime.dll` beside the catalog becomes the runtime
(`winmlDefaultRuntime()`) -- which is why the catalog is part of the runtime
setup.  A runtime loaded by path gets its directory on the DLL search
(`searchBesideRuntime`), since it delay-loads `DirectML.dll` and a failed
delay-load is a structured exception, not a refusal.  Installing is a
download, so the catalog is opt-in, and a status query never resolves it
(`onnxWinmlResolved`, `onnxWinmlGeneration()`).  Off Windows it does
nothing, and the status says so.

## Sessions

Every session comes from `onnxCreateSession()` (`onnx_session.cpp`), inside
an `xpupeak::MlBuild` (`include/common/ml_build.h`), without which it
refuses to build; its flags -- `keepConstantsUnfolded`, `profile`,
`keepQdqUnfused`, `verifyPlacement`, `keepQdqInPlace` -- are documented in
`onnx_session.h`.

- **The CPU-fallback guard.**  Every non-CPU session sets
  `session.disable_cpu_ep_fallback=1`, so a graph the EP cannot take whole
  fails session creation and the row reports `Unsupported` with the
  runtime's message.  It works at ORT's partitioning level: a provider that
  accepts a node and falls back internally is invisible to it.  The CPU
  provider's row (always enumerated, always last) and the `fp32`
  numeric-error row (an fp32 graph computed narrower) are the cross-checks.
- **The placement guard, for the CoreML provider.**  Core ML moves work off
  the Neural Engine without telling ORT, so that provider is registered
  with `ProfileComputePlan=1` (ORT 1.20+), the plan it NSLogs is captured
  (`ScopedConsoleMute(Capture::Always)`), and `onnx_coreml_plan.cpp` judges
  it by the Core ML backend's rule.  The probes skip it
  (`verifyPlacement=false`): Core ML keeps work that small on the CPU.  A
  refusal sets `OnnxSessionResult::offDevice`, which a ladder climbs past
  below its first measured rung (`kOnnxOffDevicePatience`).  An OS with no
  `MLComputePlan` leaves the session unverified.
- **Per-EP options live in one place**, `appendProvider()`: they are part of
  what is measured (CoreML's `MLComputeUnits`, QNN's HTP backend,
  OpenVINO's `device_type`).  `genericEpOptions()` serves the providers
  registered by name and string key/values (CoreML, QNN, OpenVINO, VitisAI,
  NvTensorRtRtx, XNNPACK, DML, WebGPU); CUDA, TensorRT, ROCm and MIGraphX have
  typed structs and their own append calls.  A provider matching neither is
  reported unsupported, never run with defaults.  The CPU EP registers
  nothing and keeps its fallback.
- **Every session disables `MatMulAddFusion`**, which turns MatMul + Add
  into a `Gemm` that several NPU providers lack, and caps TensorRT's
  `trt_max_partition_iterations` at 1: under the fallback guard a partial
  claim fails like a refusal, so the search for one only costs time.  When
  a provider declines a graph, check what ORT rewrote it into before
  concluding it lacks the operator; `--verbose` opens the runtime's log,
  and the viability probe's sessions log there which provider took each
  node (`OnnxPlacementLogGuard`).  A provider that takes only the graph as
  authored runs at `ORT_DISABLE_ALL` (`onnxProviderNeedsUnoptimizedGraph()`:
  Windows ML's Compute Graph provider), and its devices say so; one that
  compiles only a model on disk gets its bytes in a temporary file
  (`onnxProviderNeedsModelFile()`, the same provider), removed once the
  session is built.
- **The runtime's log reaches the run log.**  The environment is created
  with `CreateEnvWithCustomLogger` (`ortLogMessage`) at INFO, and the
  callback applies the current run's verbosity.  Console output from
  provider registration (the XNNPACK EP's schema spam) is muted.
- **The CoreML provider fills Core ML's compile cache**, so `runAll()` calls
  `xpupeak::purgeCoreMLCompileCache()` (`include/common/coreml_cache.h`)
  after each provider.

## Statuses, device loss and crash fences

- **`onnxFailureStatus()`** is the one place a runtime's reason becomes a
  row's status: `Unsupported` by default, `Error` for a device failure.  Use
  it wherever a runtime-produced reason is filed.  `onnxStatusText()` never
  returns an empty reason, and a null session is a failure whatever the
  status says.
- **A lost device is latched** (`onnxDeviceLost()`), set from
  `onnxStatusText()` and from the ORT logger above its verbosity filter (the
  WebGPU EP announces a loss at INFO).  `runAll()` clears it per provider,
  and the first test that trips it skips the rest of that provider's tests
  with one `Error`.  Only a provider with a device of its own is subject to
  it (`deviceType != Cpu`), since the latch is process-wide.  The ladders
  (gemm, conv, the block) drop a size or point timed while the latch went
  up: a run the device was lost under can still return success.
- **A graph a provider crashes on rather than declines is never built.**  A
  fault a format provokes anywhere is fenced in `onnxProviderFenceReason()`,
  which the gemm probe asks before building a variant (so every test that
  consults the probe inherits it) and the accuracy row asks again; a fault
  only one test's graph provokes is fenced in that test (`variantFence()` in
  `block.cpp`).  The row's reason names the fault.  `NOTES.md` § ONNX Runtime
  backend lists each fence -- the TensorRT for RTX, TensorRT, DirectML and
  Windows ML Compute Graph ones, and the `nvfp4` accuracy row -- with what lifting it takes.
- **A probe that ends the process costs its data type, not the device.**  The
  32³ probe runs as each device opens, before any Benchmark, and each
  variant's builds are one `Peak::riskyStep()` ("probing fp8_e4m3"): on
  desktop a worker that dies there is started again with the step armed, and
  the variant reads as a fenced one does, its reason saying how the process
  ended.  An unfenced fault therefore costs a worker, not the run; a fence is
  still what keeps the graph from being sent at all.  The arithmetic probes
  (`OnnxPeak::proveArithmetic()`) are steps of the same kind, right after it.

## Models

`onnx_model.cpp` writes the ONNX wire format by hand.  Weights are
initializers, so a provider sees them as model weights it may pre-pack.

- **Opsets are per model and never bumped globally.**  Every recipe declares
  its own, default 17 -- what ONNX Runtime 1.17, `kMinApiVersion`'s oldest
  runtime, understands -- so a newer datatype fails its own row on an old
  runtime and nothing else.  `onnxOpsetForDtype()` maps a type to its opset,
  `onnxMinOrtApiForOpset()` an opset to the oldest runtime that parses it;
  a recipe calls `setOpset()` before adding any node, and the IR version
  follows the opset in `build()`.  `onnxBlockModel()` raises the opset for
  its fp16 dequantize scale (19) as well as for its datatype.
- **Never emit `ReduceMax` directly** -- call `OnnxGraph::reduceMax()`, which
  spells the axes as opset 18 moved them.
- **`onnxDtypeUnsupportedReason()`** gates gemm and numeric error alike: the
  opset a type needs, and for a quantized type `QLinearMatMul` cannot carry,
  a runtime (1.18+) that honours `disable_specified_optimizers`.
- **A model is a protobuf message, and protobuf stops at 2 GiB**, so gemm
  caps its operands at `kProtobufCeiling` beside the memory budget.
- **Graphs avoid optional operator behaviour.**  Under the fallback guard one
  declined node fails the session: no broadcasting (the XNNPACK EP refuses
  it), and one matmul per dispatch against a weight (the Neural Engine
  refuses a chained program).  When a graph runs on one provider and not
  another, suspect optional behaviour before the operator.
- **The block's weights are half the GEMM range** (`blockWeights`), so its
  SwiGLU and 5504-deep down projection stay inside fp16.

## Throughput graphs: what ONNX adds

- **Live shapes.**  ORT's folding switch cannot stop a vendor compiler
  evaluating a graph of constants, so the runtime scalar enters *in front
  of* the work in one of four `OnnxLiveShape`s (`onnx_model.h` has the
  table): `ResultScaled` (free, foldable), `OperandScaled`, `Add0`,
  `QdqAdd0` (QNN's HTP refuses a bare add on quantized codes).
  `liveShapesFor()` lists them most preferred first, and the 32³ probe keeps
  every one that builds, fuses where the row needs fusion, and runs the
  multiply at the row's own width.  A single multiply walks the kept list in
  order and drops to the next on a detected fold; a chain walks it live
  first, `ResultScaled` last, and applies the shape to a 64-wide seed
  (`OnnxLiveSeed`).  The block and conv graphs scale their resident
  activations before the work, `OperandScaled` under another name.
- **The width check reads the kernel's input type**
  (`onnxCollectExecutedOps()`'s `opInType`, `onnxProfileTypeName()`), never
  a count of casts.  A widening shape is a second choice; where it is the
  only one the variant stays `ok`, since its graph runs, and names the width
  (`ranWider`), which gemm skips its rate for (`onnxWidenedReason()`).
- **Folding is detected on work**: a rung's time less what the probe's own
  graph cost one run (`OnnxProbeResult::probeUs`).  Work under
  `kFoldWorkFloor` of that charge computed nothing, and eight times the
  arithmetic must cost at least twice the time.
- **QDQ graphs** keep every scale a build-time constant (TensorRT commits to
  integer arithmetic only on a scale it can see), nothing between a
  dequantize and its matmul, and a dequantize after the output quantize
  (TensorRT refuses the short form).  The resident gemm needs
  `keepConstantsUnfolded`; a float8 graph needs `keepQdqUnfused`, since the
  QDQ selector's `QLinearMatMul` is integer-only (`onnxQdqFusionIsLegal()`);
  the block holds QDQ propagation off (`keepQdqInPlace`) and keeps its W8A8
  scales fp32, with fp16 casts outside the Q/DQ pattern.
- **The reduction.**  `reduceRows()` reduces in an `OnnxReduceView`: 2-D, a
  rank-4 view for a provider that refused the 2-D form
  (`onnxPrefersRank4Reduce()`), or `TwoStep` to one value, which only
  `gemm` takes, only on a live shape, and only where
  `onnxGemmReduceView()` raced it faster.  A provider with a bf16 matmul but
  no bf16 `ReduceMax` gets the product cast to fp32 before the reduction,
  lazily, and the row says so.
- **`numeric_error.cpp` uses the plain, non-resident models**: it needs the
  whole answer, not a reduction.

## Verifying what ran

The fallback guard proves where the work ran, not *as what*: a provider that
will not fuse DequantizeLinear/MatMul/QuantizeLinear dequantizes and
multiplies in floating point.  So the quantized rows profile one run
(`onnxCollectExecutedOps()`) and judge it inverted -- they look for the
failure, a bare floating-point `MatMul` beside the dequantize nodes
(`onnxOpsRanQuantizedMatMul()`), since a whole-graph compiler names its
kernel with an opaque hash that never reaches a row.  No single int8 scheme
fuses everywhere, so the probe tries signed activations, then unsigned
(`schemesFor()`), before the sweep and keeps the one that fused; the row
names it.  The block counts instead (`quantizedMatmulsFused`): its attention
matmuls are meant to stay float, so a single bare `MatMul` proves nothing
there.  `numeric_error.cpp` applies the same check and schemes.

That is a first filter.  A graph that passes it has shown that no kernel
admits to a float multiply, and for an opaque one nothing more.

## The arithmetic is proven

A provider's answer says what it multiplied (`proof.cpp`), and is asked once
per device, format and live shape:

- **gemm times a quantized row only in a live shape whose answer is the
  format's exact arithmetic** (`unprovenAnswer()`): int8, both fp8s, fp4 and
  `nvfp4`, each int8 spelling by itself.  A shape that fails leaves the
  ladder's list, not the probe's cache, which the block and the accuracy
  rows read too; with none left the row is `Unsupported`, as is one whose
  probe could not be built or run.  Its accuracy row stays.
- **An fp16 or bf16 rate needs its multiply at that width**
  (`onnxWidenedReason()`): skipped where the provider is the host CPU and
  that has no such arithmetic, and where the runtime's profile says the
  kernel consumed a wider type.  Both are asked because neither covers the
  other: ONNX Runtime 1.30 reports fp16 inputs on a CPU that has to widen
  them, and 1.32 casts to fp32 on an M1 Pro that does not.
- **An fp16 or bf16 row takes `acc` from its running total**
  (`runningTotal()`, in the live shape gemm times; `convRunningTotal()`, per
  convolution shape), accuracy rows included.  Its text claims the operands
  and the total (`xpupeak::totalClause()`), never the width of the multiply.
- **The block's prompt follows the same rules**: `int8_qdq` and `fp8_e4m3`
  only where their projections' graph is proven -- `OperandScaled`, in the
  scheme its own probe fused, a proven one taken over another -- and fp16 and
  bf16 not where `onnxWidenedReason()` gives one.  The token beside it makes
  no claim of arithmetic: it counts the bytes its format stores, is worded
  for that (`Variant::stored`), and stays.
- **A weight-only prompt and its accuracy row say what the kernel did**
  (`weightOnlyKernel()`, `xpupeak::nameWeightOnly()`).  No check product asks
  it of MatMulNBits, which scales the activations block by block, so the size
  of its answer's error against fp16's does.  One that multiplied floats takes
  the `acc` of its own graph.
  A total that could not be read publishes the row and says so.
- **A probe is the row's own graph over other operands**, the product
  returned whole (`wholeProduct` on the `onnxResident*Model()` recipes), so
  a change to a timed operator is made to the probe's.
- **They run as the device opens** (`proveArithmetic()`), each a
  `riskyStep()`, and answer from memory inside a Benchmark.  A rate test that
  asks for a new one adds it there.
- **What the probe cannot see**: products that cancel exactly never leave a
  kernel's range.  The CPU provider's integer kernels on an x86 CPU without
  VNNI add pairs of products in 16 bits, so they are proven here and still
  saturate on full-range weights, which `int8_qdq`'s accuracy row shows.

## Ladders: what ONNX adds

- **gemm and conv** climb while each size beats the best by
  `kOnnxPlateauGain`, with `kOnnxPlateauStrikes` sizes of grace
  (`onnx_peak.h` has the evidence); every graph's compile, the
  block's included, is capped at the chain's (`kOnnxMaxCreateUs`), where
  Core ML and LiteRT cap their other graphs lower.  A chain whose
  square ladder fell more than 10% under its best at a wider rung
  (`kTallCliffShare`) then tries tall rungs -- half its best width fed four
  times the rows, doubling while they gain.
- **The block** on a GPU predicts a format's 512-token prompt from a
  64-token scout, never a row, unless another format's rate leaves
  `kBorrowedRateMargin` of room under the cap (`firstPromptRate`).  Its
  builds are predicted from the format's 64-token build -- that scout, or a
  quantized format's fusion probe (`pointPlan`) -- and the prompt with fp32
  float parts from the fp16 form's; a float format off a GPU has none, and
  its points are first builds.
- **`transfer-bandwidth`**: `h2d` reports its largest size, and counts as a
  copy only where the time grew with the tensor; `roundtrip` is one
  measurement at the smallest size, and `d2h` the round trip less a third
  graph that does everything but ship the result home.  Tensors are
  `[rows, kOnnxTransferCols]`, never flat, and a graph that only needs a
  small output gathers one element rather than reducing.
- **The streaming width is measured** (`onnxStreamDtype()`): the dispatch
  matmul takes whichever of fp16 and fp32 the provider streams faster, and
  tries the other where that one is refused; `onnxFp32Narrowed()` says when
  fp32 is held at half width, which the memory test and the block's fp32
  decode read.  The memory test races the two widths itself.
- **`numeric-error` is fixed at 1024**: accumulation depth is part of
  what its error means.

## Rate and accuracy

`gemm` and `numeric-error` are a pair: every gemm row but `nvfp4`
has an accuracy row of its label (`gemmDims()` gives it the gemm row's dims),
and so does each weight-only format the block reports, whose verdict the
probe holds.
The reference is the CPU provider's fp32 matmul of the provider's operands,
widened -- `widen()` must know every dtype the rows use, and returns empty
for any other.  When gemm's ladder proves a provider folded a label, the
accuracy row is suppressed with it (`onnxGemmFolded()`); a wrong answer
files both as `Error`s.  Each answer check costs a 1024-cube session, up to
thirteen per provider, whether or not `--numeric-error` runs.  `nvfp4` has a
check and no row (`NOTES.md`): its check reads the rate graph's whole
product.

## The transformer block

`block.cpp`'s `kVariants` are the precisions models ship in: W16A16 in fp16
and bf16, W4A16 and W8A16 weight-only, W8A8 in int8 and float8, and fp32 as
a control.  Only the seven projection matmuls change;
attention, softmax, SwiGLU and the cache stay at the arithmetic width, so
what separates two rows is the projection format.  The one exception is
measured: the `int8_qdq` prompt also runs its float parts in fp32 and
reports whichever width the provider takes faster.  A row's id is its
format's word, as `gemm`'s (`int4_weight`), so a block reading divides by a
gemm reading.  Three graph forms, in `onnxBlockModel()`'s `projection`
lambda: plain MatMul, blocked weight-only dequantize, canonical QDQ.

| scope | unit | point |
|---|---|---|
| `transformer-block.prefill` | flops over every matmul; `ops`, over the projections alone (`projectionFlops()`), for `int8_qdq`, and for a weight-only row whose answer shows its kernel quantized the activations: the CPU provider's MatMulNBits | a 512-token prompt |
| `transformer-block.decode` | bps | one token at 2048 of context |

A scope carries one unit.  The fusion probe and the GPU scout run at 64
tokens and are never rows.  Constant folding is off for every variant.  Memory is
gated per variant.  The decode rows count declared bytes, and a row that
declares half again as many as `fp16`'s in about the same time says one of
the two is not moving what it declares; where the stream probe proved fp32
held at half width, the fp32 row is credited the bytes it moves.

## On a CPU provider, the calling thread takes the core the pool leaves it

A CPU provider's kernels split work between the intra-op pool and the thread
that called `Run()`, and on Linux the runtime pins the pool but not the
caller.  So `runAll()` pins its own thread for each CPU provider's tests to
the CPUs the pool left free (`OnnxCallerPin`, found from one trivial
session; `onnx_threads.h` has the case) and restores it afterwards:

- **Every `Run()` on a CPU provider comes from that thread.**
- **No session sets its own thread options** (an intra-op thread count or
  affinities): the pin is computed from the pool the defaults build.

## Listing shows what can run, not what the build contains

`onnxAvailableEps()` is the runtime's raw provider list; `onnxUsableEps()`
filters it through `onnxEpViable()` (`onnx_probe.cpp`), cheapest first --
attach with no model, the trivial `Mul`, then the matmul legs -- memoized per
runtime and target.  Both `enumerate()` and `runAll()` consume the filtered
list, and skipped entries surface once as a verbose note with the refusal.
OpenVINO enumerates as three targets (NPU, GPU, CPU), each filtered on its
own; plugin devices enter per device already.  A stock runtime is CPU-only,
so `runAll()` notes when no accelerator provider is present; the mobile
packages carry NNAPI and CoreML.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  ONNX specifics:

- **`onnxgemm::Variant::dims`** (`gemm_setup.cpp`) is each GEMM row's
  format: `dtype` (the activations'), `weights` where they are narrower,
  and `quant` -- `qdq` for every row quantized in and out (int8, both
  float8s, fp4), `block` for the weight-only formats (blocks of 32).  NVFP4
  is the dtype `nvfp4`: its block scales are the type's own.  The
  `int8_qdq` and `int8_qdq_conv1x1` variants are one measurement spelled two
  ways, `form: matmul` and `form: conv1x1`: GEMM races them for one
  `int8_qdq` reading whose form is the winner's, and numeric-error reads
  that winner's answer in one `int8_qdq` row of the same form.  A rate adds
  `problem_size`, the layer width it peaked at.
- **The numeric-error row of a label carries its GEMM row's dims**
  (`gemmDims()` in `numeric_error.cpp`), so a reader pairs the two on
  coordinates, not on the label.
- **Dims say what the graph asks for, and `acc` what the answer shows**: the
  fp16 and bf16 rows of gemm, convolution, the block's prompt and
  numeric-error, and the weight-only rows of the last two, carry the type
  their running total was read at (*The arithmetic is proven*).  A row whose
  multiply was not its format's is skipped, never renamed.
- **conv**: `dtype` and `form`, `conv3x3s2` or `conv1x1`, the shape that
  won.  The file's own `DType` is the table row, so `xpupeak::DType` is
  qualified there.
- **The block**: each `Variant::dims`, plus `phase`, `context` (512, the
  prompt's tokens, or 2048, the cache's) and `form: explicit` -- attention
  is MatMul, Softmax and MatMul in every row (`pointDims()`).
- **The rest**: memory `{op: read, form}` (the form names the width and the
  operator, `fp16 matmul`), transfer `direction`, dispatch `{op: roundtrip,
  form: trivial_op | small_matmul}`.
- **`revision`**: 3 for `gemm` and `convolution` since 4.0.0 (a cheap size
  does not end the climb; 2 was the sixteen-layer chain and the 3x3 at stride
  2, 3.0.1) and for `transformer-block.prefill` since 4.0.0 (ops rows count
  the projections alone; 2 was the prompt through a seed); 2 for
  `transformer-block.decode` and `kernel-launch-latency` since 4.0.0 (the CPU
  provider's caller on a core of its own, which moved the 3.0.1 ones too),
  for `numeric-error` since 4.0.0 (fp16 and fp8 rounded to nearest even) and
  for `global-memory-bandwidth` since 4.0.0 (one reduction depth at every
  rung); 1 elsewhere.  The rule is the GPU backends': one more where a change of
  method moved the numbers.
  The reason sits beside each line that sets it.

## When You Change This Directory

- Adding a benchmark → new `.cpp` here, entry in `src/onnx/CMakeLists.txt`,
  a `phase()` in `runAll()` on a `Benchmark` value (its `admit()` gate), and a row in Key Files
  above.  Reuse an existing value when the measurement already has a name on
  another backend (`include/common/benchmark_enums.h`); a new one needs its
  row in `kFamilies` (`src/common/vocabulary.cpp`: flag, title, category,
  defaults) -- named for what it measures, never for ONNX -- and its help
  line in `src/common/options.cpp`.
- Adding a dtype → its gemm variant (`gemm_setup.cpp`; a weight-only one
  is probed for the block and has no gemm row), its accuracy row
  and a `widen()` case (`numeric_error.cpp`), and its opset in
  `onnxOpsetForDtype()`.
- Adding EP support → `kEpTable` (`onnx_peak.cpp`) **and** its registration in
  `appendProvider()` (`onnx_session.cpp`; `genericEpOptions()` for a
  string-keyed provider). Both, or the EP enumerates but refuses to run.
- Bumping ONNX Runtime → `tools/update_runtimes.sh onnxruntime=<version>`
  (never by hand: it sets the pin every build reads and refetches the
  headers). Then check `kMinApiVersion` still names the oldest runtime
  worth supporting.
